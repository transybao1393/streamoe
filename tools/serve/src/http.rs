//! Hand-rolled HTTP/1.1 on `TcpStream`, as in `tools/chat`: one thread
//! per connection, keep-alive between plain responses, server-sent
//! events for streams (closed at the end of the stream).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use serde_json::Value;

use crate::api::{ApiError, reason};

/// Largest request body taken (a long chat history is a few MiB).
pub const MAX_BODY: usize = 16 << 20;

pub struct Request {
    pub method: String,
    /// Without the query.
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub keep_alive: bool,
}

impl Request {
    /// The value of header `name` (any case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

pub enum ReadError {
    /// The client closed the connection (or idled out) between requests.
    Closed,
    /// Answer this and close.
    Bad(ApiError),
}

fn line(r: &mut impl BufRead) -> Result<String, ReadError> {
    let mut s = String::new();
    match r.read_line(&mut s) {
        Ok(0) | Err(_) => Err(ReadError::Closed),
        Ok(_) if s.len() > 64 << 10 => Err(ReadError::Bad(ApiError::new(400, "invalid_request_error", "header line too long"))),
        Ok(_) => Ok(s),
    }
}

/// Reads one request: request line, headers, then the body by
/// `Content-Length` or chunked. Answers `Expect: 100-continue` (curl
/// sends it for bodies over 1 KiB and would otherwise wait a second).
pub fn read_request(r: &mut BufReader<TcpStream>) -> Result<Request, ReadError> {
    let bad = |m: &str| ReadError::Bad(ApiError::new(400, "invalid_request_error", m));
    let first = line(r)?;
    let mut it = first.split_whitespace();
    let (Some(method), Some(target), version) = (it.next(), it.next(), it.next()) else {
        return Err(bad("malformed request line"));
    };
    let http10 = version == Some("HTTP/1.0");
    let (method, path) = (method.to_string(), target.split('?').next().unwrap_or("").to_string());
    let mut headers = Vec::new();
    loop {
        let h = line(r)?;
        if h == "\r\n" || h == "\n" {
            break;
        }
        if headers.len() > 100 {
            return Err(bad("too many headers"));
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let mut req = Request { method, path, headers, body: Vec::new(), keep_alive: !http10 };
    if let Some(c) = req.header("connection") {
        if c.eq_ignore_ascii_case("close") {
            req.keep_alive = false;
        } else if c.eq_ignore_ascii_case("keep-alive") {
            req.keep_alive = true;
        }
    }
    if req.header("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) {
        let _ = r.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    let too_large = || ReadError::Bad(ApiError::new(413, "invalid_request_error",
                                                    format!("request body over {} MiB", MAX_BODY >> 20)));
    if req.header("transfer-encoding").is_some_and(|t| t.to_ascii_lowercase().contains("chunked")) {
        loop {
            let size = line(r)?;
            let size = usize::from_str_radix(size.trim().split(';').next().unwrap_or(""), 16)
                .map_err(|_| bad("bad chunk size"))?;
            if req.body.len() + size > MAX_BODY {
                return Err(too_large());
            }
            if size == 0 {
                // Trailers, up to the blank line.
                while !matches!(line(r)?.as_str(), "\r\n" | "\n") {}
                break;
            }
            let at = req.body.len();
            req.body.resize(at + size, 0);
            r.read_exact(&mut req.body[at..]).map_err(|_| ReadError::Closed)?;
            line(r)?;
        }
    } else if let Some(n) = req.header("content-length") {
        let n: usize = n.parse().map_err(|_| bad("bad Content-Length"))?;
        if n > MAX_BODY {
            return Err(too_large());
        }
        req.body.resize(n, 0);
        r.read_exact(&mut req.body).map_err(|_| ReadError::Closed)?;
    }
    Ok(req)
}

/// A whole response with a body.
pub fn respond(s: &mut TcpStream, status: u16, ctype: &str, body: &[u8], keep_alive: bool) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\nConnection: {}\r\n\r\n",
        reason(status), body.len(), if keep_alive { "keep-alive" } else { "close" });
    s.write_all(head.as_bytes())?;
    s.write_all(body)?;
    s.flush()
}

pub fn json(s: &mut TcpStream, status: u16, v: &Value, keep_alive: bool) -> io::Result<()> {
    respond(s, status, "application/json", v.to_string().as_bytes(), keep_alive)
}

pub fn error(s: &mut TcpStream, e: &ApiError, keep_alive: bool) -> io::Result<()> {
    json(s, e.status, &e.to_json(), keep_alive)
}

/// CORS preflight: anything goes (the server binds to 127.0.0.1 by
/// default; `--api-key` guards the rest).
pub fn preflight(s: &mut TcpStream, keep_alive: bool) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
         Content-Length: 0\r\nConnection: {}\r\n\r\n",
        if keep_alive { "keep-alive" } else { "close" });
    s.write_all(head.as_bytes())
}

/// Start a server-sent event stream; it ends when the connection
/// closes.
pub fn sse_head(s: &mut TcpStream) -> io::Result<()> {
    s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\
                  Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")?;
    s.flush()
}

/// The client closed its end (or the connection broke) while we wait
/// for the engine. A request pipelined behind this one counts as open.
pub fn peer_closed(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return true;
    }
    let mut b = [0u8; 1];
    let closed = match s.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    };
    let _ = s.set_nonblocking(false);
    closed
}
