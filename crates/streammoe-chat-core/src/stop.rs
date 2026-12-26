//! Streaming text out of a growing detokenized answer: stop strings
//! (matched on the text, never emitted, even when one spans several
//! tokens), held-back partial characters, and the `<think>` block split
//! into `reasoning_content`.

/// What to do with the answer's text so far.
#[derive(Debug, PartialEq)]
pub enum Scan {
    /// A stop string starts at this byte: the answer ends before it.
    Stop(usize),
    /// Text up to this byte is final and can be sent.
    Emit(usize),
}

/// Scan `text` (the whole answer decoded so far) of which `sent` bytes
/// were already sent. Emits nothing that could still turn out to be
/// the start of a stop string, nor a trailing U+FFFD (a multi-byte
/// character split across tokens decodes once its last byte arrives).
pub fn scan(text: &str, sent: usize, stops: &[String]) -> Scan {
    // A stop can only end in the unsent part, so it starts at most
    // its length before it.
    let longest = stops.iter().map(String::len).max().unwrap_or(0);
    let mut from = sent.saturating_sub(longest);
    while !text.is_char_boundary(from) {
        from -= 1;
    }
    let first = stops.iter().filter(|s| !s.is_empty())
        .filter_map(|s| text[from..].find(s.as_str()).map(|i| from + i)).min();
    if let Some(at) = first {
        return Scan::Stop(at.max(sent));
    }
    let mut hold = 0;
    for s in stops {
        for k in (1..s.len()).rev() {
            if s.is_char_boundary(k) && text.ends_with(&s[..k]) {
                hold = hold.max(k);
                break;
            }
        }
    }
    let mut end = text.len() - hold;
    if text[..end].ends_with('\u{FFFD}') {
        end -= '\u{FFFD}'.len_utf8();
    }
    Scan::Emit(end.max(sent))
}

/// Splits a thinking answer's text into reasoning (up to `</think>`)
/// and content. The prompt opened the `<think>` block, so the answer
/// starts inside it. Off: everything is content.
pub struct Reasoning {
    on: bool,
    inside: bool,
    held: String,
    /// Strip the blank lines the template puts after `</think>`.
    trim: bool,
}

const END: &str = "</think>";

impl Reasoning {
    /// A split for an answer that starts inside a think block (`on`),
    /// or not (everything is content).
    pub fn new(on: bool) -> Self {
        Self { on, inside: on, held: String::new(), trim: false }
    }

    /// The next piece of text: `(reasoning, content)`.
    pub fn feed(&mut self, piece: &str) -> (String, String) {
        if !self.inside {
            return (String::new(), self.content(piece.to_string()));
        }
        let buf = std::mem::take(&mut self.held) + piece;
        if let Some(i) = buf.find(END) {
            self.inside = false;
            self.trim = true;
            let rest = self.content(buf[i + END.len()..].to_string());
            return (buf[..i].to_string(), rest);
        }
        let hold = (1..END.len()).rev().find(|&k| buf.ends_with(&END[..k])).unwrap_or(0);
        self.held = buf[buf.len() - hold..].to_string();
        (buf[..buf.len() - hold].to_string(), String::new())
    }

    /// End of the answer: what was held back, as reasoning (the block
    /// never closed).
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// The answer started inside a think block.
    pub fn is_on(&self) -> bool {
        self.on
    }

    fn content(&mut self, s: String) -> String {
        if !self.trim {
            return s;
        }
        let t = s.trim_start();
        if !t.is_empty() {
            self.trim = false;
        }
        t.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `pieces` (token texts) as the engine does: scan the whole
    /// text after each one. Returns what was sent and whether it
    /// stopped.
    fn stream(pieces: &[&str], stops: &[&str]) -> (String, bool) {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let (mut text, mut sent, mut out) = (String::new(), 0, String::new());
        for p in pieces {
            text += p;
            match scan(&text, sent, &stops) {
                Scan::Stop(at) => {
                    out += &text[sent..at];
                    return (out, true);
                }
                Scan::Emit(end) => {
                    out += &text[sent..end];
                    sent = end;
                }
            }
        }
        out += &text[sent..];
        (out, false)
    }

    #[test]
    fn stop_inside_one_token() {
        assert_eq!(stream(&["Hello", " wor", "ld. END", " more"], &["END"]), ("Hello world. ".into(), true));
    }

    #[test]
    fn stop_across_token_boundaries() {
        assert_eq!(stream(&["a", "b", "<", "/s", "top", ">", "x"], &["</stop>"]), ("ab".into(), true));
        // The held-back prefix is sent once it stops matching.
        assert_eq!(stream(&["a", "<", "/s", "x", "y"], &["</stop>"]), ("a</sxy".into(), false));
    }

    #[test]
    fn partial_stop_is_never_sent_early() {
        let stops = vec!["\n\nUser:".to_string()];
        assert_eq!(scan("Hi\n\nUs", 0, &stops), Scan::Emit(2));
        assert_eq!(scan("Hi\n\nUser:", 2, &stops), Scan::Stop(2));
    }

    #[test]
    fn earliest_of_several_stops() {
        assert_eq!(stream(&["one two three"], &["three", "two"]), ("one ".into(), true));
        assert_eq!(stream(&["x"], &[]), ("x".into(), false));
    }

    #[test]
    fn multibyte_characters() {
        // A replacement char (split UTF-8) is held until complete.
        assert_eq!(scan("ab\u{FFFD}", 0, &[]), Scan::Emit(2));
        // A multi-byte stop matched after a multi-byte prefix.
        assert_eq!(stream(&["héllo ", "wö", "rld"], &["wörld"]), ("héllo ".into(), true));
    }

    #[test]
    fn reasoning_split_across_pieces() {
        let mut r = Reasoning::new(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for p in ["Let me", " think.</", "thi", "nk>", "\n\n", "Answer", " here"] {
            let (a, b) = r.feed(p);
            reasoning += &a;
            content += &b;
        }
        reasoning += &r.finish();
        assert_eq!(reasoning, "Let me think.");
        assert_eq!(content, "Answer here");
        let mut off = Reasoning::new(false);
        assert_eq!(off.feed("a</think>b"), (String::new(), "a</think>b".into()));
    }
}
