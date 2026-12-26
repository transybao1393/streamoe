//! Prompt states on disk (streammoe-serve's `--cache-dir`), so a long
//! prompt prefilled once is reused by a later request with the same
//! start, also after a restart. The engine is not touched here: the
//! caller streams the state in and out (`Ctx::state_read`,
//! `Ctx::state_write`) through the closures of [`DiskCache::load`] and
//! [`DiskCache::save`].
//!
//! One file per saved prefix, `<model key>-<token hash>.smpc`: a header
//! (magic, version, the model's identity string, the token count, the
//! state's length), the tokens, then the engine's sequence state as
//! `Ctx::state_write` streams it (Nemotron-H: straight from the GPU
//! buffers, and `Ctx::state_read` straight back into them, so neither
//! direction holds a host copy of the state). A lookup takes the longest
//! saved prefix of the prompt shorter than it (the prompt's last token
//! is evaluated for its logits), checked token for token against the
//! file, with the same model identity (variant, expert precision, KV
//! format, the weight file's size and time). The directory is kept
//! under `--cache-size`, least recently used files deleted first
//! (a hit touches its file's time); files are written to a `.tmp` name
//! and renamed, so a crash leaves no half file under a real name.

use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const MAGIC: &[u8; 4] = b"SMPC";
const VERSION: u32 = 1;
const EXT: &str = "smpc";

/// FNV-1a over the tokens' bytes.
pub fn token_hash(tokens: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn str_hash(s: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[derive(Clone, Debug)]
struct Entry {
    path: PathBuf,
    /// Tokens the state holds; `None` for another model's file (only
    /// counted against the size limit).
    n: Option<usize>,
    hash: u64,
    bytes: u64,
    used: SystemTime,
}

/// A file's header, as read back.
struct Head {
    id: String,
    n: usize,
    state_len: u64,
    /// Offset of the tokens.
    tokens_at: u64,
}

fn read_head(r: &mut impl Read) -> io::Result<Head> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
    let mut b4 = [0u8; 4];
    r.read_exact(&mut b4)?;
    if &b4 != MAGIC {
        return Err(bad("not a prompt-cache file"));
    }
    r.read_exact(&mut b4)?;
    if u32::from_le_bytes(b4) != VERSION {
        return Err(bad("prompt-cache version"));
    }
    r.read_exact(&mut b4)?;
    let id_len = u32::from_le_bytes(b4) as usize;
    if id_len > 4096 {
        return Err(bad("model id too long"));
    }
    let mut id = vec![0u8; id_len];
    r.read_exact(&mut id)?;
    r.read_exact(&mut b4)?;
    let n = u32::from_le_bytes(b4) as usize;
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    let state_len = u64::from_le_bytes(b8);
    Ok(Head {
        id: String::from_utf8(id).map_err(|_| bad("model id"))?,
        n,
        state_len,
        tokens_at: (4 + 4 + 4 + id_len + 4 + 8) as u64,
    })
}

/// Don't keep the files in the page cache: they are read once per
/// hit, and the model's expert files need the room more.
fn no_cache(f: &File) {
    #[cfg(target_vendor = "apple")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: fcntl on an open descriptor; failure only means caching.
        unsafe {
            libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = f;
}

/// A directory of saved prompt states for one model, kept under a size
/// limit.
pub struct DiskCache {
    dir: PathBuf,
    limit: u64,
    id: String,
    key: u64,
    entries: Vec<Entry>,
}

/// What a lookup found: the entry and its token count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    idx: usize,
    /// Tokens the saved state holds (a prefix of the prompt).
    pub n: usize,
}

impl DiskCache {
    /// Open (or create) `dir`, holding at most `limit` bytes, for the
    /// model `id`. Leftover `.tmp` files are deleted.
    pub fn open(dir: &Path, limit: u64, id: &str) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let key = str_hash(id);
        let mut entries = Vec::new();
        for de in fs::read_dir(dir)? {
            let path = de?.path();
            let ext = path.extension().and_then(|e| e.to_str());
            if ext == Some("tmp") && path.file_name().is_some_and(|n| n.to_string_lossy().contains(".smpc")) {
                let _ = fs::remove_file(&path);
                continue;
            }
            if ext != Some(EXT) {
                continue;
            }
            let Ok(meta) = fs::metadata(&path) else { continue };
            let used = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let head = File::open(&path).and_then(|f| read_head(&mut BufReader::new(f)));
            let (n, hash) = match head {
                Ok(h) if h.id == id && meta.len() == h.tokens_at + 4 * h.n as u64 + h.state_len => {
                    let toks = read_tokens(&path, h.tokens_at, h.n)?;
                    (Some(h.n), token_hash(&toks))
                }
                _ => (None, 0),
            };
            entries.push(Entry { path, n, hash, bytes: meta.len(), used });
        }
        let mut c = Self { dir: dir.to_path_buf(), limit, id: id.to_string(), key, entries };
        c.evict(None);
        Ok(c)
    }

    /// Bytes of every file in the directory (other models' too).
    pub fn total_bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// This model's saved prefixes.
    pub fn len(&self) -> usize {
        self.entries.iter().filter(|e| e.n.is_some()).count()
    }

    fn name(&self, tokens: &[i32]) -> PathBuf {
        self.dir.join(format!("{:016x}-{:016x}.{EXT}", self.key, token_hash(tokens)))
    }

    /// The longest saved prefix of `prompt` shorter than it, its tokens
    /// checked against the file.
    pub fn lookup(&self, prompt: &[i32]) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        for (idx, e) in self.entries.iter().enumerate() {
            let Some(n) = e.n else { continue };
            if n == 0 || n >= prompt.len() || best.is_some_and(|b| b.n >= n) || token_hash(&prompt[..n]) != e.hash {
                continue;
            }
            let same = File::open(&e.path)
                .and_then(|f| read_head(&mut BufReader::new(f)))
                .and_then(|h| read_tokens(&e.path, h.tokens_at, h.n))
                .is_ok_and(|t| t == prompt[..n]);
            if same {
                best = Some(Hit { idx, n });
            }
        }
        best
    }

    /// Stream hit `h`'s state into `read(reader, len)`; touches the
    /// file (most recently used).
    pub fn load(&mut self, h: Hit, read: impl FnOnce(&mut dyn Read, usize) -> io::Result<()>) -> io::Result<()> {
        let e = &mut self.entries[h.idx];
        let mut f = File::open(&e.path)?;
        no_cache(&f);
        let head = read_head(&mut f)?;
        if head.id != self.id || head.n != h.n {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "prompt-cache file changed"));
        }
        f.seek(SeekFrom::Start(head.tokens_at + 4 * head.n as u64))?;
        let mut r = (&mut f).take(head.state_len);
        read(&mut r, head.state_len as usize)?;
        let now = SystemTime::now();
        let _ = f.set_modified(now);
        e.used = now;
        Ok(())
    }

    /// Whether `tokens` is saved already (touched if so).
    pub fn has(&mut self, tokens: &[i32]) -> bool {
        let path = self.name(tokens);
        let Some(e) = self.entries.iter_mut().find(|e| e.path == path && e.n == Some(tokens.len())) else {
            return false;
        };
        let now = SystemTime::now();
        if File::options().write(true).open(&e.path).and_then(|f| f.set_modified(now)).is_ok() {
            e.used = now;
        }
        true
    }

    /// Save the state of `tokens` (`state_len` bytes, which `write`
    /// streams), then delete least recently used files down to the
    /// limit. `Ok(false)`: not saved (already there, or larger than the
    /// whole limit).
    pub fn save(&mut self, tokens: &[i32], state_len: u64,
                write: impl FnOnce(&mut dyn Write) -> io::Result<u64>) -> io::Result<bool> {
        if self.has(tokens) {
            return Ok(false);
        }
        let head_len = (4 + 4 + 4 + self.id.len() + 4 + 8) as u64;
        let bytes = head_len + 4 * tokens.len() as u64 + state_len;
        if bytes > self.limit {
            return Ok(false);
        }
        let path = self.name(tokens);
        let tmp = path.with_extension("smpc.tmp");
        let r = (|| -> io::Result<()> {
            let f = File::create(&tmp)?;
            no_cache(&f);
            let mut w = io::BufWriter::with_capacity(1 << 20, f);
            w.write_all(MAGIC)?;
            w.write_all(&VERSION.to_le_bytes())?;
            w.write_all(&(self.id.len() as u32).to_le_bytes())?;
            w.write_all(self.id.as_bytes())?;
            w.write_all(&(tokens.len() as u32).to_le_bytes())?;
            w.write_all(&state_len.to_le_bytes())?;
            for t in tokens {
                w.write_all(&t.to_le_bytes())?;
            }
            let n = write(&mut w)?;
            if n != state_len {
                return Err(io::Error::other(format!("state was {n} bytes, expected {state_len}")));
            }
            w.flush()
        })();
        if let Err(e) = r {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        fs::rename(&tmp, &path)?;
        self.entries.retain(|e| e.path != path);
        self.entries.push(Entry { path: path.clone(), n: Some(tokens.len()), hash: token_hash(tokens), bytes,
                                  used: SystemTime::now() });
        self.evict(Some(&path));
        Ok(true)
    }

    /// Delete least recently used files (never `keep`) while the
    /// directory is over the limit.
    fn evict(&mut self, keep: Option<&Path>) {
        while self.total_bytes() > self.limit {
            let Some(i) = self.entries.iter().enumerate().filter(|(_, e)| Some(e.path.as_path()) != keep)
                .min_by_key(|(_, e)| e.used).map(|(i, _)| i) else { break };
            let e = self.entries.remove(i);
            match fs::remove_file(&e.path) {
                Ok(()) => eprintln!("[cache] deleted {} ({:.0} MiB, least recently used)",
                                    e.path.display(), e.bytes as f64 / (1u64 << 20) as f64),
                Err(err) => eprintln!("[cache] could not delete {}: {err}", e.path.display()),
            }
        }
    }
}

fn read_tokens(path: &Path, at: u64, n: usize) -> io::Result<Vec<i32>> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(at))?;
    let mut b = vec![0u8; 4 * n];
    f.read_exact(&mut b)?;
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("smpc-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    /// A fake state: `len` bytes derived from the tokens.
    fn state(tokens: &[i32], len: usize) -> Vec<u8> {
        (0..len).map(|i| (token_hash(tokens) as usize + i) as u8).collect()
    }

    fn save(c: &mut DiskCache, tokens: &[i32], len: usize) -> bool {
        let s = state(tokens, len);
        c.save(tokens, len as u64, |w| w.write_all(&s).map(|()| len as u64)).unwrap()
    }

    fn load(c: &mut DiskCache, h: Hit) -> Vec<u8> {
        let mut got = Vec::new();
        c.load(h, |r, len| {
            r.read_to_end(&mut got)?;
            assert_eq!(got.len(), len);
            Ok(())
        }).unwrap();
        got
    }

    #[test]
    fn longest_saved_prefix_wins_and_survives_reopen() {
        let d = dir("lookup");
        let doc: Vec<i32> = (0..500).collect();
        let mut c = DiskCache::open(&d, 1 << 20, "model-a").unwrap();
        assert!(save(&mut c, &doc[..100], 1000));
        assert!(save(&mut c, &doc[..300], 1000));
        assert!(!save(&mut c, &doc[..300], 1000), "already saved");
        let mut prompt = doc.clone();
        prompt[400] = -1;
        assert_eq!(c.lookup(&prompt).map(|h| h.n), Some(300));
        // Diverges before the longer one: the shorter.
        prompt[200] = -1;
        assert_eq!(c.lookup(&prompt).map(|h| h.n), Some(100));
        // A prompt equal to the saved prefix needs its last logits: no.
        assert_eq!(c.lookup(&doc[..100]), None);
        assert_eq!(c.lookup(&[9, 9, 9]), None);
        // After a restart: the same entries, the state bytes intact.
        drop(c);
        let mut c = DiskCache::open(&d, 1 << 20, "model-a").unwrap();
        assert_eq!(c.len(), 2);
        let h = c.lookup(&doc).unwrap();
        assert_eq!(h.n, 300);
        assert_eq!(load(&mut c, h), state(&doc[..300], 1000));
        // Another model's files are never hits, but count to the size.
        let c = DiskCache::open(&d, 1 << 20, "model-b").unwrap();
        assert_eq!((c.len(), c.lookup(&doc)), (0, None));
        assert!(c.total_bytes() > 2000);
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn least_recently_used_goes_first() {
        let d = dir("lru");
        let mut c = DiskCache::open(&d, 3 * 1100, "m").unwrap();
        let (a, b, x, y): (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) =
            ((0..10).collect(), (10..20).collect(), (20..30).collect(), (30..40).collect());
        assert!(save(&mut c, &a, 1000));
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(save(&mut c, &b, 1000));
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(save(&mut c, &x, 1000));
        std::thread::sleep(std::time::Duration::from_millis(20));
        // A hit on `a` makes `b` the oldest.
        let mut pa = a.clone();
        pa.push(1);
        let h = c.lookup(&pa).unwrap();
        load(&mut c, h);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(save(&mut c, &y, 1000));
        assert_eq!(c.len(), 3);
        let has = |c: &DiskCache, t: &[i32]| {
            let mut p = t.to_vec();
            p.push(1);
            c.lookup(&p).is_some()
        };
        assert!(has(&c, &a) && !has(&c, &b) && has(&c, &x) && has(&c, &y));
        assert!(c.total_bytes() <= 3 * 1100);
        // Larger than the whole limit: not saved.
        assert!(!save(&mut c, &[7; 4], 5000));
        // A reopen with a smaller limit evicts down to it, oldest first.
        drop(c);
        let c = DiskCache::open(&d, 1100, "m").unwrap();
        assert_eq!(c.len(), 1);
        assert!(has(&c, &y));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn failed_write_leaves_nothing() {
        let d = dir("fail");
        let mut c = DiskCache::open(&d, 1 << 20, "m").unwrap();
        let t: Vec<i32> = (0..10).collect();
        assert!(c.save(&t, 100, |_| Err(io::Error::other("gpu"))).is_err());
        assert!(c.save(&t, 100, |w| w.write_all(&[0; 50]).map(|()| 50)).is_err(), "short state");
        assert_eq!(c.len(), 0);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 0);
        // A truncated file (crash mid-copy under the real name) is not a hit.
        assert!(save(&mut c, &t, 100));
        let p = c.name(&t);
        let f = File::options().write(true).open(&p).unwrap();
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        drop(c);
        let c = DiskCache::open(&d, 1 << 20, "m").unwrap();
        let mut pt = t.clone();
        pt.push(0);
        assert_eq!(c.lookup(&pt), None);
        let _ = fs::remove_dir_all(&d);
    }
}
