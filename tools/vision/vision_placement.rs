//! Native vision calibration. Runs in the reader executable before mtmd initialization.
//! No Python, Cargo dependencies, GPU SDK, or resident calibration process required.
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, CStr};
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[path = "vision_scheduler.rs"]
mod scheduler;

const TTL: u64 = 7 * 86400;
const TOTAL: Duration = Duration::from_secs(180);
const RESERVE: u64 = 2048;
const MAX_CARDS: usize = 8;
const VERSION: &str = "strata-vision-placement-v3";

fn invalid(s: &str) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, s) }
fn remaining(deadline: Instant) -> io::Result<Duration> {
    deadline.checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| io::Error::new(io::ErrorKind::TimedOut, "vision calibration timed out"))
}
fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs() }

#[derive(Clone, Debug)]
struct Card { index: u32, uuid: String, driver: String, total: u64, free: u64 }
#[derive(Clone, Debug)]
struct Sample { seconds: f64, tokens: u32, startup: f64, vram: u64 }
#[derive(Clone, Debug)]
struct Candidate { name: String, card: Option<Card>, gpu: bool }

/// Always kill/reap unfinished readers when a probe returns or unwinds.
struct Process { child: Child, lines: Receiver<String> }
impl Process {
    fn spawn(command: &mut Command) -> io::Result<Self> {
        let mut child = command.stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
        let stdout = child.stdout.take().ok_or_else(|| invalid("missing stdout"))?;
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                match line {
                    Ok(line) => if tx.send(line).is_err() { break; },
                    Err(_) => break,
                }
            }
        });
        Ok(Self { child, lines })
    }
    fn line(&self, deadline: Instant) -> io::Result<String> {
        self.lines.recv_timeout(remaining(deadline)?)
            .map_err(|e| io::Error::new(io::ErrorKind::TimedOut, e.to_string()))
    }
    fn wait(&mut self, deadline: Instant) -> io::Result<()> {
        loop {
            if let Some(status) = self.child.try_wait()? {
                return if status.success() { Ok(()) } else { Err(invalid("child failed")) };
            }
            thread::sleep(remaining(deadline)?.min(Duration::from_millis(20)));
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn capture(command: &mut Command, deadline: Instant) -> io::Result<String> {
    let mut p = Process::spawn(command.stdin(Stdio::null()))?;
    let mut output = String::new();
    loop {
        match p.lines.recv_timeout(remaining(deadline)?) {
            Ok(line) => {
                if output.len() + line.len() > 1_000_000 { return Err(invalid("excessive discovery output")); }
                output.push_str(&line);
                output.push('\n');
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(_) => return Err(invalid("hardware discovery timed out")),
        }
    }
    p.wait(deadline)?;
    Ok(output)
}

fn parse_cards(text: &str) -> Vec<Card> {
    let mut cards = BTreeMap::new();
    for line in text.lines() {
        let row: Vec<_> = line.split(',').map(str::trim).collect();
        if row.len() != 5 || !row[1].starts_with("GPU-") { continue; }
        if let (Ok(index), Ok(total), Ok(free)) = (row[0].parse::<u32>(), row[3].parse::<u64>(), row[4].parse::<u64>()) {
            if total > 0 && free <= total {
                cards.insert(index, Card { index, uuid: row[1].into(), driver: row[2].into(), total, free });
            }
        }
    }
    cards.into_values().collect()
}
fn nvidia_cards(deadline: Instant) -> Vec<Card> {
    let stop = deadline.min(Instant::now() + Duration::from_secs(5));
    let mut cmd = Command::new("nvidia-smi");
    cmd.args(["--query-gpu=index,uuid,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"]);
    capture(&mut cmd, stop).map(|s| parse_cards(&s)).unwrap_or_default()
}
fn visible(card: &Card, mask: Option<&str>, off: &BTreeSet<u32>) -> bool {
    !off.contains(&card.index) && mask.map_or(true, |mask|
        mask.split(',').map(str::trim).any(|x| x == card.index.to_string() || x == card.uuid))
}
fn ids(s: &str) -> io::Result<BTreeSet<u32>> {
    if s.is_empty() { return Ok(BTreeSet::new()); }
    s.split(',').map(|x| x.parse().map_err(|_| invalid("invalid GPU ordinal"))).collect()
}

struct Settings {
    cpu: PathBuf, gpu: PathBuf, mmproj: PathBuf, model: PathBuf, cache: PathBuf,
    backend: String, max_tokens: u32, min_tokens: u32, threads: u32,
    used: BTreeSet<u32>, off: BTreeSet<u32>, mask: Option<String>, text_seconds: f64, parallel: u32,
}
fn settings(args: &[String]) -> io::Result<Settings> {
    let mut map = BTreeMap::new();
    let mut pairs = args.chunks_exact(2);
    for pair in &mut pairs {
        if !pair[0].starts_with("--") || map.insert(pair[0].as_str(), pair[1].as_str()).is_some() {
            return Err(invalid("invalid or duplicate calibration option"));
        }
    }
    if !pairs.remainder().is_empty() { return Err(invalid("missing calibration option value")); }
    let get = |key| map.get(key).copied().ok_or_else(|| invalid("missing calibration option"));
    let number = |key| -> io::Result<u32> { get(key)?.parse().map_err(|_| invalid("invalid calibration number")) };
    let text_seconds: f64 = get("--text-seconds")?.parse().map_err(|_| invalid("invalid text cost"))?;
    if !text_seconds.is_finite() || text_seconds < 0.0 { return Err(invalid("invalid text cost")); }
    let max_tokens = number("--max-tokens")?;
    if !(1..=1024).contains(&max_tokens) { return Err(invalid("unsupported calibration token limit")); }
    let backend = get("--backend")?.to_string();
    if backend != "cuda" && backend != "metal" { return Err(invalid("unsupported calibration backend")); }
    Ok(Settings {
        cpu: get("--cpu-exe")?.into(), gpu: get("--gpu-exe")?.into(), mmproj: get("--mmproj")?.into(),
        model: get("--model")?.into(), cache: get("--cache")?.into(), backend,
        max_tokens, min_tokens: number("--min-tokens")?, threads: number("--threads")?,
        used: ids(get("--used")?)?, off: ids(get("--off")?)?,
        mask: map.get("--mask").map(|s| (*s).to_owned()), text_seconds,
        parallel: number("--parallel")?.max(1),
    })
}

/// Private probe directory, removed on all ordinary exits.
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> io::Result<Self> {
        let base = std::env::temp_dir();
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        for i in 0..32 {
            let p = base.join(format!("strata-vision-{}-{}-{}", std::process::id(), stamp, i));
            match fs::create_dir(&p) {
                Ok(()) => return Ok(Self(p)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(invalid("cannot create probe directory"))
    }
}
impl Drop for Scratch { fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); } }

// Deterministic 768x768 RGB PNG with stored DEFLATE blocks, no image crate.
fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 { c = (c >> 1) ^ (0xedb88320 & (0u32.wrapping_sub(c & 1))); }
    }
    !c
}
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend(tag);
    out.extend(data);
    let crc = crc32(&out[start..]);
    out.extend(crc.to_be_bytes());
}
fn image(path: &Path) -> io::Result<()> {
    let side = 768u32;
    let mut row = vec![0];
    row.extend((0..side * 3).map(|i| (i % 251) as u8));
    let raw = row.repeat(side as usize);
    let mut z = vec![0x78, 0x01];
    let count = raw.chunks(65535).len();
    for (i, bytes) in raw.chunks(65535).enumerate() {
        let n = bytes.len() as u16;
        z.push(if i + 1 == count { 1 } else { 0 });
        z.extend(n.to_le_bytes());
        z.extend((!n).to_le_bytes());
        z.extend(bytes);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in raw { a = (a + byte as u32) % 65521; b = (b + a) % 65521; }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(side.to_be_bytes()); header.extend(side.to_be_bytes()); header.extend([8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header); chunk(&mut out, b"IDAT", &z); chunk(&mut out, b"IEND", &[]);
    fs::write(path, out)
}

fn parse_ok(line: &str) -> io::Result<(u32, f64)> {
    let r: Vec<_> = line.split_whitespace().collect();
    if r.len() != 5 || r[0] != "OK" { return Err(invalid("invalid encoder response")); }
    let n: u32 = r[1].parse().map_err(|_| invalid("invalid image tokens"))?;
    let nx: u32 = r[2].parse().map_err(|_| invalid("invalid image grid"))?;
    let ny: u32 = r[3].parse().map_err(|_| invalid("invalid image grid"))?;
    let ms: f64 = r[4].parse().map_err(|_| invalid("invalid encode time"))?;
    if n == 0 || nx.checked_mul(ny) != Some(n) || !ms.is_finite() || ms < 0.0 {
        return Err(invalid("invalid encoder result"));
    }
    Ok((n, ms / 1000.0))
}
fn probe(s: &Settings, c: &Candidate, deadline: Instant) -> io::Result<Sample> {
    let root = Scratch::new()?;
    image(&root.0.join("sample.png"))?;
    let before = c.card.as_ref().and_then(|card| nvidia_cards(deadline).into_iter().find(|x| x.uuid == card.uuid).map(|x| x.free));
    if let Some(free) = before {
        if free < RESERVE + 512 { return Err(invalid("GPU memory pressure changed")); }
    }
    let start = Instant::now();
    let mut cmd = Command::new(if c.gpu { &s.gpu } else { &s.cpu });
    cmd.current_dir(&root.0).stdin(Stdio::piped()).arg("--mmproj").arg(&s.mmproj).arg("--model").arg(&s.model)
        .arg("--max-tokens").arg(s.max_tokens.to_string());
    if s.min_tokens > 0 { cmd.arg("--min-tokens").arg(s.min_tokens.to_string()); }
    if c.gpu { cmd.arg("--gpu"); } else if s.threads > 0 { cmd.arg("--threads").arg(s.threads.to_string()); }
    if let Some(card) = &c.card {
        cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").env("CUDA_VISIBLE_DEVICES", &card.uuid);
    }
    let mut p = Process::spawn(&mut cmd)?;
    loop {
        let line = p.line(deadline)?;
        if line.starts_with("READY ") { break; }
        if line.starts_with("ERR ") { return Err(invalid(&line)); }
    }
    let startup = start.elapsed().as_secs_f64();
    let after = c.card.as_ref().and_then(|card| nvidia_cards(deadline).into_iter().find(|x| x.uuid == card.uuid).map(|x| x.free));
    let vram = before.zip(after).map_or(0, |(a, b)| a.saturating_sub(b));
    // Parent holds no mtmd context; each candidate's process is isolated.
    {
        let mut input = p.child.stdin.take().ok_or_else(|| invalid("missing reader stdin"))?;
        input.write_all(b"ENC sample.png first.bin\nENC sample.png second.bin\nQUIT\n")?;
        input.flush()?;
    }
    let mut samples = Vec::new();
    while samples.len() < 2 {
        let line = p.line(deadline)?;
        if line.starts_with("ERR ") { return Err(invalid(&line)); }
        if line.starts_with("OK ") { samples.push(parse_ok(&line)?); }
    }
    p.wait(deadline)?;
    if samples[0].0 != samples[1].0 { return Err(invalid("different token counts")); }
    Ok(Sample { tokens: samples[0].0, seconds: ((samples[0].1 + samples[1].1) / 2.0).max(0.001), startup, vram })
}

fn cost(sample: &Sample, card: Option<&Card>, used: &BTreeSet<u32>, text: f64, parallel: u32) -> f64 {
    sample.seconds + card.filter(|c| used.contains(&c.index)).map_or(0.0, |c|
        text * parallel as f64 * (RESERVE.max(sample.vram) as f64 / c.free.max(1) as f64).min(1.0))
}

// Stable, versioned FNV-1a fingerprint; not a security or integrity boundary.
fn key(s: &Settings, cards: &[Card], profile: &str) -> io::Result<String> {
    let mut identity = format!("{VERSION}\n{}:{}:{}:{}:{}:{}:{}:{:?}:{:?}:{:?}\n{}",
        std::env::consts::OS, std::env::consts::ARCH,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        s.backend, s.max_tokens, s.min_tokens, s.threads, s.used, s.off, s.mask, profile);
    if let Ok(cpu) = std::env::var("PROCESSOR_IDENTIFIER") { identity.push_str(&cpu); }
    #[cfg(target_os = "linux")]
    if let Ok(cpu) = fs::read_to_string("/proc/cpuinfo") {
        if let Some(model) = cpu.lines().find(|l| l.starts_with("model name") || l.starts_with("Hardware")) {
            identity.push_str(model);
        }
    }
    #[cfg(target_os = "macos")]
    {
        let mut cmd = Command::new("sysctl");
        cmd.args(["-n", "machdep.cpu.brand_string"]);
        if let Ok(cpu) = capture(&mut cmd, Instant::now() + Duration::from_secs(3)) { identity.push_str(&cpu); }
    }
    for path in [&s.cpu, &s.gpu, &s.mmproj, &s.model] {
        let path = fs::canonicalize(path)?;
        let meta = fs::metadata(&path)?;
        let mtime = meta.modified()?.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        identity.push_str(&format!("\n{:?}:{}:{}", path, meta.len(), mtime));
    }
    for c in cards { identity.push_str(&format!("\n{}:{}:{}:{}:{}", c.index, c.uuid, c.driver, c.total, c.free / 1024)); }
    let mut hash = 0xcbf29ce484222325u64;
    for b in identity.bytes() { hash ^= b as u64; hash = hash.wrapping_mul(0x100000001b3); }
    Ok(format!("{:016x}", hash))
}
fn cache_read(path: &Path, key: &str, time: u64) -> BTreeMap<String, Sample> {
    let mut samples = BTreeMap::new();
    let Ok(raw) = fs::read_to_string(path) else { return samples; };
    let mut lines = raw.lines();
    if lines.next() != Some(key) { return samples; }
    let Some(stamp) = lines.next().and_then(|v| v.parse::<u64>().ok()) else { return samples; };
    if stamp > time || time - stamp >= TTL { return samples; }
    for line in lines {
        let v: Vec<_> = line.split('\t').collect();
        if v.len() != 5 { continue; }
        if let (Ok(seconds), Ok(tokens), Ok(startup), Ok(vram)) =
            (v[1].parse::<f64>(), v[2].parse::<u32>(), v[3].parse::<f64>(), v[4].parse::<u64>()) {
            if seconds.is_finite() && seconds > 0.0 && tokens > 0 && startup.is_finite() && startup >= 0.0 {
                samples.insert(v[0].to_owned(), Sample { seconds, tokens, startup, vram });
            }
        }
    }
    samples
}
fn cache_write(path: &Path, key: &str, samples: &BTreeMap<String, Sample>, time: u64) -> io::Result<()> {
    if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
    let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()));
    let result = (|| {
        let mut f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        writeln!(f, "{}\n{}", key, time)?;
        for (name, s) in samples {
            writeln!(f, "{}\t{}\t{}\t{}\t{}", name, s.seconds, s.tokens, s.startup, s.vram)?;
        }
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    let _ = fs::remove_file(tmp);
    result
}

fn select(s: &Settings, profile: &str) -> io::Result<Option<String>> {
    let deadline = Instant::now() + TOTAL;
    let cards: Vec<_> = if s.backend == "cuda" {
        nvidia_cards(deadline).into_iter().filter(|c| visible(c, s.mask.as_deref(), &s.off)).collect()
    } else { Vec::new() };
    let used = if s.used.is_empty() { cards.iter().map(|c| c.index).collect() } else { s.used.clone() };
    let mut candidates = vec![Candidate { name: "cpu".into(), card: None, gpu: false }];
    if s.backend == "metal" {
        candidates.push(Candidate { name: "metal".into(), card: None, gpu: true });
    } else {
        let mut eligible = cards.clone();
        eligible.retain(|c| c.free >= RESERVE + 512);
        eligible.sort_by_key(|c| (used.contains(&c.index), std::cmp::Reverse(c.free), c.index));
        for c in eligible.into_iter().take(MAX_CARDS) {
            candidates.push(Candidate { name: format!("cuda:{}", c.index), card: Some(c), gpu: true });
        }
    }
    if candidates.len() == 1 { return Ok(None); }
    let key = key(s, &cards, profile)?;
    let mut samples = cache_read(&s.cache, &key, now());
    let mut changed = false;
    for c in &candidates {
        if samples.contains_key(&c.name) { continue; }
        let Ok(left) = remaining(deadline) else { break; };
        if left < Duration::from_secs(5) { break; }
        eprintln!("[strata] calibrating vision on {}", c.name);
        let stop = deadline.min(Instant::now() + Duration::from_secs(if c.gpu { 35 } else { 100 }));
        match probe(s, c, stop) {
            Ok(sample) => { samples.insert(c.name.clone(), sample); changed = true; }
            Err(e) => eprintln!("[strata] vision probe skipped {}: {}", c.name, e),
        }
    }
    if changed {
        if let Err(e) = cache_write(&s.cache, &key, &samples, now()) { eprintln!("[strata] vision calibration cache: {}", e); }
    }
    let Some(cpu) = samples.get("cpu") else { return Ok(None); };
    let mut winner = ("cpu", cpu.seconds);
    for c in candidates.iter().filter(|c| c.gpu) {
        let Some(sample) = samples.get(&c.name) else { continue; };
        if sample.tokens != cpu.tokens || sample.seconds >= cpu.seconds * 0.9 { continue; }
        if let Some(card) = &c.card {
            if card.free < sample.vram.max(RESERVE) + 512 { continue; }
        }
        let score = cost(sample, c.card.as_ref(), &used, s.text_seconds, s.parallel);
        if score < winner.1 { winner = (&c.name, score); }
    }
    eprintln!("[strata] vision placement: {}, {:.3}s/image, estimated total cost {:.3}s",
        winner.0, samples[winner.0].seconds, winner.1);
    Ok(Some(winner.0.to_owned()))
}

/// Invoked by the native executable before initializing any GPU backend.
/// The C++ host owns argv; Rust copies it and owns all calibration state.
#[no_mangle]
pub unsafe extern "C" fn strata_vision_calibrate(argc: c_int, argv: *const *const c_char) -> c_int {
    if argc < 2 || argv.is_null() { return 2; }
    let result = (|| -> io::Result<Option<String>> {
        let mut args = Vec::new();
        for i in 2..argc as usize {
            let ptr = unsafe { *argv.add(i) };
            if ptr.is_null() { return Err(invalid("null calibration argument")); }
            args.push(unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|_| invalid("invalid UTF-8 argument"))?.to_owned());
        }
        let s = settings(&args)?;
        let mut profile = String::new();
        io::stdin().lock().take(1_048_577).read_to_string(&mut profile)?;
        if profile.len() > 1_048_576 { return Err(invalid("calibration profile too large")); }
        select(&s, &profile)
    })();
    match result {
        Ok(Some(name)) => { println!("PLACEMENT {}", name); 0 }
        Ok(None) => { println!("PLACEMENT unchanged"); 0 }
        Err(e) => { eprintln!("[strata] native vision calibration: {}", e); 1 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn devices_and_masks() {
        let cards = parse_cards("0, GPU-a, 581.80, 12288, 11000\n1, GPU-b, 581.80, 32768, 25000\nbad\n");
        assert_eq!(cards.len(), 2);
        assert!(visible(&cards[1], Some("GPU-b"), &BTreeSet::new()));
        assert!(!visible(&cards[1], Some("0"), &BTreeSet::new()));
        assert!(!visible(&cards[1], None, &BTreeSet::from([1])));
        assert!(!visible(&cards[0], Some(""), &BTreeSet::new()));
    }
    #[test]
    fn cost_and_protocol() {
        let c = Card { index: 1, uuid: "GPU-b".into(), driver: "581".into(), total: 16000, free: 12000 };
        let sample = Sample { seconds: 1.0, tokens: 200, startup: 1.0, vram: 3000 };
        assert_eq!(cost(&sample, Some(&c), &BTreeSet::from([0]), 120., 1), 1.);
        assert_eq!(cost(&sample, Some(&c), &BTreeSet::from([1]), 120., 1), 31.);
        assert_eq!(parse_ok("OK 200 10 20 250").unwrap(), (200, 0.25));
        assert!(parse_ok("OK 200 10 21 250").is_err());
        assert!(parse_ok("OK 200 10 20 NaN").is_err());
    }
    #[test]
    fn cache_roundtrip_and_expiry() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.0.join("cache");
        let samples = BTreeMap::from([("cpu".into(), Sample { seconds: 2., tokens: 200, startup: 1., vram: 0 })]);
        cache_write(&path, "key", &samples, 100).unwrap();
        assert_eq!(cache_read(&path, "key", 101)["cpu"].tokens, 200);
        assert!(cache_read(&path, "wrong", 101).is_empty());
        assert!(cache_read(&path, "key", 100 + TTL).is_empty());
        assert!(cache_read(&path, "key", 99).is_empty());
        cache_write(&path, "new", &samples, 101).unwrap();
        assert_eq!(cache_read(&path, "new", 102).len(), 1);
    }
    #[test]
    fn sample_image_and_crc() {
        assert_eq!(crc32(b"123456789"), 0xcbf43926);
        let scratch = Scratch::new().unwrap();
        let path = scratch.0.join("sample.png");
        image(&path).unwrap();
        let raw = fs::read(path).unwrap();
        assert_eq!(&raw[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&raw[16..24], &[0, 0, 3, 0, 0, 0, 3, 0]);
    }
}
