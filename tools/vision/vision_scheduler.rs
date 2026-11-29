//! Adaptive native image-reader scheduling. Never overlaps shared-device
//! inference: the host may overlap only if the handshake advertises ASYNC 1.
use super::*;
use std::io::BufWriter;

const MIN_SAMPLES: u32 = 3;
const SWITCH_INTERVAL: u64 = 4;
const MAX_OBSERVATIONS: usize = 256;

#[derive(Clone, Copy, Debug, Default)]
struct Mean { n: u32, value: f64 }
impl Mean {
    fn add(&mut self, v: f64) {
        if !v.is_finite() || v < 0.0 { return; }
        self.n = self.n.saturating_add(1);
        self.value += (v - self.value) / self.n.min(16) as f64;
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Stats { wall: Mean, encode: Mean, prefill: Mean, decode: Mean }
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Bucket(u32, u32, u32);
fn bucket(prompt: u32, output: u32, images: u32) -> Bucket {
    Bucket(prompt.max(1).ilog2(), output.max(1).ilog2(), images.clamp(1, 8))
}
#[derive(Default)]
struct Policy {
    stats: BTreeMap<(String, Bucket), Stats>,
    total: BTreeMap<String, u32>,
    turns: u64,
    last_switch: u64,
    failed_until: BTreeMap<String, u64>,
}
impl Policy {
    fn observe(&mut self, name: &str, work: Bucket, prompt: u32, output: u32, images: u32,
               encode: f64, prefill: f64, decode: f64, wall: f64) {
        if prompt == 0 || output < 2 || images == 0 ||
            ![encode, prefill, decode, wall].iter().all(|x| x.is_finite() && *x > 0.0) { return; }
        let key = (name.to_owned(), work);
        if !self.stats.contains_key(&key) && self.stats.len() >= MAX_OBSERVATIONS {
            if let Some(k) = self.stats.keys().next().cloned() { self.stats.remove(&k); }
        }
        let s = self.stats.entry(key).or_default();
        s.wall.add(wall); s.encode.add(encode / images as f64);
        s.prefill.add(prefill / prompt as f64); s.decode.add(decode / output as f64);
        let n = self.total.entry(name.to_owned()).or_default();
        *n = n.saturating_add(1);
    }
    fn choose(&self, current: &str, candidates: &[Candidate], work: Bucket) -> String {
        if self.turns.saturating_sub(self.last_switch) < SWITCH_INTERVAL { return current.into(); }
        let available = |name: &str| self.failed_until.get(name).copied().unwrap_or(0) <= self.turns;
        let current_stats = self.stats.get(&(current.to_owned(), work));
        if self.turns % SWITCH_INTERVAL == 0 {
            if let Some(c) = candidates.iter().filter(|c| c.name != current && available(&c.name))
                .filter(|c| self.stats.get(&(c.name.clone(), work)).map_or(0, |s| s.wall.n) < MIN_SAMPLES)
                .min_by_key(|c| self.total.get(&c.name).copied().unwrap_or(0)) {
                return c.name.clone();
            }
        }
        let Some(base) = current_stats.filter(|s| s.wall.n >= MIN_SAMPLES) else { return current.into(); };
        let mut best = (current.to_owned(), base.wall.value);
        for c in candidates.iter().filter(|c| available(&c.name)) {
            if let Some(s) = self.stats.get(&(c.name.clone(), work)).filter(|s| s.wall.n >= MIN_SAMPLES) {
                if s.wall.value < best.1 && s.prefill.value <= base.prefill.value * 1.20
                    && s.decode.value <= base.decode.value * 1.20 {
                    best = (c.name.clone(), s.wall.value);
                }
            }
        }
        if best.1 < base.wall.value * 0.88 { best.0 } else { current.into() }
    }
    fn failed(&mut self, name: &str) {
        self.failed_until.insert(name.into(), self.turns.saturating_add(16));
        self.last_switch = self.turns;
    }
}

struct Reader { process: Process, width: u32 }
impl Reader {
    fn start(s: &Settings, c: &Candidate, deadline: Instant) -> io::Result<Self> {
        let mut cmd = Command::new(if c.gpu { &s.gpu } else { &s.cpu });
        cmd.stdin(Stdio::piped()).arg("--mmproj").arg(&s.mmproj).arg("--model").arg(&s.model)
            .arg("--max-tokens").arg(s.max_tokens.to_string());
        if s.min_tokens > 0 { cmd.arg("--min-tokens").arg(s.min_tokens.to_string()); }
        if c.gpu { cmd.arg("--gpu"); } else if s.threads > 0 { cmd.arg("--threads").arg(s.threads.to_string()); }
        if let Some(card) = &c.card {
            cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").env("CUDA_VISIBLE_DEVICES", &card.uuid);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::process::CommandExt;
            extern "C" { fn prctl(option: c_int, ...) -> c_int; fn getppid() -> c_int; }
            let parent = std::process::id() as c_int;
            unsafe {
                cmd.pre_exec(move || {
                    if prctl(1, 9 as c_int, 0 as c_int, 0 as c_int, 0 as c_int) != 0 || getppid() != parent {
                        return Err(io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        let mut process = Process::spawn(&mut cmd)?;
        loop {
            let line = process.line(deadline)?;
            if line.starts_with("ERR ") { return Err(invalid(&line)); }
            if let Some(width) = line.strip_prefix("READY ").and_then(|x| x.split_whitespace().next())
                .and_then(|x| x.parse::<u32>().ok()).filter(|x| *x > 0) {
                return Ok(Self { process, width });
            }
        }
    }
    fn send(&mut self, line: &str) -> io::Result<()> {
        let input = self.process.child.stdin.as_mut().ok_or_else(|| invalid("reader stdin closed"))?;
        writeln!(input, "{}", line)?; input.flush()
    }
    fn encode(&mut self, line: &str, deadline: Instant) -> io::Result<String> {
        self.send(line)?;
        loop {
            let reply = self.process.line(deadline)?;
            if reply.starts_with("ERR ") { return Ok(reply); }
            if reply.starts_with("OK ") { parse_ok(&reply)?; return Ok(reply); }
        }
    }
    fn stop(mut self) {
        let _ = self.send("QUIT");
        let _ = self.process.wait(Instant::now() + Duration::from_secs(3));
    }
}

struct Scheduler {
    settings: Settings, candidates: Vec<Candidate>, reader: Option<Reader>,
    current: String, width: u32, policy: Policy, work: Bucket,
    pending: bool, async_safe: bool,
}
impl Scheduler {
    fn new(settings: Settings, initial: &str) -> io::Result<Self> {
        if settings.backend != "cuda" || settings.used.is_empty() {
            return Err(invalid("runtime scheduling requires a known CUDA engine device set"));
        }
        let mut cards: Vec<_> = nvidia_cards(Instant::now() + Duration::from_secs(5)).into_iter()
            .filter(|c| visible(c, settings.mask.as_deref(), &settings.off)).collect();
        let shared_initial = initial.strip_prefix("cuda:").and_then(|v| v.parse::<u32>().ok())
            .map_or(false, |i| settings.used.contains(&i));
        let spare = cards.iter().any(|c| !settings.used.contains(&c.index) && c.free >= RESERVE + 512);
        let async_safe = spare && !shared_initial;
        let mut candidates = vec![Candidate { name: "cpu".into(), gpu: false, card: None }];
        cards.sort_by_key(|c| (settings.used.contains(&c.index), std::cmp::Reverse(c.free), c.index));
        for c in cards.into_iter().filter(|c| !async_safe || !settings.used.contains(&c.index)).take(MAX_CARDS) {
            candidates.push(Candidate { name: format!("cuda:{}", c.index), gpu: true, card: Some(c) });
        }
        let mut scheduler = Self { settings, candidates, reader: None, current: "cpu".into(), width: 0,
            policy: Policy::default(), work: bucket(1024, 128, 1), pending: false, async_safe };
        let start = if scheduler.candidates.iter().any(|c| c.name == initial) { initial } else { "cpu" };
        if scheduler.open(start).is_err() { scheduler.open("cpu")?; }
        Ok(scheduler)
    }
    fn open(&mut self, name: &str) -> io::Result<()> {
        let c = self.candidates.iter().find(|c| c.name == name).ok_or_else(|| invalid("unknown vision placement"))?;
        if let Some(card) = &c.card {
            let fresh = nvidia_cards(Instant::now() + Duration::from_secs(5)).into_iter().find(|x| x.uuid == card.uuid)
                .ok_or_else(|| invalid("GPU disappeared"))?;
            if fresh.free < RESERVE + 512 { return Err(invalid("GPU lacks vision headroom")); }
        }
        let reader = Reader::start(&self.settings, c, Instant::now() + Duration::from_secs(35))?;
        if self.width != 0 && reader.width != self.width { return Err(invalid("embedding width changed")); }
        self.width = reader.width; self.current = name.to_owned(); self.reader = Some(reader);
        Ok(())
    }
    fn migrate(&mut self, name: &str) {
        if name == self.current && self.reader.is_some() { return; }
        let old = self.current.clone();
        if let Some(reader) = self.reader.take() { reader.stop(); }
        if let Err(e) = self.open(name) {
            eprintln!("[strata] vision migration {} -> {} rejected: {}", old, name, e);
            self.policy.failed(name);
            if self.open(&old).is_err() { let _ = self.open("cpu"); }
        } else {
            self.policy.last_switch = self.policy.turns;
            eprintln!("[strata] vision migrated {} -> {}", old, name);
        }
    }
    fn begin(&mut self, prompt: u32, output: u32, images: u32) {
        self.work = bucket(prompt, output, images); self.pending = true;
    }
    fn observe(&mut self, line: &str) {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 11 || fields[0] != "OBS" || !self.candidates.iter().any(|c| c.name == fields[1]) { return; }
        if let (Ok(hint_prompt), Ok(hint_output), Ok(images), Ok(prompt), Ok(output), Ok(enc), Ok(pp), Ok(tg), Ok(wall)) =
            (fields[2].parse(), fields[3].parse(), fields[4].parse(), fields[5].parse(), fields[6].parse(),
             fields[7].parse(), fields[8].parse(), fields[9].parse(), fields[10].parse()) {
            self.policy.observe(fields[1], bucket(hint_prompt, hint_output, images), prompt, output, images, enc, pp, tg, wall);
        }
    }
    fn encode(&mut self, line: &str) -> String {
        if self.pending {
            self.pending = false;
            self.policy.turns = self.policy.turns.saturating_add(1);
            let next = self.policy.choose(&self.current, &self.candidates, self.work);
            self.migrate(&next);
        }
        if self.reader.is_none() { let _ = self.open("cpu"); }
        let result = self.reader.as_mut().ok_or_else(|| invalid("no reader available"))
            .and_then(|r| r.encode(line, Instant::now() + Duration::from_secs(120)));
        match result {
            Ok(reply) if reply.starts_with("OK ") => format!("{} {}", reply, self.current),
            Ok(reply) => reply,
            Err(e) => {
                let failed = self.current.clone();
                self.policy.failed(&failed); self.reader.take();
                eprintln!("[strata] vision reader {} failed: {}", failed, e);
                if failed != "cpu" && self.open("cpu").is_ok() {
                    if let Some(reader) = self.reader.as_mut() {
                        if let Ok(reply) = reader.encode(line, Instant::now() + Duration::from_secs(60)) {
                            return if reply.starts_with("OK ") { format!("{} cpu", reply) } else { reply };
                        }
                    }
                }
                self.reader.take();
                "ERR runtime vision reader failed; retry the request".into()
            }
        }
    }
}
impl Drop for Scheduler {
    fn drop(&mut self) { if let Some(reader) = self.reader.take() { reader.stop(); } }
}
fn run(args: Vec<String>) -> io::Result<()> {
    let initial = args.chunks_exact(2).find(|p| p[0] == "--initial").map(|p| p[1].clone())
        .ok_or_else(|| invalid("missing initial placement"))?;
    let mut scheduler = Scheduler::new(settings(&args)?, &initial)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(out, "READY {} ASYNC {}", scheduler.width, u8::from(scheduler.async_safe))?;
    out.flush()?;
    let (tx, rx) = mpsc::sync_channel::<String>(32);
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break; };
            let quit = line == "QUIT";
            if tx.send(line).is_err() || quit { break; }
        }
    });
    for line in rx {
        if line == "QUIT" { break; }
        if line.starts_with("OBS ") { scheduler.observe(&line); continue; }
        if let Some(rest) = line.strip_prefix("BEGIN ") {
            let fields: Vec<_> = rest.split_whitespace().collect();
            if fields.len() == 3 {
                if let (Ok(p), Ok(o), Ok(i)) = (fields[0].parse(), fields[1].parse(), fields[2].parse()) {
                    scheduler.begin(p, o, i);
                }
            }
            continue;
        }
        if line.starts_with("ENC ") { writeln!(out, "{}", scheduler.encode(&line))?; }
        else { writeln!(out, "ERR expected ENC, BEGIN, OBS or QUIT")?; }
        out.flush()?;
    }
    Ok(())
}

#[no_mangle]
pub unsafe extern "C" fn strata_vision_schedule(argc: c_int, argv: *const *const c_char) -> c_int {
    if argc < 2 || argv.is_null() { return 2; }
    let result = (|| -> io::Result<()> {
        let mut args = Vec::new();
        for i in 2..argc as usize {
            let ptr = unsafe { *argv.add(i) };
            if ptr.is_null() { return Err(invalid("null scheduling argument")); }
            args.push(unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|_| invalid("invalid UTF-8 argument"))?.to_owned());
        }
        run(args)
    })();
    match result {
        Ok(()) => 0,
        Err(e) => { println!("ERR runtime vision scheduler: {}", e.to_string().replace(['\r', '\n'], " ")); 1 }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn candidates() -> Vec<Candidate> {
        vec![Candidate { name: "cpu".into(), card: None, gpu: false },
             Candidate { name: "cuda:1".into(), card: None, gpu: true }]
    }
    #[test]
    fn compares_matched_work_and_rejects_decode_regression() {
        let mut p = Policy::default(); p.turns = 7;
        for _ in 0..MIN_SAMPLES {
            p.observe("cpu", bucket(1024, 128, 1), 1024, 128, 1, 2000., 1000., 1000., 4000.);
            p.observe("cuda:1", bucket(1024, 128, 1), 1024, 128, 1, 100., 1000., 1500., 2600.);
        }
        let b = bucket(1024, 128, 1);
        assert_eq!(p.choose("cpu", &candidates(), b), "cpu");
        for _ in 0..20 { p.observe("cuda:1", bucket(1024, 128, 1), 1024, 128, 1, 100., 1000., 900., 2000.); }
        assert_eq!(p.choose("cpu", &candidates(), b), "cuda:1");
        assert_eq!(p.choose("cpu", &candidates(), bucket(32768, 128, 1)), "cpu");
    }
    #[test]
    fn cooldown_and_failed_device_backoff() {
        let mut p = Policy::default(); p.turns = 4;
        assert_eq!(p.choose("cpu", &candidates(), bucket(1024, 128, 1)), "cuda:1");
        p.failed("cuda:1"); p.turns = 8;
        assert_eq!(p.choose("cpu", &candidates(), bucket(1024, 128, 1)), "cpu");
    }
}
