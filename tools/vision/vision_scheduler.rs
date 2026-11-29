//! Adaptive native image-reader scheduling. Never overlaps shared-device
//! inference: the host may overlap only if the handshake advertises ASYNC 1.
use super::*;
use std::io::BufWriter;

const MIN_SAMPLES: u32 = 3;
const SWITCH_INTERVAL: u64 = 4;
// Amortize a cold reader start over the minimum residency interval.
const MIGRATION_HORIZON: f64 = SWITCH_INTERVAL as f64;
const MAX_OBSERVATIONS: usize = 256;
const PROFILE_TTL: u64 = 30 * 86400;
const PROFILE_VERSION: &str = "vision-runtime-v1";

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
struct Bucket(u32, u32, u32, u32);
fn bucket(prompt: u32, output: u32, images: u32) -> Bucket {
    Bucket(prompt.max(1).ilog2(), output.max(1).ilog2(), images.clamp(1, 8), 0)
}
#[derive(Clone, Debug, Default)]
struct Pressure {
    active: u32, queued: u32, kv_tokens: u64, kv_capacity: u64,
    kv_growth: u64, cache_mib: u64, cache_full_mib: u64,
    hit: Option<f64>, offload: Option<f64>, links: BTreeMap<u32, f64>,
    kv_alloc_cells: u64, kv_alloc_bytes: u64, kv_full_bytes: u64, kv_step_cells: u64, kv_next_bytes: u64,
}
impl Pressure {
    fn demand(&self) -> u32 { self.active.saturating_add(self.queued).min(4) }
    fn kv_risk(&self) -> f64 {
        if self.kv_capacity == 0 { return 0.0; }
        (self.kv_tokens.saturating_add(self.kv_growth) as f64 / self.kv_capacity as f64).min(2.0)
    }
    fn cache_risk(&self) -> f64 {
        let shrink = if self.cache_full_mib > 0 {
            1.0 - (self.cache_mib as f64 / self.cache_full_mib as f64).min(1.0)
        } else { 0.0 };
        let miss = self.hit.map_or(0.0, |h| 1.0 - h);
        shrink.max(miss).max(self.offload.unwrap_or(0.0))
    }
    fn link_risk(&self) -> f64 { self.links.values().copied().fold(0.0, f64::max) }
    fn parse(line: &str) -> Option<Self> {
        let f: Vec<_> = line.split_whitespace().collect();
        if f.len() < 10 || f[0] != "PRESS" { return None; }
        let fraction = |s: &str| s.parse::<f64>().ok().filter(|x| x.is_finite() && (0.0..=1.0).contains(x));
        let mut p = Self {
            active: f[1].parse().ok()?, queued: f[2].parse().ok()?,
            kv_tokens: f[3].parse().ok()?, kv_capacity: f[4].parse().ok()?,
            kv_growth: f[5].parse().ok()?, cache_mib: f[6].parse().ok()?,
            cache_full_mib: f[7].parse().ok()?, hit: fraction(f[8]), offload: fraction(f[9]),
            links: BTreeMap::new(), ..Self::default()
        };
        // NVML reports MiB/s per direction; compare the busier direction to
        // the nominal link capacity. This is endpoint pressure, not a fabric map.
        for item in f.iter().skip(10) {
            let v: Vec<_> = item.split(':').collect();
            if v.len() == 6 && v[0] == "KV" {
                if let (Ok(cells), Ok(mapped), Ok(full), Ok(step), Ok(next)) =
                    (v[1].parse::<u64>(), v[2].parse::<u64>(), v[3].parse::<u64>(), v[4].parse::<u64>(), v[5].parse::<u64>()) {
                    if cells > 0 && step > 0 && mapped > 0 && full >= mapped && next <= full {
                        p.kv_alloc_cells = cells; p.kv_alloc_bytes = mapped; p.kv_full_bytes = full;
                        p.kv_step_cells = step; p.kv_next_bytes = next;
                    }
                }
                continue;
            }
            if v.len() != 5 { continue; }
            if let (Ok(i), Ok(rx), Ok(tx), Ok(gen), Ok(width)) =
                (v[0].parse::<u32>(), v[1].parse::<f64>(), v[2].parse::<f64>(), v[3].parse::<u32>(), v[4].parse::<u32>()) {
                let lane = match gen { 1 => 238., 2 => 477., 3 => 939., 4 => 1878., 5 => 3755., 6 => 7500., _ => 0. };
                if lane > 0. && width > 0 && rx.is_finite() && tx.is_finite() && rx >= 0. && tx >= 0. {
                    p.links.insert(i, (rx.max(tx) / (lane * width as f64)).min(2.0));
                }
            }
        }
        Some(p)
    }
    fn projected_growth_bytes(&self) -> Option<u64> {
        if self.kv_alloc_cells == 0 || self.kv_step_cells == 0 { return None; }
        let needed = self.kv_tokens.saturating_add(self.kv_growth).min(self.kv_capacity);
        let cells = needed.saturating_sub(self.kv_alloc_cells);
        if cells == 0 { return Some(0); }
        let steps = cells.saturating_add(self.kv_step_cells - 1) / self.kv_step_cells;
        // First step is exact at the last allocator observation. Later steps
        // are forecast from that granularity and bounded by full mapping size.
        Some(if steps == 1 { self.kv_next_bytes } else {
            self.kv_next_bytes.saturating_mul(steps)
                .min(self.kv_full_bytes.saturating_sub(self.kv_alloc_bytes))
        })
    }
    fn severe(&self) -> bool {
        self.kv_risk() >= 0.85 || self.cache_risk() >= 0.35 ||
        self.link_risk() >= 0.70 || self.demand() >= 2
    }
}

// NVIDIA's topology matrix provides route classes, not measured switch
// uplink bandwidth. Close PCIe relatives receive a contention penalty.
#[derive(Default)]
struct Topology { routes: BTreeMap<(u32, u32), String> }
impl Topology {
    fn parse(raw: &str) -> Self {
        let mut topo = Self::default();
        let gpu = |x: &str| x.strip_prefix("GPU").and_then(|s| s.parse::<u32>().ok());
        let mut columns = Vec::new();
        for line in raw.lines() {
            let fields: Vec<_> = line.split_whitespace().collect();
            if fields.is_empty() { continue; }
            if columns.is_empty() {
                columns = fields.iter().map_while(|x| gpu(x)).collect();
                continue;
            }
            let Some(row) = gpu(fields[0]) else { continue; };
            for (&column, value) in columns.iter().zip(fields.iter().skip(1)) {
                if ["PIX", "PXB", "PHB", "NODE", "SYS"].contains(value) {
                    topo.routes.insert((row, column), (*value).to_owned());
                }
            }
        }
        topo
    }
    fn discover() -> Self {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args(["topo", "-m"]);
        capture(&mut cmd, Instant::now() + Duration::from_secs(4)).map(|s| Self::parse(&s)).unwrap_or_default()
    }
    fn contention(&self, index: u32, used: &BTreeSet<u32>, pressure: &Pressure) -> f64 {
        used.iter().filter(|&&i| i != index).map(|&i| {
            let route = self.routes.get(&(index, i)).map(String::as_str);
            let weight = match route { Some("PIX") => 0.85, Some("PXB") => 0.65,
                Some("PHB") => 0.4, Some("NODE") => 0.2, _ => 0.0 };
            pressure.links.get(&i).copied().unwrap_or(0.0) * weight
        }).sum::<f64>().min(1.0)
    }
}

#[derive(Default)]
struct Policy {
    stats: BTreeMap<(String, Bucket), Stats>,
    total: BTreeMap<String, u32>,
    loads: BTreeMap<String, Mean>,
    stops: BTreeMap<String, Mean>,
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
    fn migration_ms(&self, from: &str, to: &str) -> f64 {
        if from == to { return 0.0; }
        let load = self.loads.get(to).map_or(0.0, |m| m.value);
        let stop = self.stops.get(from).map_or(0.0, |m| m.value);
        load + stop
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
                let adjusted = s.wall.value + self.migration_ms(current, &c.name) / MIGRATION_HORIZON;
                if adjusted < best.1 && s.prefill.value <= base.prefill.value * 1.20
                    && s.decode.value <= base.decode.value * 1.20 {
                    best = (c.name.clone(), adjusted);
                }
            }
        }
        if best.1 < base.wall.value * 0.88 { best.0 } else { current.into() }
    }
    fn load(path: &Path, key: &str, candidates: &[Candidate]) -> Self {
        let mut p = Self::default();
        let Ok(meta) = fs::metadata(path) else { return p; };
        if meta.len() > 1_048_576 { return p; }
        let Ok(raw) = fs::read_to_string(path) else { return p; };
        let mut lines = raw.lines();
        if lines.next() != Some(key) { return p; }
        let Some(stamp) = lines.next().and_then(|x| x.parse::<u64>().ok()) else { return p; };
        if stamp > now() || now() - stamp >= PROFILE_TTL { return p; }
        // Older v1 profiles contain only workload rows; retain them.
        for line in lines.take(MAX_OBSERVATIONS + 2 * (MAX_CARDS + 1)) {
            let f: Vec<_> = line.split('\t').collect();
            if f.len() == 4 && (f[0] == "LOAD" || f[0] == "STOP") {
                if candidates.iter().any(|c| c.name == f[1]) {
                    if let (Ok(n), Ok(value)) = (f[2].parse::<u32>(), f[3].parse::<f64>()) {
                        if n > 0 && value.is_finite() && value >= 0.0 {
                            let map = if f[0] == "LOAD" { &mut p.loads } else { &mut p.stops };
                            map.insert(f[1].to_owned(), Mean { n, value });
                        }
                    }
                }
                continue;
            }
            if p.stats.len() >= MAX_OBSERVATIONS { continue; }
            if f.len() != 13 || !candidates.iter().any(|c| c.name == f[0]) { continue; }
            let parsed = (|| -> Option<(Bucket, Stats)> {
                let b = Bucket(f[1].parse().ok()?, f[2].parse().ok()?, f[3].parse().ok()?, f[4].parse().ok()?);
                if b.0 > 31 || b.1 > 31 || !(1..=8).contains(&b.2) || b.3 > 4 { return None; }
                let mean = |i: usize| -> Option<Mean> {
                    let n: u32 = f[i].parse().ok()?;
                    let value: f64 = f[i + 1].parse().ok()?;
                    (n > 0 && value.is_finite() && value > 0.0).then_some(Mean { n, value })
                };
                Some((b, Stats { wall: mean(5)?, encode: mean(7)?, prefill: mean(9)?, decode: mean(11)? }))
            })();
            if let Some((b, stats)) = parsed {
                p.stats.insert((f[0].to_owned(), b), stats);
                let n = p.total.entry(f[0].to_owned()).or_default();
                *n = n.saturating_add(stats.wall.n);
            }
        }
        p
    }
    fn save(&self, path: &Path, key: &str) -> io::Result<()> {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent)?; }
        let tmp = path.with_extension(format!("tmp-{}-{}", std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()));
        let result = (|| {
            let mut file = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
            writeln!(file, "{}\n{}", key, now())?;
            for (label, map) in [("LOAD", &self.loads), ("STOP", &self.stops)] {
                for (name, m) in map { writeln!(file, "{}\t{}\t{}\t{}", label, name, m.n, m.value)?; }
            }
            for ((name, b), s) in &self.stats {
                write!(file, "{}\t{}\t{}\t{}\t{}", name, b.0, b.1, b.2, b.3)?;
                for m in [s.wall, s.encode, s.prefill, s.decode] { write!(file, "\t{}\t{}", m.n, m.value)?; }
                writeln!(file)?;
            }
            file.sync_all()?;
            drop(file);
            fs::rename(&tmp, path)
        })();
        let _ = fs::remove_file(tmp);
        result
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
    pressure: Pressure, topology: Topology, profile_path: PathBuf, profile_key: String, dirty: bool,
    last_warm: Option<Instant>,
}
impl Scheduler {
    fn new(settings: Settings, initial: &str, profile: &str) -> io::Result<Self> {
        if settings.backend != "cuda" || settings.used.is_empty() {
            return Err(invalid("runtime scheduling requires a known CUDA engine device set"));
        }
        let mut cards: Vec<_> = nvidia_cards(Instant::now() + Duration::from_secs(5)).into_iter()
            .filter(|c| visible(c, settings.mask.as_deref(), &settings.off)).collect();
        let shared_initial = initial.strip_prefix("cuda:").and_then(|v| v.parse::<u32>().ok())
            .map_or(false, |i| settings.used.contains(&i));
        let spare = cards.iter().any(|c| !settings.used.contains(&c.index) && c.free >= RESERVE + 512);
        let async_safe = spare && !shared_initial;
        if settings.parallel > 1 && !async_safe {
            return Err(invalid("batched inference requires isolated vision devices"));
        }
        let mut candidates = vec![Candidate { name: "cpu".into(), gpu: false, card: None }];
        cards.sort_by_key(|c| (settings.used.contains(&c.index), std::cmp::Reverse(c.free), c.index));
        for c in cards.into_iter().filter(|c| !async_safe || !settings.used.contains(&c.index)).take(MAX_CARDS) {
            candidates.push(Candidate { name: format!("cuda:{}", c.index), gpu: true, card: Some(c) });
        }
        // Reuse the startup fingerprint machinery, excluding transient free
        // VRAM: pressure varies every request and is handled by the predictor.
        let mut identity: Vec<_> = candidates.iter().filter_map(|c| c.card.clone()).collect();
        identity.sort_by_key(|c| c.index);
        for c in &mut identity { c.free = 0; }
        let profile_key = key(&settings, &identity, &format!("{PROFILE_VERSION}:{profile}")).unwrap_or_default();
        let profile_path = settings.cache.with_extension("runtime-v1.tsv");
        let policy = if profile_key.is_empty() { Policy::default() } else { Policy::load(&profile_path, &profile_key, &candidates) };
        eprintln!("[strata] vision runtime: restored {} performance buckets", policy.stats.len());
        let mut scheduler = Self { settings, candidates, reader: None, current: "cpu".into(), width: 0,
            policy, work: bucket(1024, 128, 1), pending: false, async_safe,
            pressure: Pressure::default(), topology: Topology::discover(), profile_path, profile_key, dirty: false,
            last_warm: None };
        let start = if scheduler.candidates.iter().any(|c| c.name == initial) { initial } else { "cpu" };
        if scheduler.open(start).is_err() { scheduler.open("cpu")?; }
        Ok(scheduler)
    }
    fn open(&mut self, name: &str) -> io::Result<()> {
        self.open_for(name, Duration::from_secs(35))
    }
    fn open_for(&mut self, name: &str, limit: Duration) -> io::Result<()> {
        let c = self.candidates.iter().find(|c| c.name == name).ok_or_else(|| invalid("unknown vision placement"))?;
        if let Some(card) = &c.card {
            let fresh = nvidia_cards(Instant::now() + Duration::from_secs(5)).into_iter().find(|x| x.uuid == card.uuid)
                .ok_or_else(|| invalid("GPU disappeared"))?;
            if fresh.free < RESERVE + 512 { return Err(invalid("GPU lacks vision headroom")); }
        }
        let start = Instant::now();
        let reader = Reader::start(&self.settings, c, start + limit)?;
        if self.width != 0 && reader.width != self.width { return Err(invalid("embedding width changed")); }
        self.policy.loads.entry(name.to_owned()).or_default().add(start.elapsed().as_secs_f64() * 1000.0);
        self.dirty = true;
        self.width = reader.width; self.current = name.to_owned(); self.reader = Some(reader);
        self.save();
        Ok(())
    }
    fn stop_reader(&mut self) -> bool {
        if let Some(reader) = self.reader.take() {
            let start = Instant::now();
            reader.stop();
            self.policy.stops.entry(self.current.clone()).or_default().add(start.elapsed().as_secs_f64() * 1000.0);
            self.dirty = true;
            return true;
        }
        false
    }
    fn migrate(&mut self, name: &str) {
        if name == self.current && self.reader.is_some() { return; }
        let old = self.current.clone();
        self.stop_reader();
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
        self.work = bucket(prompt, output, images);
        self.work.3 = self.pressure.demand();
        self.pending = true;
    }
    fn save(&mut self) {
        if self.dirty && !self.profile_key.is_empty() {
            match self.policy.save(&self.profile_path, &self.profile_key) {
                Ok(()) => self.dirty = false,
                Err(e) => eprintln!("[strata] vision runtime profile: {}", e),
            }
        }
    }
    fn predicted(&self, preferred: &str, cards: &[Card]) -> String {
        let fresh = |c: &Candidate| c.card.as_ref().and_then(|card| cards.iter().find(|x| x.uuid == card.uuid));
        let safe = |c: &Candidate| {
            if !c.gpu { return true; }
            let Some(card) = fresh(c) else { return false; };
            let shared = self.settings.used.contains(&card.index);
            let own = c.name == self.current && self.reader.is_some();
            // Forecast extra headroom for growing KV and queued demand on
            // language GPUs. No invented bytes/token: use token occupancy
            // as a dimensionless risk and a conservative reserve margin.
            let extra = if shared {
                self.pressure.projected_growth_bytes().map(|b| b.saturating_add((1 << 20) - 1) >> 20)
                    .unwrap_or((self.pressure.kv_risk().min(1.0) * 1024.0) as u64)
                    .saturating_add(256 * self.pressure.demand() as u64)
            } else { 0 };
            let minimum: u64 = if own { 512 } else { RESERVE + 512 };
            card.free >= minimum.saturating_add(extra) &&
                !(shared && self.pressure.severe()) &&
                self.pressure.links.get(&card.index).copied().unwrap_or(0.0)
                    + self.topology.contention(card.index, &self.settings.used, &self.pressure) < 0.85
        };
        let eligible = |c: &Candidate| safe(c) && (c.name == self.current ||
            self.policy.failed_until.get(&c.name).copied().unwrap_or(0) <= self.policy.turns);
        if self.candidates.iter().any(|c| c.name == preferred && eligible(c)) {
            return preferred.into();
        }
        // Pressure may override the normal cooldown to evacuate a shared
        // device; prefer an eligible spare with learned cost, otherwise CPU.
        self.candidates.iter().filter(|c| eligible(c)).min_by(|a, b| {
            let score = |c: &Candidate| {
                let measured = self.policy.stats.get(&(c.name.clone(), self.work))
                    .map(|s| s.wall.value).unwrap_or(if c.gpu { 100_000.0 } else { 110_000.0 });
                let link = c.card.as_ref().and_then(|x| self.pressure.links.get(&x.index)).copied().unwrap_or(0.0);
                let path = c.card.as_ref().map_or(0.0, |x| self.topology.contention(x.index, &self.settings.used, &self.pressure));
                measured * (1.0 + link + path)
                    + self.policy.migration_ms(&self.current, &c.name) * (1.0 + link + path) / MIGRATION_HORIZON
            };
            score(a).total_cmp(&score(b))
        }).map(|c| c.name.clone()).unwrap_or_else(|| "cpu".into())
    }
    fn warm(&mut self) {
        // WARM is a best-effort, no-response idle hint. Only pre-load a
        // spare GPU; never occupy a language device behind the server FIFO.
        if self.reader.is_some() || self.pending || self.pressure.demand() != 0 ||
            self.pressure.link_risk() >= 0.70 ||
            self.last_warm.is_some_and(|t| t.elapsed() < Duration::from_secs(30)) {
            return;
        }
        self.last_warm = Some(Instant::now());
        let fresh = nvidia_cards(Instant::now() + Duration::from_secs(3));
        let choice = self.candidates.iter().filter(|c| {
            let Some(card) = &c.card else { return false; };
            if self.settings.used.contains(&card.index) ||
                self.policy.failed_until.get(&c.name).copied().unwrap_or(0) > self.policy.turns {
                return false;
            }
            // Only prewarm devices with a measured fast startup. Long or
            // unknown loads remain on demand to limit admission interference.
            if !self.policy.loads.get(&c.name).is_some_and(|m| m.n > 0 && m.value <= 5000.0) {
                return false;
            }
            fresh.iter().any(|x| x.uuid == card.uuid && x.free >= RESERVE + 1024) &&
                self.topology.contention(card.index, &self.settings.used, &self.pressure) < 0.50
        }).min_by(|a, b| {
            let score = |c: &Candidate| {
                let startup = self.policy.loads.get(&c.name).map_or(5000., |m| m.value);
                let wall = self.policy.stats.get(&(c.name.clone(), self.work))
                    .map_or(100_000., |s| s.wall.value);
                startup + wall
            };
            score(a).total_cmp(&score(b))
        }).map(|c| c.name.clone());
        if let Some(name) = choice {
            match self.open_for(&name, Duration::from_secs(6)) {
                Ok(()) => {
                    self.policy.last_switch = self.policy.turns;
                    eprintln!("[strata] vision idle preload ready on {}", name);
                }
                Err(e) => {
                    self.policy.failed(&name);
                    eprintln!("[strata] vision idle preload deferred on {}: {}", name, e);
                }
            }
        }
    }
    fn preflight(&mut self) -> Option<(u32, u64)> {
        // Host calls this only under its single-inference FIFO. Do not load
        // another model for a text request: release residency and defer the
        // destination load to the next uncached picture.
        let card = self.candidates.iter().find(|c| c.name == self.current).and_then(|c| c.card.clone())?;
        if !self.settings.used.contains(&card.index) || self.reader.is_none() { return None; }
        let fresh = nvidia_cards(Instant::now() + Duration::from_secs(4));
        let low = fresh.iter().find(|x| x.uuid == card.uuid).map_or(false, |x| {
            let need = self.pressure.projected_growth_bytes().map(|b| b.saturating_add((1 << 20) - 1) >> 20).unwrap_or(0);
            x.free < 512u64.saturating_add(need)
        });
        if !low && !self.pressure.severe() { return None; }
        let before = fresh.iter().find(|x| x.uuid == card.uuid).map(|x| x.free);
        self.stop_reader();
        // Driver accounting can lag process exit. A bounded second sample
        // confirms reclamation; never invent freed bytes when either is absent.
        thread::sleep(Duration::from_millis(100));
        let after = nvidia_cards(Instant::now() + Duration::from_secs(4))
            .into_iter().find(|x| x.uuid == card.uuid).map(|x| x.free);
        let freed = before.zip(after).map_or(0, |(a, b)| b.saturating_sub(a));
        eprintln!("[strata] proactive vision evacuation from {} before inference ({} MiB observed free)", self.current, freed);
        self.current = "cpu".into();
        self.pending = false;
        self.policy.last_switch = self.policy.turns;
        self.save();
        Some((card.index, freed))
    }
    fn observe(&mut self, line: &str) {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() != 12 || fields[0] != "OBS" || !self.candidates.iter().any(|c| c.name == fields[1]) { return; }
        if let (Ok(hint_prompt), Ok(hint_output), Ok(images), Ok(prompt), Ok(output), Ok(enc), Ok(pp), Ok(tg), Ok(wall), Ok(demand)) =
            (fields[2].parse(), fields[3].parse(), fields[4].parse(), fields[5].parse(), fields[6].parse(),
             fields[7].parse(), fields[8].parse(), fields[9].parse(), fields[10].parse(), fields[11].parse::<u32>()) {
            let mut work = bucket(hint_prompt, hint_output, images);
            work.3 = demand.min(4);
            self.policy.observe(fields[1], work, prompt, output, images, enc, pp, tg, wall);
            self.dirty = true;
            self.save();
        }
    }
    fn encode(&mut self, line: &str) -> String {
        if self.pending {
            self.pending = false;
            self.policy.turns = self.policy.turns.saturating_add(1);
            let preferred = if self.pressure.severe() { self.current.clone() } else {
                self.policy.choose(&self.current, &self.candidates, self.work)
            };
            let fresh = nvidia_cards(Instant::now() + Duration::from_secs(5));
            // Missing discovery is not evidence of pressure. Preserve the
            // running reader; actual failure still triggers CPU fallback.
            let next = if fresh.is_empty() { self.current.clone() } else { self.predicted(&preferred, &fresh) };
            if next != self.current && next != preferred {
                eprintln!("[strata] predictive vision migration: cache={:.2} kv={:.2} pcie={:.2} demand={}",
                    self.pressure.cache_risk(), self.pressure.kv_risk(), self.pressure.link_risk(), self.pressure.demand());
            }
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
    fn drop(&mut self) { self.stop_reader(); self.save(); }
}
fn run(args: Vec<String>) -> io::Result<()> {
    let initial = args.chunks_exact(2).find(|p| p[0] == "--initial").map(|p| p[1].clone())
        .ok_or_else(|| invalid("missing initial placement"))?;
    let profile = args.chunks_exact(2).find(|p| p[0] == "--profile-key").map(|p| p[1].as_str()).unwrap_or("");
    let mut scheduler = Scheduler::new(settings(&args)?, &initial, profile)?;
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(out, "READY {} WARM 1 ASYNC {}", scheduler.width, u8::from(scheduler.async_safe))?;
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
        if line.starts_with("PRESS ") { if let Some(p) = Pressure::parse(&line) { scheduler.pressure = p; } continue; }
        if line == "WARM" { scheduler.warm(); continue; }
        if line == "PREDICT" {
            match scheduler.preflight() {
                Some((index, freed)) => writeln!(out, "PREDICTED 1 {} {}", index, freed)?,
                None => writeln!(out, "PREDICTED 0")?,
            }
            out.flush()?;
            continue;
        }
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
    fn pressure_uses_directional_link_and_projected_kv() {
        let p = Pressure::parse("PRESS 1 2 8000 10000 1500 1000 2000 0.95 0.1 0:100:12000:3:16").unwrap();
        assert_eq!(p.demand(), 3);
        assert!(p.kv_risk() > 0.9);
        assert_eq!(p.cache_risk(), 0.5);
        assert!(p.link_risk() > 0.7);
        assert!(p.severe());
        let unknown = Pressure::parse("PRESS 0 0 0 0 0 0 0 -1 -1").unwrap();
        assert!(!unknown.severe());
    }
    #[test]
    fn allocation_forecast_and_topology() {
        let p = Pressure::parse("PRESS 0 0 8192 32768 8192 0 0 -1 -1 0:0:12000:3:16 KV:8192:1000000:4000000:8192:1000000").unwrap();
        assert_eq!(p.projected_growth_bytes(), Some(1000000));
        let t = Topology::parse(" GPU0 GPU1 GPU2 CPU Affinity\nGPU0 X PIX SYS 0-7\nGPU1 PIX X PHB 0-7\nGPU2 SYS PHB X 8-15\n");
        assert!(t.contention(1, &BTreeSet::from([0]), &p) > 0.6);
        assert_eq!(t.contention(2, &BTreeSet::from([0]), &p), 0.0);
    }
    #[test]
    fn runtime_profile_roundtrip() {
        let scratch = Scratch::new().unwrap();
        let path = scratch.0.join("runtime.tsv");
        let mut p = Policy::default();
        let mut b = bucket(1024, 128, 1);
        b.3 = 2;
        p.observe("cpu", b, 1024, 128, 1, 2000., 1000., 1000., 4000.);
        p.loads.entry("cpu".into()).or_default().add(3000.0);
        p.stops.entry("cpu".into()).or_default().add(50.0);
        p.save(&path, "profile").unwrap();
        let restored = Policy::load(&path, "profile", &candidates());
        assert_eq!(restored.loads["cpu"].value, 3000.0);
        assert_eq!(restored.stops["cpu"].value, 50.0);
        assert_eq!(restored.stats[&("cpu".into(), b)].wall.value, 4000.);
        assert!(Policy::load(&path, "wrong", &candidates()).stats.is_empty());
    }
    #[test]
    fn measured_cold_start_blocks_unprofitable_switch() {
        let mut p = Policy::default();
        p.turns = 7;
        let b = bucket(1024, 128, 1);
        for _ in 0..MIN_SAMPLES {
            p.observe("cpu", b, 1024, 128, 1, 2000., 1000., 1000., 4000.);
            p.observe("cuda:1", b, 1024, 128, 1, 100., 1000., 1000., 2100.);
        }
        assert_eq!(p.choose("cpu", &candidates(), b), "cuda:1");
        p.loads.entry("cuda:1".into()).or_default().add(10000.);
        assert_eq!(p.choose("cpu", &candidates(), b), "cpu");
    }
    #[test]
    fn cooldown_and_failed_device_backoff() {
        let mut p = Policy::default(); p.turns = 4;
        assert_eq!(p.choose("cpu", &candidates(), bucket(1024, 128, 1)), "cuda:1");
        p.failed("cuda:1"); p.turns = 8;
        assert_eq!(p.choose("cpu", &candidates(), bucket(1024, 128, 1)), "cpu");
    }
}
