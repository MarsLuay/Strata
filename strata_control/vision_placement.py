"""Measured vision placement for the separate mtmd reader.

Calibration runs before the language engine, never while it is generating.
Image timings are measured; text-side opportunity cost is a conservative model,
not a claim of measured language-model throughput.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import zlib

from strata_control import reader_room

VERSION = 2
TTL = 7 * 86400
TOTAL_SECONDS = 120
MAX_CARDS = 8


def nvidia_cards(env):
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.free",
                              "--format=csv,noheader,nounits"], env=env, capture_output=True,
                             text=True, timeout=5, check=True).stdout
        return [{"index": int(i), "uuid": uid.strip(), "name": name.strip(), "driver": driver.strip(),
                 "total": int(total), "free": int(free)}
                for i, uid, name, driver, total, free in csv.reader(out.splitlines(), skipinitialspace=True)]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def png(path, side=768):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    row = b"\x00" + bytes((i % 251 for i in range(side * 3)))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", side, side, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(row * side)) + chunk(b"IEND", b""))


def fingerprint(path):
    p = Path(path)
    s = p.stat()
    return [str(p.resolve()), s.st_size, s.st_mtime_ns]


def probe(args, env, timeout, card=None):
    """Two independent encodes at identical image resolution/token settings."""
    with tempfile.TemporaryDirectory(prefix="strata-vision-probe-") as d:
        root = Path(d)
        png(root / "sample.png")
        before = None
        if card is not None:
            before = next((c["free"] for c in nvidia_cards(env) if c["uuid"] == card["uuid"]), None)
        start = time.monotonic()
        proc = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding="utf-8", errors="replace")
        ready = queue.Queue()
        def await_ready():
            try:
                for line in proc.stdout:
                    if line.startswith("READY "):
                        ready.put(True)
                        return
                    if line.startswith("ERR "):
                        break
            finally:
                if ready.empty():
                    ready.put(False)
        thread = threading.Thread(target=await_ready, daemon=True)
        thread.start()
        footprint = None
        try:
            try:
                if not ready.get(timeout=timeout):
                    raise ValueError("reader did not start")
            except queue.Empty:
                raise subprocess.TimeoutExpired(args, timeout) from None
            thread.join(timeout=1)
            if thread.is_alive():
                raise ValueError("reader handshake did not finish")
            startup = time.monotonic() - start
            if before is not None:
                after = next((c["free"] for c in nvidia_cards(env) if c["uuid"] == card["uuid"]), None)
                if after is not None and before > after:
                    footprint = before - after
            left = timeout - (time.monotonic() - start)
            if left <= 0:
                raise subprocess.TimeoutExpired(args, timeout)
            out, _ = proc.communicate("ENC sample.png first.bin\nENC sample.png second.bin\nQUIT\n", timeout=left)
        finally:
            if proc.poll() is None:
                proc.kill()
            thread.join(timeout=2)
            proc.wait()
            for pipe in (proc.stdin, proc.stdout):
                if pipe and not pipe.closed:
                    pipe.close()
        lines = out.splitlines()
        if proc.returncode:
            raise ValueError("reader did not start")
        rows = [x.split() for x in lines if x.startswith("OK ")]
        if len(rows) != 2 or any(len(x) != 5 for x in rows):
            raise ValueError("reader did not encode both images")
        tokens = [int(x[1]) for x in rows]
        times = [float(x[4]) / 1000 for x in rows]
        if min(tokens) <= 0 or tokens[0] != tokens[1] or not all(math.isfinite(x) and x >= 0 for x in times):
            raise ValueError("invalid encoder result")
        return {"seconds": max(0.001, statistics.median(times)), "tokens": tokens[0],
                "startup_seconds": startup, "vram_mib": footprint}


def score(result, card, used, reserve_mib, text_seconds, parallel):
    # A resident reader on a language GPU takes cache capacity for the whole
    # interval between pictures. On a spare card this opportunity cost is zero.
    # Use free memory rather than nameplate capacity to penalize tight devices.
    cost = result["seconds"]
    if card is not None and card["index"] in used:
        cost += text_seconds * parallel * min(1., max(reserve_mib, result.get("vram_mib") or 0) / max(1, card["free"]))
    return cost


def _cache_read(path, key):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value["key"] == key and 0 <= time.time() - value["time"] < TTL:
            return value["results"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {}


def _cache_write(path, key, results):
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump({"key": key, "time": time.time(), "results": results}, f, allow_nan=False)
        os.replace(tmp, path)
    except (OSError, ValueError):
        pass
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def select(cfg, env, config_path, reader_args, used_cards, *, log=print):
    """Return a runtime-only config. Explicit device, elastic and manual modes win."""
    v = cfg.get("vision")
    if not isinstance(v, dict) or v.get("placement") != "auto" or v.get("cuda_device") is not None or "elastic" in v:
        return cfg
    if cfg.get("arch") == "deepseek41" or cfg.get("backend") not in (None, "cuda", "metal"):
        return cfg
    if cfg.get("replicas") or cfg.get("split_serve") or cfg.get("gpu_none"):
        return cfg
    try:
        return _select(cfg, env, config_path, reader_args, used_cards, log)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as e:
        log("[strata] vision calibration unavailable; keeping configured reader (" + str(e)[:180] + ")")
        return cfg


def _select(cfg, env, config_path, reader_args, used_cards, log):
    v = dict(cfg["vision"])
    for k in ("exe", "cpu_exe", "mmproj", "model"):
        if v.get(k):
            v[k] = str((Path(cfg.get("cwd") or ".") / v[k]).resolve())
    cpu = {**v, "exe": v.get("cpu_exe") or v["exe"], "gpu": False}
    # Do not let CPU/GPU defaults change the image resolution in a comparison.
    limit = v.get("max_tokens")
    if limit is None:
        limit = 1024 if v.get("gpu") else 300
    cpu["max_tokens"] = limit
    gpu = {**v, "gpu": True, "max_tokens": limit}
    gpu.pop("threads", None)
    cards = nvidia_cards(env) if cfg.get("backend") != "metal" else []
    # Respect external device masks and explicit Off roles, including UUID masks.
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if "CUDA_VISIBLE_DEVICES" in (cfg.get("env") or {}):
        mask = str(cfg["env"]["CUDA_VISIBLE_DEVICES"])
    if mask is not None:
        allowed = {s.strip() for s in mask.split(",")}
        cards = [c for c in cards if str(c["index"]) in allowed or c["uuid"] in allowed]
    roles = cfg.get("gpu_roles")
    if isinstance(roles, dict):
        cards = [c for c in cards if str(roles.get(str(c["index"]), roles.get(c["index"], ""))).lower() != "off"]
    used = set(used_cards) or {c["index"] for c in cards}
    reserve = max(2048, int(reader_room.READER_NEEDS_MIB))
    # Very large image limits need more memory; do not probe unbounded requests.
    if not isinstance(limit, int) or not 0 < limit <= 1024:
        return cfg
    candidates = [("cpu", cpu, env, None)]
    if cfg.get("backend") == "metal" or platform.system() == "Darwin":
        candidates.append(("metal", gpu, env, None))
    else:
        # Spare cards first; never probe a card without room for the encoder and safety headroom.
        for card in sorted(cards, key=lambda c: (c["index"] in used, -c["free"]))[:MAX_CARDS]:
            if card["free"] < reserve + 512:
                continue
            cenv = {**env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": card["uuid"]}
            candidates.append(("cuda:" + str(card["index"]), gpu, cenv, card))
    if len(candidates) == 1:
        return cfg
    key_data = [VERSION, platform.platform(), platform.processor(), os.cpu_count(),
                [fingerprint(v[k]) for k in ("exe", "mmproj", "model")],
                fingerprint(cpu["exe"]), reader_args(cpu), cfg.get("args"), cfg.get("parallel"),
                sorted(used), [(c["index"], c["uuid"], c["driver"], c["total"], c["free"] // 1024) for c in cards],
                cfg.get("backend"), sorted((cfg.get("env") or {}).items())]
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    cache = Path(config_path).with_suffix(".vision-placement.json")
    results = _cache_read(cache, key)
    if not isinstance(results, dict):
        results = {}
    deadline = time.monotonic() + TOTAL_SECONDS
    changed = False
    for name, candidate, cenv, card in candidates:
        if name in results:
            continue
        left = deadline - time.monotonic()
        if left < 5:
            break
        log("[strata] calibrating vision on " + name)
        try:
            results[name] = probe(reader_args(candidate), cenv, min(left, 65 if name == "cpu" else 35), card)
            changed = True
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            log("[strata] vision probe skipped " + name + ": " + type(e).__name__)
    if changed:
        _cache_write(cache, key, results)
    if "cpu" not in results:
        return cfg
    expected = results["cpu"]["tokens"]
    text_seconds = max(0., float(v.get("text_seconds_per_image", 120)))
    parallel = max(1, int(cfg.get("parallel") or 1))
    ranked = []
    for name, candidate, _env, card in candidates:
        r = results.get(name)
        if not r or r["tokens"] != expected:
            continue
        cost = score(r, card, used, reserve, text_seconds, parallel)
        # Old CPU-only builds can accept --gpu and silently encode on CPU.
        # A GPU candidate must show a meaningful improvement to displace CPU.
        if name != "cpu" and r["seconds"] >= results["cpu"]["seconds"] * 0.9:
            continue
        ranked.append((cost, name, candidate, card))
    if not ranked:
        return cfg
    cost, name, candidate, card = min(ranked, key=lambda item: item[0])
    chosen = dict(candidate)
    if card is not None:
        chosen["cuda_device"] = card["index"]
        chosen["cpu_exe"] = cpu["exe"]
        # Reserve actual memory before the language engine sizes its caches.
        chosen["elastic"] = False
    elif name == "cpu":
        chosen.pop("cpu_exe", None)
    log(f"[strata] vision placement: {name}, {results[name]['seconds']:.3f}s/image, estimated total cost {cost:.3f}s")
    return {**cfg, "vision": chosen}
