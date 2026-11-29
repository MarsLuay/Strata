"""Compatibility adapter for the native Rust vision calibration command.

The reader executable owns discovery, probing, cost ranking and cache storage.
Python only translates the server's existing run configuration and applies
the returned placement. Old reader binaries retain their configured mode.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess


def select(cfg, env, config_path, reader_args, used_cards, *, log=print):
    v = cfg.get("vision")
    if not isinstance(v, dict) or v.get("placement") != "auto" or v.get("cuda_device") is not None or "elastic" in v:
        return cfg
    if cfg.get("arch") == "deepseek41" or cfg.get("backend") not in (None, "cuda", "metal"):
        return cfg
    if cfg.get("replicas") or cfg.get("split_serve") or cfg.get("gpu_none"):
        return cfg
    try:
        return _native(cfg, env, config_path, used_cards, log)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as e:
        log("[strata] native vision calibration unavailable; keeping configured reader (" + str(e)[:180] + ")")
        return cfg


def _native(cfg, env, config_path, used_cards, log):
    v = dict(cfg["vision"])
    for k in ("exe", "cpu_exe", "mmproj", "model"):
        if v.get(k):
            v[k] = str((Path(cfg.get("cwd") or ".") / v[k]).resolve())
    cpu = {**v, "exe": v.get("cpu_exe") or v["exe"], "gpu": False}
    limit = v.get("max_tokens")
    if limit is None:
        limit = 1024 if v.get("gpu") else 300
    if not isinstance(limit, int) or not 0 < limit <= 1024:
        return cfg
    cpu["max_tokens"] = limit
    gpu = {**v, "gpu": True, "max_tokens": limit}
    gpu.pop("threads", None)
    roles = cfg.get("gpu_roles")
    off = sorted(int(i) for i, role in roles.items() if str(role).lower() == "off") if isinstance(roles, dict) else []
    used = sorted(set(int(i) for i in used_cards))
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if "CUDA_VISIBLE_DEVICES" in (cfg.get("env") or {}):
        mask = str(cfg["env"]["CUDA_VISIBLE_DEVICES"])
    args = [v["exe"], "--calibrate-placement", "--cpu-exe", cpu["exe"], "--gpu-exe", gpu["exe"],
            "--mmproj", v["mmproj"], "--model", v["model"], "--cache",
            str(Path(config_path).resolve().with_suffix(".vision-placement.v3.tsv")),
            "--backend", "metal" if cfg.get("backend") == "metal" else "cuda",
            "--max-tokens", str(limit), "--min-tokens", str(v.get("min_tokens") or 0),
            "--threads", str(v.get("threads") or 0), "--used", ",".join(map(str, used)),
            "--off", ",".join(map(str, off)), "--parallel", str(max(1, int(cfg.get("parallel") or 1))),
            "--text-seconds", str(max(0., float(v.get("text_seconds_per_image", 120))))]
    if mask is not None:
        args.extend(["--mask", mask])
    profile = json.dumps({"args": cfg.get("args"), "env": cfg.get("env"), "parallel": cfg.get("parallel"),
                          "roles": roles}, sort_keys=True)
    # The native command enforces a 180-second total budget and reaps probes.
    # Extra margin is only for discovery, filesystem and OS scheduling overhead.
    result = subprocess.run(args, env=env, input=profile, text=True, encoding="utf-8", errors="replace",
                            stdout=subprocess.PIPE, timeout=210, check=False)
    if result.returncode != 0:
        log("[strata] native vision calibration unavailable; keeping configured reader (rebuild with Rust to enable)")
        return cfg
    choices = [line.split(" ", 1)[1] for line in result.stdout.splitlines() if line.startswith("PLACEMENT ")]
    if len(choices) != 1 or choices[0] == "unchanged":
        return cfg
    name = choices[0]
    if name == "cpu":
        chosen = cpu
        chosen.pop("cpu_exe", None)
    elif name == "metal" and cfg.get("backend") == "metal":
        chosen = gpu
    elif name.startswith("cuda:") and cfg.get("backend") in (None, "cuda"):
        device = int(name.split(":", 1)[1])
        if device < 0 or device in off:
            return cfg
        chosen = {**gpu, "cuda_device": device, "cpu_exe": cpu["exe"], "elastic": False}
    else:
        return cfg
    return {**cfg, "vision": chosen}
