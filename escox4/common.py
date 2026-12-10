"""Shared helpers: configuration, logging, text normalisation."""
import hashlib
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def log(msg=""):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    base = path.resolve().parent
    for k, v in cfg["paths"].items():
        p = Path(v)
        cfg["paths"][k] = str(p if p.is_absolute() else base / p)
    Path(cfg["paths"]["work"]).mkdir(parents=True, exist_ok=True)
    return cfg


def work(cfg, name):
    return Path(cfg["paths"]["work"]) / name


def need(path, step):
    if not Path(path).exists():
        sys.exit(f"Missing {path}. Run step '{step}' first.")
    return path


_ws = re.compile(r"\s+")
_nonword = re.compile(r"[^a-z0-9+#]+")
_paren = re.compile(r"\s*\([^)]*\)")


def squash(s):
    return _ws.sub(" ", str(s or "")).strip()


def norm(s):
    """'PyTorch (Machine Learning Library)' -> 'pytorch machine learning library'"""
    return _nonword.sub(" ", str(s or "").lower()).strip()


def norm_base(s):
    """Same, but without bracketed qualifiers: 'PyTorch (Machine Learning Library)' -> 'pytorch'"""
    return norm(_paren.sub("", str(s or "")))


def stable_hash(s, mod=10**6):
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest(), 16) % mod


def progress(i, n, t0, every, what):
    if i % every == 0 or i == n:
        el = time.time() - t0
        eta = el / max(i, 1) * (n - i)
        log(f"   {what}: {i}/{n}  ({el / 60:.1f} min elapsed, about {eta / 60:.1f} min left)")
