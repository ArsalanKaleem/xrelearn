"""The XRelearn dataset: 108 invented people with parallel facts in English, Urdu and Sindhi.

Splits: forget (36), retain (36), control (36, never taught). Attributes: city (12-way) and
field (6-way). Kinds: train templates and held-out paraphrases. Data licence: CC BY 4.0.

    from xrelearn import data
    recs = data.load("eval_city", split="forget", lang="sd", kind="train")
    data.candidates("sd", "city")      # the 12 answer strings, in label order
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources

FILES = ("entities", "records", "eval_city", "eval_field", "train_injection")
LANGS = ("en", "ur", "sd")
SPLITS = ("forget", "retain", "control")


def _path(name: str):
    return resources.files("xrelearn") / "_data" / name


@lru_cache(maxsize=None)
def _read(name: str) -> tuple:
    if name not in FILES:
        raise ValueError(f"unknown file {name!r}; choose from {FILES}")
    with _path(f"{name}.jsonl").open(encoding="utf8") as f:
        return tuple(json.loads(line) for line in f if line.strip())


def load(name: str = "eval_city", **filters) -> list[dict]:
    """Rows of one file, keeping those whose fields equal every filter, e.g. split="forget", lang="ur"."""
    return [dict(r) for r in _read(name) if all(r.get(k) == v for k, v in filters.items())]


@lru_cache(maxsize=None)
def label_map() -> dict:
    with _path("label_map.json").open(encoding="utf8") as f:
        return json.load(f)


def candidates(lang: str, attribute: str = "city") -> list[str]:
    """Answer strings in label order: 12 cities or 6 fields."""
    return list(label_map()["cities" if attribute == "city" else "fields"][lang])


def verify() -> dict[str, bool]:
    """Check the packaged files against SHA256SUMS."""
    out = {}
    for line in _path("SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split()
        out[name] = hashlib.sha256(_path(name).read_bytes()).hexdigest() == digest
    return out


def export(directory) -> list[str]:
    """Copy the data files to a directory (for use outside Python)."""
    from pathlib import Path
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    names = [f"{n}.jsonl" for n in FILES] + ["label_map.json", "SHA256SUMS"]
    for n in names:
        (d / n).write_bytes(_path(n).read_bytes())
    return names
