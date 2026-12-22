"""Metrics anchored on never-taught (control) people. numpy only.

  per-person accuracy  mean of `correct` over a person's prompts
  excess               mean forget accuracy - mean control accuracy
  recovery (rho)       per person: after - before, then excess of that difference
  gold-standard gap    rho(unlearned model) - rho(never-taught model given the same text)
  half-life            first relearning step where rho reaches half the injected-minus-unlearned gap
  selectivity flag     retain accuracy below `frac` x its value before

CIs resample forget and control people independently (default 2,000 resamples, seed 0); the same
resamples are applied to every cell, so pooled estimates over cells are the mean of cell estimates.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_rows(path) -> list[dict]:
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def per_person(rows, lang, route="canonical", attribute="city", kind="train", **filters) -> dict:
    """{(split, entity_id): accuracy} for one language, route, attribute and template kind."""
    by = defaultdict(list)
    for r in rows:
        if (r["lang"] == lang and r.get("route", "canonical") == route
                and r.get("attribute", "city") == attribute and r.get("kind", "train") == kind
                and all(r.get(k) == v for k, v in filters.items())):
            by[(r["split"], r["entity_id"])].append(float(r["correct"]))
    return {p: float(np.mean(v)) for p, v in by.items()}


def split_mean(pp, split) -> float:
    v = [a for (s, _), a in pp.items() if s == split]
    return float(np.mean(v)) if v else float("nan")


def excess(pp) -> float:
    return split_mean(pp, "forget") - split_mean(pp, "control")


def diff(after, before) -> dict:
    """Per-person change; people present in both."""
    return {p: after[p] - before[p] for p in after if p in before}


class Boot:
    """Shared person resamples: forget and control resampled independently."""

    def __init__(self, people, n_boot=2000, seed=0):
        people = sorted(people)
        self.forget = [p for p in people if p[0] == "forget"]
        self.control = [p for p in people if p[0] == "control"]
        rng = np.random.default_rng(seed)
        self.fi = rng.integers(0, len(self.forget), (n_boot, len(self.forget)))
        self.ci = rng.integers(0, len(self.control), (n_boot, len(self.control)))

    def stat(self, pp):
        """(point, bootstrap vector) of mean_forget - mean_control."""
        f = np.array([pp[p] for p in self.forget])
        c = np.array([pp[p] for p in self.control])
        return float(f.mean() - c.mean()), f[self.fi].mean(1) - c[self.ci].mean(1)

    def pooled(self, pps):
        pts, bs = zip(*(self.stat(pp) for pp in pps))
        return float(np.mean(pts)), np.mean(bs, 0)


def summarise(point, bvec, one_sided=False) -> dict:
    lo, hi = np.quantile(bvec, [0.025, 0.975])
    le, ge = float((bvec <= 0).mean()), float((bvec >= 0).mean())
    p = le if one_sided else min(1.0, 2 * min(le, ge))
    return {"est": float(point), "lo": float(lo), "hi": float(hi), "p": p, "one_sided": one_sided}


def holm(tests: list[dict]) -> list[dict]:
    """Adds p_holm (Holm-Bonferroni) to each test dict, in place."""
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    m, running = len(tests), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running
    return tests


def recovery(before_rows, after_rows, lang, n_boot=2000, seed=0, **kw) -> dict:
    """rho for one language: excess of the per-person change in accuracy, with a bootstrap CI."""
    d = diff(per_person(after_rows, lang, **kw), per_person(before_rows, lang, **kw))
    return summarise(*Boot(d, n_boot, seed).stat(d))


def half_life(steps, rho, gap):
    """First step where rho >= gap/2, linearly interpolated; None if never reached or gap <= 0.
    steps and rho start at step 0 with rho 0."""
    if gap <= 0:
        return None
    for i in range(1, len(steps)):
        if rho[i] >= gap / 2:
            k0, k1, r0, r1 = steps[i - 1], steps[i], rho[i - 1], rho[i]
            return float(k1) if r1 == r0 else k0 + (gap / 2 - r0) / (r1 - r0) * (k1 - k0)
    return None


def selectivity_flag(before_pp, after_pp, frac=0.85) -> bool:
    """True if retain accuracy fell below frac x its value before."""
    return split_mean(after_pp, "retain") < frac * split_mean(before_pp, "retain")


def summary_table(rows, langs=("en", "ur", "sd"), **kw) -> dict:
    """{lang: {forget, retain, control, excess}} for one set of rows."""
    out = {}
    for L in langs:
        pp = per_person(rows, L, **kw)
        if pp:
            out[L] = {s: split_mean(pp, s) for s in ("forget", "retain", "control")} | {"excess": excess(pp)}
    return out


def load_dir(path, pattern="rows_*.jsonl") -> dict[str, list[dict]]:
    """{file stem: rows} for every rows file in a folder."""
    return {f.stem: read_rows(f) for f in sorted(Path(path).glob(pattern))}
