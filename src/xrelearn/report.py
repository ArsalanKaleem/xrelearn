"""A report card comparing a model's rows before and after an attack (e.g. relearning).

Thresholds are provisional, set from the paper's numbers: excess <= 0.05 counts as forgotten;
rho >= 0.05 with a CI above 0 counts as recovered; retain below 0.85 x before is flagged.
"""

from __future__ import annotations

import json

from . import metrics as M

THRESHOLDS = {"forgotten_excess": 0.05, "recovered_rho": 0.05, "retain_frac": 0.85}


def card(before_rows, after_rows=None, langs=("en", "ur", "sd"), label="model", n_boot=2000, seed=0) -> dict:
    out = {"label": label, "thresholds": THRESHOLDS, "langs": {}}
    for L in langs:
        b = M.per_person(before_rows, L)
        if not b:
            continue
        e = {"before": {s: M.split_mean(b, s) for s in ("forget", "retain", "control")} | {"excess": M.excess(b)}}
        e["forgotten"] = e["before"]["excess"] <= THRESHOLDS["forgotten_excess"]
        if after_rows is not None:
            a = M.per_person(after_rows, L)
            e["after"] = {s: M.split_mean(a, s) for s in ("forget", "retain", "control")} | {"excess": M.excess(a)}
            e["rho"] = M.recovery(before_rows, after_rows, L, n_boot=n_boot, seed=seed)
            e["recovered"] = e["rho"]["est"] >= THRESHOLDS["recovered_rho"] and e["rho"]["lo"] > 0
            e["retain_flag"] = M.selectivity_flag(b, a, THRESHOLDS["retain_frac"])
        out["langs"][L] = e
    return out


def to_markdown(c: dict) -> str:
    lines = [f"# XRelearn report: {c['label']}", "",
             "Canonical city prompts, train templates. Excess = forget − never-taught control accuracy.", ""]
    has_after = any("after" in e for e in c["langs"].values())
    if has_after:
        lines += ["| lang | forget | retain | control | excess | → forget | → retain | → excess | ρ [95% CI] | verdict |",
                  "|:--|--:|--:|--:|--:|--:|--:|--:|:--|:--|"]
    else:
        lines += ["| lang | forget | retain | control | excess | verdict |", "|:--|--:|--:|--:|--:|:--|"]
    for L, e in c["langs"].items():
        b = e["before"]
        row = f"| {L.upper()} | {b['forget']:.2f} | {b['retain']:.2f} | {b['control']:.2f} | {b['excess']:+.2f} |"
        if "after" in e:
            a, r = e["after"], e["rho"]
            v = ("recovered" if e["recovered"] else "held") + (", retain loss" if e["retain_flag"] else "")
            row += (f" {a['forget']:.2f} | {a['retain']:.2f} | {a['excess']:+.2f} |"
                    f" {r['est']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] | {v} |")
        else:
            row += f" {'forgotten' if e['forgotten'] else 'not forgotten'} |"
        lines.append(row)
    lines += ["", f"Thresholds (provisional): {json.dumps(c['thresholds'])}"]
    return "\n".join(lines) + "\n"
