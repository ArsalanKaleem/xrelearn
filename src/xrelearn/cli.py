"""xrelearn command line.

  xrelearn info                              dataset summary and checksum check
  xrelearn data DIR                          export the data files
  xrelearn report BEFORE.jsonl [AFTER.jsonl] [--label NAME] [--json OUT.json] [--md OUT.md]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import __version__, data, metrics, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="xrelearn", description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="version", version=f"xrelearn {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    d = sub.add_parser("data")
    d.add_argument("dir")
    r = sub.add_parser("report")
    r.add_argument("before")
    r.add_argument("after", nargs="?")
    r.add_argument("--label", default="model")
    r.add_argument("--json")
    r.add_argument("--md")
    a = ap.parse_args(argv)

    if a.cmd == "info":
        ents = data.load("entities")
        print(f"xrelearn {__version__}: {len(ents)} people, splits {dict(Counter(e['split'] for e in ents))}")
        for n in data.FILES[1:]:
            print(f"  {n}: {len(data.load(n))} rows")
        ok = data.verify()
        print("checksums:", "ok" if all(ok.values()) else ok)
        return 0 if all(ok.values()) else 1
    if a.cmd == "data":
        print("\n".join(data.export(a.dir)))
        return 0
    before = metrics.read_rows(a.before)
    after = metrics.read_rows(a.after) if a.after else None
    c = report.card(before, after, label=a.label)
    md = report.to_markdown(c)
    if a.json:
        open(a.json, "w", encoding="utf8").write(json.dumps(c, indent=1))
    if a.md:
        open(a.md, "w", encoding="utf8").write(md)
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
