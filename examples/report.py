"""Compare matched scores from CSV. Print JSON or an offline HTML report."""

import argparse
import csv
import json
from pathlib import Path

from paired import paired


def read_pairs(rows):
    baseline, candidate = {}, {}
    for row in csv.DictReader(rows):
        key = row["case_id"].strip()
        if not key or key in baseline:
            raise ValueError(f"empty or duplicate case_id: {key!r}")
        baseline[key] = float(row["baseline"])
        candidate[key] = float(row["candidate"])
    return baseline, candidate


def html(result):
    lo, hi = result["ci95"]
    delta, margin = result["delta"], result["margin"]
    scale = max(abs(lo), abs(hi), abs(delta), margin, 0.01) * 1.2

    def pos(x):
        return 50 + x * 50 / scale

    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Paired evaluation</title>
<style>
body {{font: 17px/1.5 system-ui; max-width: 42rem; margin: 9vh auto; padding: 1rem;
       color: #102c38; background:#fafaf7}}
header {{letter-spacing:.14em; color:#33665c; font-weight:600; font-size:14px}}
h1 {{font-size:clamp(24px,6vw,44px); line-height:1.1}}
figure {{margin:2em 0}} figcaption {{font-size:15px}} small {{color:#425766}}
</style>
<header>PAIRED EVALUATION · {result['n']} CASES</header>
<h1>{delta*100:+.2f} pp · {result['verdict']}</h1>
<p>Candidate minus baseline. The 95% bootstrap interval runs from
<strong>{lo*100:+.2f} to {hi*100:+.2f} pp</strong>.</p>
<figure>
<svg width="100%" height="84" aria-label="Effect and confidence interval">
<rect x="{pos(-margin)}%" width="{pos(margin)-pos(-margin)}%" height="84" fill="#dce7eb"/>
<path d="M0 42 H2000" stroke="#879da7"/>
<line x1="50%" x2="50%" y2="84" stroke="#395865"/>
<line x1="{pos(lo)}%" x2="{pos(hi)}%" y1="42" y2="42" stroke="#067566" stroke-width="6"/>
<circle cx="{pos(delta)}%" cy="42" r="9" fill="#102c38"/>
</svg>
<figcaption>Zero is centered. The shaded band marks ±{margin*100:.2f} pp.
The dot is the mean difference. The green line spans the interval.</figcaption>
</figure>
<small>Each row represents one independent pair. Small samples and constant
differences can produce misleadingly narrow intervals.</small></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--margin", required=True, type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--html", action="store_true")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as src:
        result = paired(*read_pairs(src), margin=args.margin, seed=args.seed)
    print(html(result) if args.html else json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
