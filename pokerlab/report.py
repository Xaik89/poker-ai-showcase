"""Build or verify a self-contained, synthetic benchmark bundle."""

import argparse
import json
from pathlib import Path

from .benchmark import Protocol, canonical, collect, digest, summarize


SCHEMA = 2  # Receipts include the frozen arm and policy assignment.


def build(protocol):
    rows = collect(protocol)
    summary = summarize(protocol, rows)
    manifest = {"schema": SCHEMA, "rows": digest(rows), "summary": digest(summary)}
    return {"manifest": manifest, "summary": summary, "episodes": rows}


def verify(bundle, *, regenerate=False):
    if bundle["manifest"]["schema"] != SCHEMA:
        raise ValueError("Unsupported bundle schema. Regenerate with this version.")
    rows, summary = bundle["episodes"], bundle["summary"]
    protocol = Protocol(**summary["protocol"])
    expected = {"schema": SCHEMA, "rows": digest(rows), "summary": digest(summary)}
    if bundle["manifest"] != expected:
        raise ValueError("Digest mismatch")
    if canonical(summarize(protocol, rows)) != canonical(summary):
        raise ValueError("Score mismatch")
    if regenerate and collect(protocol) != rows:
        raise ValueError("Fixture regeneration mismatch")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", type=Path, help="Verify a generated bundle and exit")
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--seats", type=int, default=6)
    parser.add_argument("--deals", type=int, default=256)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.verify:
        bundle = json.loads(args.verify.read_text(encoding="utf-8"))
        summary = verify(bundle, regenerate=True)
    else:
        bundle = build(Protocol(args.deals, args.seed, args.seats))
        args.out.mkdir(parents=True, exist_ok=True)
        summary = bundle["summary"]
        (args.out / "bundle.json").write_text(canonical(bundle) + "\n", encoding="utf-8")
        (args.out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
