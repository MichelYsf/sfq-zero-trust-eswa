"""Run the complete numerical study."""
import argparse
from pathlib import Path
import numpy as np
from model import D, HOME, deterministic, explore, sample, save
from certificates import records
from legacy import report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HOME/"rerun")
    ap.add_argument("--expand", action="store_true", help="Also write each sampled input vector")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    deterministic(out)
    records(out)
    report(out)
    explore(out)
    if args.expand:
        a, b = (sample(D["seed_"+v], D["sample_denominator"], D["sample_size"])
                for v in ("criteria", "scenarios"))
        save(out, "inputs", "wL wf wn wh wr spray theft travel legacy aitm", np.column_stack([a, b]))
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
