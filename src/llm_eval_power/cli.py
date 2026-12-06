"""Command-line interface.

Examples
--------
llm-eval-power design.json --test "channel[tool]" --sims 500
llm-eval-power design.json --test "channel[tool]" --curve n_replicates 1,2,3,5
"""

from __future__ import annotations

import argparse
import json
import sys

from .design import Design
from .power import power_analysis, power_curve


def _parse_values(text: str):
    out = []
    for v in text.split(","):
        v = v.strip()
        try:
            out.append(int(v))
        except ValueError:
            out.append(float(v))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="llm-eval-power", description="Simulation-based power analysis for LLM evaluations.")
    p.add_argument("design", help="Path to a JSON file with Design fields.")
    p.add_argument("--test", required=True, help="Term to test, e.g. 'channel[tool]:framing[authority]'.")
    p.add_argument("--sims", type=int, default=200, help="Number of simulations (default 200).")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--curve", nargs=2, metavar=("PARAM", "VALUES"), help="Power curve over a parameter, e.g. n_replicates 1,2,3,5")
    args = p.parse_args(argv)

    with open(args.design) as f:
        design = Design(**json.load(f))

    if args.curve:
        param, values = args.curve
        df = power_curve(design, args.test, param, _parse_values(values), n_sims=args.sims, alpha=args.alpha, seed=args.seed)
        print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        print(power_analysis(design, args.test, n_sims=args.sims, alpha=args.alpha, seed=args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
