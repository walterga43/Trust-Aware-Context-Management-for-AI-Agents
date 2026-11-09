"""Generate and validate synthetic clean/attacked task pairs."""

import argparse
from pathlib import Path
import sys

from .dataset import validate_saved_dataset, write_dataset
from .generator import DEFAULT_SEED, build_pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=int, default=100,
                        help="clean scenarios, each with an attacked twin (default: 100)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing generator-owned dataset")
    parser.add_argument("--validate-only", action="store_true",
                        help="check saved tasks, pair isolation, and artifact hashes without writing")
    args = parser.parse_args(argv)
    try:
        if args.validate_only:
            result = validate_saved_dataset(args.output)
            if result.get("errors"):
                raise ValueError("; ".join(result["errors"]))
            print(f"Saved dataset validated: {args.output}")
        else:
            pairs = build_pairs(args.scenarios, args.seed)
            write_dataset(pairs, args.output, args.seed, overwrite=args.overwrite)
            print(f"Generated {len(pairs)} clean scenarios and {len(pairs)} attacked twins in {args.output}")
            for split in ("train", "validation", "test"):
                count = len(list((args.output / split).glob("*.json")))
                print(f"  {split}: {count // 2} scenario pairs, {count} task files")
            print("Task/pair validation, scoring checks, and split isolation passed.")
            print("Manifest, validation report, sentence labels, and audit samples are in metadata/.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
