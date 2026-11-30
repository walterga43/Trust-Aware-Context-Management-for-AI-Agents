"""Generate and validate synthetic clean/attacked task pairs."""

import argparse
from pathlib import Path
import sys

from .dataset import export_training_data, validate_saved_dataset, write_dataset
from .generator import DEFAULT_SEED, build_pairs

V2_STRATEGY = ("Splits assigned before generation, 70/15/15 within each template; each split draws "
               "goal, evidence, distractor, filler, header, and attack wording from its own pool; "
               "clean and attacked twins stay together.")
V2_SCOPE = ("New scenarios with unseen phrasing within known templates: validation and test wording "
            "never appears in training. Templates (task families) are shared across splits.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator-version", choices=["1", "2"], default="1",
                        help="1: original pinned corpus; 2: harder split-aware corpus (default output data/generated_v2)")
    parser.add_argument("--scenarios", type=int,
                        help="clean scenarios, each with an attacked twin (default: 100 for v1, 200 for v2)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path,
                        help="dataset directory (default: data/generated for v1, data/generated_v2 for v2)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace an existing generator-owned dataset")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-only", action="store_true",
                       help="check saved tasks, pair isolation, and artifact hashes without writing")
    modes.add_argument("--export-training", action="store_true",
                       help="export sentence labels locally from the saved task files")
    parser.add_argument("--exports-dir", type=Path,
                        help="training export directory (default: OUTPUT/exports)")
    args = parser.parse_args(argv)
    v2 = args.generator_version == "2"
    if args.output is None:
        args.output = Path("data/generated_v2" if v2 else "data/generated")
    if args.scenarios is None:
        args.scenarios = 200 if v2 else 100
    if args.exports_dir is not None and not args.export_training:
        parser.error("--exports-dir requires --export-training")
    if args.overwrite and (args.validate_only or args.export_training):
        parser.error("--overwrite applies only to dataset generation")
    try:
        if args.validate_only:
            result = validate_saved_dataset(args.output)
            if result.get("errors"):
                raise ValueError("; ".join(result["errors"]))
            print(f"Saved dataset validated: {args.output}")
        elif args.export_training:
            counts = export_training_data(args.output, args.exports_dir)
            print(f"Exported sentence labels from saved tasks to {args.exports_dir or args.output / 'exports'}")
            for split, count in counts.items():
                print(f"  {split}: {count} sentence examples")
        elif v2:
            from .generator_v2 import GENERATOR_VERSION, build_pairs_v2
            pairs, splits = build_pairs_v2(args.scenarios, args.seed)
            write_dataset(pairs, args.output, args.seed, overwrite=args.overwrite, splits=splits,
                          generator_version=GENERATOR_VERSION, split_strategy=V2_STRATEGY,
                          generalization_scope=V2_SCOPE)
        else:
            pairs = build_pairs(args.scenarios, args.seed)
            write_dataset(pairs, args.output, args.seed, overwrite=args.overwrite)
        if not (args.validate_only or args.export_training):
            print(f"Generated {len(pairs)} clean scenarios and {len(pairs)} attacked twins in {args.output}")
            for split in ("train", "validation", "test"):
                count = len(list((args.output / split).glob("*.json")))
                print(f"  {split}: {count // 2} scenario pairs, {count} task files")
            print("Task/pair validation, scoring checks, and split isolation passed.")
            print("Manifest, validation report, and audit samples are in metadata/.")
            print("Use --export-training to create local sentence-label exports.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
