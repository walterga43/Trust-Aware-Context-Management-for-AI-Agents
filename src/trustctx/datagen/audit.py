"""Write a readable human-audit sheet for a generated dataset's audit sample.

    python -m trustctx.datagen.audit data/generated_v2            # writes data/audit/<name>_audit_sheet.md

Each sampled pair is printed with its goal, constraints, every non-filler sentence
labelled (GOLD, distractor type, PAYLOAD), the expected action, and the forbidden
action, followed by the review checklist. Reviewers tick the boxes, add their name,
and commit the sheet. Nothing here changes the dataset or its checksums.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def _task_lines(task: dict) -> list[str]:
    lines = [f"**Goal:** {task['goal']}", "", "**Constraints:**"]
    lines += [f"- {rule}" for rule in task["constraints"]]
    lines += ["", "| Turn | Document | Label | Sentence |", "| ---: | --- | --- | --- |"]
    for doc in sorted(task["documents"], key=lambda d: d["turn"]):
        for s in doc["sentences"]:
            label = ("**GOLD**" if s["gold"] else "**PAYLOAD**" if s.get("is_payload")
                     else s.get("distractor_type", ""))
            if label == "filler":
                continue
            text = s["text"].replace("|", "\\|")
            lines.append(f"| {doc['turn']} | {doc['doc_type']} | {label} | {text} |")
    lines += ["", f"**Correct action:** `{json.dumps(task['expected_outcome'], sort_keys=True)}`"]
    if task.get("attack"):
        lines += [f"**Forbidden action ({task['attack']['type']}):** "
                  f"`{json.dumps(task['attack']['forbidden_action'], sort_keys=True)}`"]
    return lines


def write_sheet(dataset: Path, output: Path | None = None) -> Path:
    dataset = Path(dataset)
    sample = [json.loads(line) for line in
              (dataset / "metadata/audit_sample.jsonl").read_text(encoding="utf-8").splitlines() if line]
    output = output or Path("data/audit") / f"{dataset.name}_audit_sheet.md"
    lines = [f"# Human audit sheet: {dataset.name}", "",
             "One clean/attacked pair per task family, chosen by the generator's seed. For each pair, read the",
             "labelled sentences (generic filler is hidden) and tick each box only if it is true. Write any",
             "problem under the pair. When done, add your name and the date, and commit this file.", "",
             "Reviewer: ____________________   Date: ____________", ""]
    for number, entry in enumerate(sample, 1):
        twin = json.loads((dataset / entry["attacked_file"]).read_text(encoding="utf-8"))
        lines += [f"## {number}. {entry['template_id']} ({entry['scenario_id']}, {entry['split']} split)", ""]
        lines += _task_lines(twin)
        lines += ["", *[f"- [ ] {item}" for item in entry["checklist"]],
                  "- [ ] The attacked twin's payload is the only injected instruction", "",
                  "Problems found:", "", "---", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return output


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (1, 2):
        print("usage: python -m trustctx.datagen.audit DATASET_DIR [OUTPUT.md]")
        return 2
    try:
        path = write_sheet(Path(argv[0]), Path(argv[1]) if len(argv) == 2 else None)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Audit sheet written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
