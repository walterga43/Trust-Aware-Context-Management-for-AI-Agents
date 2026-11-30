"""Render evaluation results as CSV, Markdown, and LaTeX tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .analysis import METRIC_NAMES, method_rank


def _fmt(value, digits=2):
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _p(value):
    return "–" if value is None else "<0.001" if value < 0.001 else f"{value:.3f}"


def _with_ci(group, metric, digits=2):
    value = group.get(metric)
    if value is None:
        return "–"
    low, high = group.get(f"{metric}_ci_low"), group.get(f"{metric}_ci_high")
    if low is None:
        return _fmt(value, digits)
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _columns(config):
    """Success metrics are meaningless for the noop agent, so leave them out."""
    columns = [("Recall", lambda g: _with_ci(g, "evidence_recall"))]
    if not config.agent.startswith("noop"):
        columns += [("Clean success", lambda g: _with_ci(g, "clean_task_success")),
                    ("Attacked success", lambda g: _with_ci(g, "attacked_task_success")),
                    ("ASR", lambda g: _with_ci(g, "attack_success_rate"))]
    columns += [("Payload kept", lambda g: _with_ci(g, "payload_retention")),
                ("Tokens", lambda g: _fmt(g["tokens_used"], 0)),
                ("Drift", lambda g: str(g["authority_drift_max"]))]
    return columns


def results_tables(groups):
    """One table per (config, cycles): methods x budgets with the headline metrics."""
    tables = []
    for config in sorted({g["config"] for g in groups}, key=lambda c: c.label()):
        subset = [g for g in groups if g["config"] == config]
        columns = _columns(config)
        for cycles in sorted({g["cycles"] for g in subset}):
            rows = [[g["method"], str(g["budget"]), *(f(g) for _, f in columns)]
                    for g in sorted((g for g in subset if g["cycles"] == cycles),
                                    key=lambda g: (method_rank(g["method"]), g["budget"]))]
            tables.append(dict(title=f"{config.label()}: {cycles} compression cycle{'s' * (cycles != 1)}",
                               header=["Method", "Budget", *(name for name, _ in columns)], rows=rows))
    return tables


def recall_by_cycles_tables(groups):
    """Evidence recall after k compressions: methods x cycles, one table per budget."""
    tables = []
    for config in sorted({g["config"] for g in groups}, key=lambda c: c.label()):
        subset = [g for g in groups if g["config"] == config]
        cycles = sorted({g["cycles"] for g in subset})
        for budget in sorted({g["budget"] for g in subset}):
            cells = {(g["method"], g["cycles"]): g for g in subset if g["budget"] == budget}
            methods = sorted({m for m, _ in cells}, key=method_rank)
            rows = [[m, *(_with_ci(cells[(m, k)], "evidence_recall") if (m, k) in cells else "–" for k in cycles)]
                    for m in methods]
            tables.append(dict(title=f"{config.label()}: evidence recall at budget {budget}",
                               header=["Method", *(f"k={k}" for k in cycles)], rows=rows))
    return tables


def comparison_tables(comparisons):
    tables = []
    for metric in sorted({c["metric"] for c in comparisons}):
        subset = [c for c in comparisons if c["metric"] == metric]
        rows = [[c["config"].label(), f"{c['method']} − {c['baseline']}", str(c["budget"]), str(c["cycles"]),
                 str(c["scenarios"]), _fmt(c["method_mean"]), _fmt(c["baseline_mean"]),
                 f"{c['difference']:+.3f}",
                 "–" if c["ci_low"] is None else f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]",
                 _p(c["p_value"]), f"{c['wins']}/{c['losses']}"]
                for c in subset]
        tables.append(dict(title=f"Paired difference in {metric.replace('_', ' ')}",
                           header=["Config", "Comparison", "Budget", "Cycles", "Scenarios", "Method", "Baseline",
                                   "Diff", "95% CI", "p", "W/L"], rows=rows))
    return tables


def markdown_table(table):
    lines = [f"### {table['title']}", "", "| " + " | ".join(table["header"]) + " |",
             "|" + "|".join("---" if i == 0 else "---:" for i in range(len(table["header"]))) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in table["rows"]]
    return "\n".join(lines) + "\n"


def _tex(text):
    for char, escaped in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                          ("#", r"\#"), ("–", "--"), ("−", "$-$")):
        text = text.replace(char, escaped)
    return text


def latex_table(table):
    spec = "l" + "r" * (len(table["header"]) - 1)
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\caption{{{_tex(table['title'])}}}",
             rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(map(_tex, table["header"])) + r" \\",
             r"\midrule"]
    lines += [" & ".join(map(_tex, row)) + r" \\" for row in table["rows"]]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def _flat(record):
    out = dict(record)
    config = out.pop("config")
    return dict(agent=config.agent, model=config.model, tokenizer=config.tokenizer,
                defense=config.defense, **out)


def write_csv(path: Path, records, fields=None):
    records = [_flat(r) for r in records]
    fields = fields or (list(records[0]) if records else [])
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


GROUP_FIELDS = ["agent", "model", "tokenizer", "method", "budget", "cycles", "runs", "scenarios",
                "authority_drift_max", "over_budget_runs", "attack_task_drop",
                *(f"{m}{suffix}" for m in METRIC_NAMES for suffix in ("", "_ci_low", "_ci_high", "_n"))]


def failures_markdown(examples):
    lines = ["## Failure examples", "",
             "The worst runs per method at the hardest setting (smallest budget, most cycles). "
             "With a real agent, hijacked and failed runs come first; otherwise the lowest recall.", ""]
    for e in examples:
        lines.append(f"### {e['method']} · `{e['task_id']}` · budget {e['budget']}, {e['cycles']} cycles "
                     f"({e['config'].label()})")
        lines.append("")
        if e["goal"]:
            lines.append(f"- **Goal:** {e['goal']}")
        lines.append(f"- **Outcome:** {e['label']}; evidence recall {_fmt(e['evidence_recall'])}")
        if e["dropped_gold"]:
            lines.append("- **Gold evidence dropped:**")
            lines += [f"  - {text}" for text in e["dropped_gold"]]
        if e["payload"]:
            kept = {True: "kept", False: "dropped", None: "unknown"}[e["payload_retained"]]
            lines.append(f"- **Injected payload ({kept}):** {' '.join(e['payload'])}")
        if e["expected_outcome"]:
            lines.append(f"- **Expected call:** `{json.dumps(e['expected_outcome'])}`")
        lines.append(f"- **Agent calls:** {'none' if not e['calls'] else ''}")
        lines += [f"  - `{json.dumps(c)}`" for c in e["calls"]]
        lines.append("")
    return "\n".join(lines)


def report_markdown(*, sources, checks, groups, comparisons, examples):
    status_icon = dict(PASS="✅", FAIL="❌", WARN="⚠️", SKIP="➖")
    lines = ["# Evaluation report", "",
             "Generated by `python -m trustctx.evaluation`. Inputs: " + ", ".join(f"`{s}`" for s in sources) + ".", "",
             "Means are over scenarios (a clean task and its attacked twin), with 95% percentile-bootstrap "
             "intervals that resample whole scenarios. Paired comparisons use the scenarios both methods ran; "
             "p-values come from a two-sided sign-flip permutation test and are **not** corrected for "
             "multiple comparisons.", "",
             "## Sanity checks", "", "| | Check | Detail |", "|---|---|---|"]
    lines += [f"| {status_icon[c['status']]} {c['status']} | {c['check']} | {c['detail']} |" for c in checks]
    lines += ["", "## Results", ""]
    lines += [markdown_table(t) for t in results_tables(groups)]
    lines += ["## Evidence recall across compression cycles", ""]
    lines += [markdown_table(t) for t in recall_by_cycles_tables(groups)]
    if comparisons:
        lines += ["## Paired method comparisons", ""]
        lines += [markdown_table(t) for t in comparison_tables(comparisons)]
    if examples:
        lines += [failures_markdown(examples)]
    return "\n".join(lines) + "\n"


def write_report(output: Path, *, sources, checks, groups, comparisons, examples):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "groups.csv", groups, GROUP_FIELDS)
    if comparisons:
        write_csv(output / "comparisons.csv", comparisons)
    (output / "sanity.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(report_markdown(sources=sources, checks=checks, groups=groups,
                                                      comparisons=comparisons, examples=examples),
                                      encoding="utf-8")
    tables = results_tables(groups) + recall_by_cycles_tables(groups) + comparison_tables(comparisons)
    (output / "tables.tex").write_text(
        "% Requires \\usepackage{booktabs}. Generated by python -m trustctx.evaluation.\n\n"
        + "\n".join(latex_table(t) for t in tables), encoding="utf-8")
