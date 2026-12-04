"""Draw report figures only from complete held-out result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from .common import as_object, number, read_json, write_json

COLORS = {"B1": "#0072B2", "B2": "#E69F00", "B3": "#009E73"}


def _table(path: Path) -> list[dict[str, object]]:
    value = read_json(path)
    if not isinstance(value, list):
        raise TypeError("A figure input must be a list of result rows")
    return [as_object(row) for row in value]


def draw_figures(summary: Path) -> dict[str, object]:
    table = [row for row in _table(summary / "summary_by_split.json") if row["split"] == "holdout"]
    target = summary / "figures"
    target.mkdir(exist_ok=True)
    if len(table) != 3 or any(row["unexecuted_runs"] != 0 for row in table):
        result: dict[str, object] = {"status": "not_drawn", "reason": "heldout_runs_incomplete", "files": []}
        write_json(target / "figure_manifest.json", result)
        return result
    indexed = {str(row["configuration"]): row for row in table}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": False, "savefig.dpi": 300,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    produced: list[str] = []

    def save(figure: Figure, name: str) -> None:
        for suffix in ("pdf", "svg", "png"):
            file = target / f"{name}.{suffix}"
            figure.savefig(file, bbox_inches="tight", facecolor="white")
            produced.append(file.name)
        plt.close(figure)

    metrics = [
        ("candidate_decision_agreement", "Quyết định đề xuất"),
        ("accepted_decision_agreement", "Quyết định được chấp nhận"),
        ("synthetic_complete_agreement", "Đáp án mô phỏng tổng hợp"),
    ]
    if all(indexed[configuration].get(metric + "_complete_plan_mean") is not None
           for configuration in COLORS for metric, _ in metrics):
        figure, axis = plt.subplots(figsize=(8.1, 3.5))
        positions = np.arange(len(metrics))
        for index, (configuration, color) in enumerate(COLORS.items()):
            values = [100 * number(indexed[configuration][metric + "_complete_plan_mean"]) for metric, _ in metrics]
            axis.bar(positions + (index - 1) * 0.24, values, 0.23, color=color, label=configuration)
        axis.set_xticks(positions, [label for _, label in metrics])
        axis.set_ylabel("Tỷ lệ (%)")
        axis.set_ylim(0, 105)
        axis.grid(axis="y", alpha=0.3)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, ncol=3)
        figure.tight_layout()
        save(figure, "heldout_quality")

    metrics_cost = [
        ("duration_ms", "Thời gian mỗi lượt (s)", 0.001),
        ("llm_calls", "Số yêu cầu model mỗi lượt", 1.0),
        ("estimated_cost_usd", "Chi phí ước tính mỗi lượt (USD)", 1.0),
    ]
    if all(indexed[configuration].get(metric + "_mean_available") is not None
           and indexed[configuration].get(metric + "_available") == indexed[configuration]["planned_runs"]
           for configuration in COLORS for metric, _, _ in metrics_cost):
        figure, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))
        for axis, (metric, label, factor) in zip(axes, metrics_cost, strict=True):
            axis.bar(list(COLORS), [number(indexed[configuration][metric + "_mean_available"]) * factor
                                   for configuration in COLORS], color=list(COLORS.values()))
            axis.set_ylabel(label)
            axis.grid(axis="y", alpha=0.3)
            axis.set_axisbelow(True)
        figure.tight_layout()
        save(figure, "heldout_resources")

    paired = [row for row in _table(summary / "paired_differences.json")
              if row["split"] == "holdout" and row["metric"] == "synthetic_complete_agreement"]
    if len(paired) == 3 and all(row["interval_status"] == "available" for row in paired):
        figure, axis = plt.subplots(figsize=(6.5, 2.7))
        for index, row in enumerate(paired):
            estimate = 100 * number(row["estimate_right_minus_left"])
            low, high = 100 * number(row["ci95_low"]), 100 * number(row["ci95_high"])
            axis.plot([low, high], [index, index], color=COLORS[str(row["right"])], linewidth=2)
            axis.plot(estimate, index, "o", color=COLORS[str(row["right"])])
        axis.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
        axis.set_yticks(range(3), [f"{row['right']} − {row['left']}" for row in paired])
        axis.set_xlabel("Chênh lệch độ khớp đáp án mô phỏng (điểm phần trăm), CI 95%")
        axis.invert_yaxis()
        figure.tight_layout()
        save(figure, "heldout_paired_differences")
    result = {"status": "drawn" if produced else "not_drawn", "files": produced,
              "source_tables": ["summary_by_split.json", "paired_differences.json"],
              "split": "holdout", "score_scope": "agreement_with_unreviewed_synthetic_answers"}
    write_json(target / "figure_manifest.json", result)
    return result
