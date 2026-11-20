"""The compare_baseline tool for the execution_monitoring agent."""

from __future__ import annotations

from typing import Optional

from mataof.runtime import ToolSpec


def compare_baseline_tool(compare_with_baseline) -> ToolSpec:
    def compare_baseline(metrics: dict, baseline_metrics: Optional[dict],
                         thresholds: dict) -> dict:
        notes: list[str] = []
        comparison, labels = compare_with_baseline(
            metrics, baseline_metrics, thresholds, notes)
        return {"comparison": comparison, "labels": labels, "notes": notes}

    return ToolSpec(
        "compare_baseline", compare_baseline,
        description="仅在实测指标与 baseline 均可用时计算变化百分比",
        parameters={"required": ["metrics", "baseline_metrics", "thresholds"],
                    "properties": {"metrics": {"type": "object"},
                                   "baseline_metrics": {"type": "object"},
                                   "thresholds": {"type": "object"}}},
        side_effect="none", cost="low",
    )
