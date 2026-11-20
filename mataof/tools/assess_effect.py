"""The assess_effect tool for the execution_monitoring agent."""

from __future__ import annotations

from typing import Optional

from mataof.runtime import ToolSpec


def assess_effect_tool(assess) -> ToolSpec:
    def assess_effect(execution_status: str, metrics: dict,
                      baseline_comparison: dict,
                      historical_reference: Optional[dict],
                      thresholds: dict) -> dict:
        notes: list[str] = []
        assessment, confidence, basis = assess(
            execution_status, metrics, baseline_comparison,
            historical_reference, thresholds, notes)
        return {"assessment": assessment, "confidence": confidence,
                "basis": basis, "notes": notes}

    return ToolSpec(
        "assess_effect", assess_effect,
        description="基于实测与 baseline/历史参照判断策略效果",
        parameters={"required": ["execution_status", "metrics",
                                 "baseline_comparison", "historical_reference",
                                 "thresholds"],
                    "properties": {"execution_status": {"type": "string"},
                                   "metrics": {"type": "object"},
                                   "baseline_comparison": {"type": "object"},
                                   "historical_reference": {"type": "object"},
                                   "thresholds": {"type": "object"}}},
        side_effect="none", cost="low",
    )
