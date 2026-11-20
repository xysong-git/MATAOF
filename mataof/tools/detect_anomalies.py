"""The detect_anomalies tool for the execution_monitoring agent."""

from __future__ import annotations

from typing import Optional

from mataof.runtime import ToolSpec


def detect_anomalies_tool(normalize_metrics, detect_anomalies) -> ToolSpec:
    def anomalies_tool(execution_status: str,
                       failure_reason: Optional[str], metrics: dict,
                       baseline_metrics: Optional[dict],
                       historical_reference: Optional[dict],
                       thresholds: dict) -> dict:
        notes: list[str] = []
        baseline = normalize_metrics(
            baseline_metrics, notes, prefix="baseline.")
        anomalies = detect_anomalies(
            execution_status, failure_reason, metrics, baseline,
            historical_reference, thresholds)
        return {"anomalies": anomalies, "notes": notes}

    return ToolSpec(
        "detect_anomalies", anomalies_tool,
        description="识别超时/失败/延迟/资源/历史偏离异常（只记录）",
        parameters={"required": ["execution_status", "failure_reason",
                                 "metrics", "baseline_metrics",
                                 "historical_reference", "thresholds"],
                    "properties": {"execution_status": {"type": "string"},
                                   "failure_reason": {"type": "string"},
                                   "metrics": {"type": "object"},
                                   "baseline_metrics": {"type": "object"},
                                   "historical_reference": {"type": "object"},
                                   "thresholds": {"type": "object"}}},
        side_effect="none", cost="low",
    )
