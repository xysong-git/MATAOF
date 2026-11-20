"""The normalize_facts tool for the execution_monitoring agent."""

from __future__ import annotations

from mataof.runtime import ToolSpec


def normalize_facts_tool(normalize_status, resolve_thresholds, normalize_metrics) -> ToolSpec:
    def normalize_facts(monitoring_input: dict) -> dict:
        raw = monitoring_input if isinstance(monitoring_input, dict) else {}
        notes: list[str] = []
        status, failure_reason = normalize_status(
            raw.get("execution_status"), raw.get("failure_reason"), notes)
        thresholds = resolve_thresholds(raw.get("thresholds"), notes)
        metrics = normalize_metrics(raw.get("metrics"), notes)
        baseline_raw = raw.get("baseline_metrics")
        return {
            "status": status,
            "failure_reason": failure_reason,
            "thresholds": thresholds,
            "metrics": metrics,
            "notes": notes,
            "has_metrics": any(v is not None for v in metrics.values()),
            "has_baseline": isinstance(baseline_raw, dict) and bool(baseline_raw),
        }

    return ToolSpec(
        "normalize_facts", normalize_facts,
        description="校验执行状态/指标/阈值（无效值置 null，不估计）",
        parameters={"required": ["monitoring_input"],
                    "properties": {"monitoring_input": {"type": "object"}}},
        side_effect="none", cost="low",
    )
