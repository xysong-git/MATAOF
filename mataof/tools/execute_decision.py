"""The execute_decision tool for the optimization_decision agent."""

from __future__ import annotations

import time
from typing import Any, Optional

from mataof.runtime import AgentBus, ToolSpec


def execute_decision_tool(execute) -> ToolSpec:
    return ToolSpec(
        "execute_decision", execute,
        description="执行当前决策选中的计划，返回执行事实、监控反馈与参照",
        parameters={"required": ["decision"],
                    "properties": {"decision": {"type": "object"}}},
        side_effect="execute", cost="high",
    )


def execute_decision(runner, decision: dict, query: str, query_id: str,
                     analysis: dict, historical_records: Any,
                     bus: Optional[AgentBus] = None) -> dict:
    """Agent 的执行工具：异常也转成事实性的失败结果，不中断控制环。"""
    t_exec = time.perf_counter()
    try:
        return runner._execute_and_monitor(
            decision, query, query_id, analysis, historical_records,
            bus=bus, monitor_sender="optimization_decision")
    except Exception as exc:   # 执行层异常 → failed（真实错误文本，不编造）
        execution_ms = (time.perf_counter() - t_exec) * 1000.0
        t_mon = time.perf_counter()
        reason = f"{type(exc).__name__}: {exc}"
        monitoring_input = {
            "query_id": query_id,
            "strategy_id": (decision.get("selected_strategy") or {}).get("strategy_id") or "",
            "execution_status": "failed",
            "failure_reason": reason,
            "metrics": {},
            "baseline_metrics": None,
            "historical_reference": None,
            "thresholds": runner.config.thresholds or None,
        }
        try:
            feedback, monitoring_agent = runner._monitor(
                monitoring_input, llm=None, external_llm=True,
                bus=bus, sender="optimization_decision")
        except Exception as mon_exc:
            feedback = runner._monitoring_unavailable(monitoring_input, mon_exc)
            monitoring_agent = None
        return {
            "agent": monitoring_agent,
            "execution": {
                "execution_status": "failed",
                "failure_reason": reason,
                "metrics": {},
                "baseline_metrics": None,
                "timestamp": None,
            },
            "monitoring": feedback,
            "monitoring_reference": None,
            "monitoring_input": monitoring_input,
            "execution_ms": round(execution_ms, 3),
            "monitoring_ms": round((time.perf_counter() - t_mon) * 1000.0, 3),
        }
