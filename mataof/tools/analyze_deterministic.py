"""The analyze_deterministic tool for the query_analysis agent."""

from __future__ import annotations

from typing import Optional

from mataof.runtime import ToolSpec


def analyze_deterministic_tool(deterministic_output, gap_signals, cfg) -> ToolSpec:
    def analyze_tool(query: str, query_id: str = "",
                     database_state: Optional[dict] = None) -> dict:
        output, parse_ctx = deterministic_output(
            query, query_id, database_state)
        return {
            "analysis": output,
            "signals": gap_signals(output, parse_ctx, cfg),
        }

    return ToolSpec(
        "analyze_deterministic", analyze_tool,
        description="确定性解析 + 特征提取 + 置信度 + 特征向量（无外部调用）",
        parameters={"required": ["query"],
                    "properties": {"query": {"type": "string"},
                                   "query_id": {"type": "string"},
                                   "database_state": {"type": "object"}}},
        side_effect="read", cost="low",
    )
