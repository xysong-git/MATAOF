"""The retrieve_round tool for the knowledge_memory agent."""

from __future__ import annotations

from typing import Optional

from mataof.runtime import ToolSpec


def retrieve_round_tool(retrieve, query_analysis, database_state, system_state, query_id, summary) -> ToolSpec:
    def retrieve_round(max_records: Optional[int]) -> dict:
        timing: dict = {}
        result = retrieve(
            query_analysis,
            database_state=database_state,
            system_state=system_state,
            query_id=query_id,
            llm_summary=False,   # 每轮不调用；最终统一一次
            max_records=max_records,
            summary=summary,
            timing_out=timing,
        )
        return {"retrieval": result, "timing": timing}

    return ToolSpec(
        "retrieve_round", retrieve_round,
        description="按给定 top-K 检索历史知识（三层匹配 + 匹配计数）",
        parameters={"required": ["max_records"],
                    "properties": {"max_records": {"type": ["integer", "null"]}}},
        side_effect="read", cost="low",
    )
