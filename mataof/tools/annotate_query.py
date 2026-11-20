"""The llm_annotate tool for the query_analysis agent."""

from __future__ import annotations

from mataof.runtime import ToolSpec


def annotate_query_tool(build_llm_analysis, llm) -> ToolSpec:
    def llm_tool(query: str, analysis: dict) -> dict:
        return build_llm_analysis(query, analysis, llm)

    return ToolSpec(
        "llm_annotate", llm_tool,
        description="在确定性结果上补充语义标注（只写 llm_analysis 节）",
        parameters={"required": ["query", "analysis"],
                    "properties": {"query": {"type": "string"},
                                   "analysis": {"type": "object"}}},
        side_effect="read", cost="high",
    )
