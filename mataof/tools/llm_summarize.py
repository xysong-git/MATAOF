"""The llm_summarize tool for the knowledge_memory agent."""

from __future__ import annotations

from mataof.runtime import ToolSpec


def llm_summarize_tool(build_retrieve_llm_analysis, llm, state, query_analysis) -> ToolSpec:
    def llm_summarize() -> dict:
        return build_retrieve_llm_analysis(
            llm, state["last"] or {}, query_analysis)

    return ToolSpec(
        "llm_summarize", llm_summarize,
        description="对最终检索结果生成一次 LLM 解读（只写 llm_analysis）",
        parameters={"required": [], "properties": {}},
        side_effect="none", cost="high",
    )
