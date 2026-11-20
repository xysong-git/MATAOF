"""The llm_annotate tool for the execution_monitoring agent."""

from __future__ import annotations

from mataof.runtime import ToolSpec


def annotate_monitoring_tool(build_llm_analysis, llm) -> ToolSpec:
    def llm_tool(monitoring_output: dict) -> dict:
        return build_llm_analysis(llm, monitoring_output)

    return ToolSpec(
        "llm_annotate", llm_tool,
        description="LLM 事实复述与异常关联解读（数字级校验；只写 llm_analysis）",
        parameters={"required": ["monitoring_output"],
                    "properties": {"monitoring_output": {"type": "object"}}},
        side_effect="none", cost="high",
    )
