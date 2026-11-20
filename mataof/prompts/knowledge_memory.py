"""Prompts for knowledge retrieval and execution experience summaries."""

from __future__ import annotations

import json


SYSTEM_PROMPT = (
    "你是一个时序数据库查询优化系统的知识记忆解读助手。你只解读历史知识，不做任何决策。\n"
    "严格约束：\n"
    "1. 只依据给定的结构化信息作答，禁止编造任何统计信息、数据量或执行结果；\n"
    "2. 禁止提出任何策略建议、推荐或「下一步应该使用什么策略」之类的表述"
    "（策略决策不属于你的职责）；\n"
    "3. 不得把单次执行结果表述为策略的永久规律；\n"
    "4. 只输出一个 JSON 对象，不要输出任何其他文字或代码块标记。"
)

def _retrieve_context(retrieve_output: dict) -> dict:
    """压缩检索输出为 LLM 上下文（不引入任何新事实）。"""
    return {
        "matched_records": [
            {"record_id": m.get("record_id"), "similarity": m.get("similarity"),
             "match_level": m.get("match_level"), "strategy_id": m.get("strategy_id"),
             "execution_result": m.get("execution_result"),
             "performance": m.get("performance")}
            for m in (retrieve_output.get("matched_records") or [])[:15]
        ],
        "match_counts": retrieve_output.get("match_counts") or {},
        "knowledge_confidence": retrieve_output.get("knowledge_confidence"),
        "historical_summary": {
            "successful_strategies": retrieve_output.get("historical_summary", {})
                .get("successful_strategies") or [],
            "failed_strategies": retrieve_output.get("historical_summary", {})
                .get("failed_strategies") or [],
        },
    }

def build_retrieve_prompt(retrieve_output: dict) -> str:
    return (
        "历史知识检索结果：\n"
        + json.dumps(_retrieve_context(retrieve_output), ensure_ascii=False) + "\n\n"
        "请输出 JSON：\n"
        '{"semantic_summary": "<150字以内，中文，解读：匹配到了什么历史知识、'
        '哪些策略在相似上下文中有成功/失败经验；只陈述事实，不提建议>"}'
    )

def _update_context(feedback_input: dict, update_output: dict) -> dict:
    record = feedback_input.get("query_analysis") or {}
    qf = record.get("query_features") or {}
    return {
        "query_type": record.get("query_type") or "unknown",
        "query_features": {
            "time": qf.get("time") or {},
            "filter": {"type_counts": (qf.get("filter") or {}).get("type_counts")},
            "aggregation": {
                "has_aggregation": (qf.get("aggregation") or {}).get("has_aggregation"),
                "has_window": (qf.get("aggregation") or {}).get("has_window"),
            },
        },
        "strategy_id": (feedback_input.get("decision") or {}).get("selected_strategy", {})
            .get("strategy_id") if isinstance(feedback_input.get("decision"), dict) else None,
        "execution": {
            "status": (feedback_input.get("monitoring") or {}).get("execution_status")
                      if isinstance(feedback_input.get("monitoring"), dict) else None,
            "performance_assessment": (feedback_input.get("monitoring") or {})
                .get("performance_assessment") if isinstance(feedback_input.get("monitoring"), dict) else None,
            "metrics": (feedback_input.get("monitoring") or {}).get("metrics")
                       if isinstance(feedback_input.get("monitoring"), dict) else None,
        },
        "update": {
            "stored": update_output.get("stored"),
            "strategy_effect": update_output.get("strategy_effect"),
        },
    }

def build_update_prompt(feedback_input: dict, update_output: dict) -> str:
    return (
        "本次执行与入库情况：\n"
        + json.dumps(_update_context(feedback_input, update_output), ensure_ascii=False) + "\n\n"
        "请输出 JSON：\n"
        '{"experience_note": "<80字以内，中文，总结本次执行经验：什么策略在什么'
        '条件下表现如何；只陈述事实，单次观察不代表规律，不提建议>"}'
    )


def build_retrieve_messages(retrieve_output: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_retrieve_prompt(retrieve_output)},
    ]


def build_update_messages(feedback_input: dict, update_output: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_update_prompt(feedback_input, update_output)},
    ]
