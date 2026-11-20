"""Prompts for query analysis."""

from __future__ import annotations

import json


SYSTEM_PROMPT = (
    "你是一个时序数据库查询分析助手。你的任务是基于给定的 SQL 与结构化特征，"
    "为查询分析补充语义标注。\n"
    "严格约束：\n"
    "1. 只依据给定的 SQL 与特征作答，禁止编造任何统计信息、数据量、选择率或执行结果；\n"
    "2. 无法判断时必须回答 unknown（类型提示）或 unclear（判别建议），不得猜测为确定事实；\n"
    "3. 只输出一个 JSON 对象，不要输出任何其他文字或代码块标记。"
)

def _features_summary(analysis: dict) -> dict:
    """从确定性分析结果压缩出给 LLM 的上下文（不引入任何新事实）。"""
    qf = analysis.get("query_features") or {}
    conditions = []
    for c in (qf.get("filter") or {}).get("conditions") or []:
        if c.get("type") == "tag_or_attribute" and c.get("column"):
            conditions.append({"expression": c.get("expression"), "column": c.get("column")})
    return {
        "query_type": analysis.get("query_type") or "unknown",
        "query_features": {
            "time": qf.get("time") or {},
            "device": qf.get("device") or {},
            "filter": {
                "filter_count": (qf.get("filter") or {}).get("filter_count"),
                "type_counts": (qf.get("filter") or {}).get("type_counts"),
            },
            "aggregation": {
                "has_aggregation": (qf.get("aggregation") or {}).get("has_aggregation"),
                "has_group_by": (qf.get("aggregation") or {}).get("has_group_by"),
                "has_window": (qf.get("aggregation") or {}).get("has_window"),
                "functions": [f.get("function") for f in
                              (qf.get("aggregation") or {}).get("aggregation_functions") or []],
            },
        },
        "unknown_features": analysis.get("unknown_features") or [],
        "ambiguous_conditions": conditions,
    }

def build_user_prompt(query: str, analysis: dict) -> str:
    return (
        "SQL：\n" + query + "\n\n"
        "结构化特征（确定性提取，权威）：\n"
        + json.dumps(_features_summary(analysis), ensure_ascii=False, indent=2) + "\n\n"
        "请输出 JSON：\n"
        '{"query_type_hint": "<六选一：point_query/range_query/predicate_filter_query/'
        'window_aggregation_query/complex_composite_query/unknown>（仅当确定性类型为 '
        'unknown 时给出提示，否则填 unknown）,\n'
        ' "semantic_summary": "<一句话描述查询意图，中文>",\n'
        ' "condition_hints": {"<条件表达式原文>": "tag|attribute|unclear", ...}}\n'
        "condition_hints 只覆盖 ambiguous_conditions 中列出的条件；"
        "无法判断填 unclear。"
    )


def build_messages(query: str, analysis: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(query, analysis)},
    ]
