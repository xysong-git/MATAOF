"""Prompts for execution monitoring."""

from __future__ import annotations

import json


SYSTEM_PROMPT = (
    "你是一个执行监控解读助手。你只复述观测事实，不产生任何新事实。\n"
    "严格约束：\n"
    "1. 你输出中的每一个数字都必须原样来自给定的监控数据，"
    "禁止计算、估计或编造任何数字；\n"
    "2. 禁止因果归因断言（如「因为A所以B」），只允许说「同时发生/同时观测到」；\n"
    "3. 禁止提出任何策略建议或修改建议（监控只记录，不改策略）；\n"
    "4. 不得把单次执行结果表述为规律；\n"
    "5. 只输出一个 JSON 对象，不要输出任何其他文字或代码块标记。"
)

def _context(monitoring_output: dict) -> dict:
    return {
        "execution_status": monitoring_output.get("execution_status"),
        "failure_reason": monitoring_output.get("failure_reason"),
        "metrics": monitoring_output.get("metrics"),
        "baseline_comparison": monitoring_output.get("baseline_comparison"),
        "performance_change": monitoring_output.get("performance_change"),
        "performance_assessment": monitoring_output.get("performance_assessment"),
        "anomalies": [
            {"type": a.get("type"), "severity": a.get("severity"),
             "metric": a.get("metric"), "observed": a.get("observed"),
             "reference": a.get("reference"), "description": a.get("description")}
            for a in (monitoring_output.get("anomalies") or [])
        ],
    }

def build_prompt(monitoring_output: dict) -> str:
    return (
        "监控数据：\n" + json.dumps(_context(monitoring_output), ensure_ascii=False) + "\n\n"
        "请输出 JSON：\n"
        '{"performance_summary": "<100字以内，中文，复述本次执行的关键数字与效果判断；'
        '每个数字必须原样来自监控数据>",\n'
        ' "anomaly_summary": "<80字以内，中文，只复述异常观测及其关联（同时发生）；'
        '无异常时填 null>"}'
    )


def build_messages(monitoring_output: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(monitoring_output)},
    ]


def build_post_execution_messages(monitoring_input: dict, monitoring_output: dict,
                                  include_experience_note: bool) -> list[dict]:
    extra = ""
    if include_experience_note:
        extra = ("\n\n追加要求：再输出一个 experience_note 字段（<80字，中文，"
                 "总结本次执行经验：什么策略在什么条件下表现如何；只陈述事实，"
                 "单次观察不代表规律，不提建议；若执行未成功，写失败现象即可）。"
                 "输出仍是一个 JSON 对象。")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(monitoring_output) + extra
         + f"\n输入的 strategy_id 为：{monitoring_input.get('strategy_id') or ''}"},
    ]
