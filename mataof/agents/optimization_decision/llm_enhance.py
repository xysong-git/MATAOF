"""Optimization Decision Agent 的 LLM 语义增强（混合增强模式）。

原则：确定性评分与风险门控是权威；LLM 只提供：
1. preferences      ：各维度候选偏好排序（仅在候选集合内，严格校验）；
                      默认仅作展示（llm_analysis 节）；开启 preference_bonus 时，
                      第一偏好获得 +0.05 加分——加分不参与风险门控（LLM 不能解锁
                      高风险策略），不能改变"证据不足回退 baseline"的安全路径。
2. semantic_reason  ：对最终决策的自然语言解读（基于结构化证据，标注 llm_generated）。

LLM 不可用/超时/输出非法 → available=false + notes，确定性决策完全不变（兜底）。
"""

from __future__ import annotations

import json
import re
from typing import Optional

from mataof.llm import LLMClient
from mataof.prompts.optimization_decision import (
    DECISION_SYSTEM_PROMPT,
    DIMENSIONS,
    SYSTEM_PROMPT,
    build_decision_messages,
    build_decision_prompt,
    build_preferences_messages,
    build_preferences_prompt,
    build_reason_messages,
    build_reason_prompt,
)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def validate_preferences(raw: object, candidates: dict, notes: list) -> dict:
    """校验 LLM 偏好：维度正确、策略名 ∈（候选 ∩ 目录）。非法条目丢弃。"""
    out: dict = {}
    if not isinstance(raw, dict):
        notes.append("LLM preferences 不是对象，忽略")
        return out
    for dim in DIMENSIONS:
        allowed = {c["name"] if isinstance(c, dict) else c
                   for c in (candidates.get(dim) or [])}
        values = raw.get(dim)
        if not isinstance(values, list):
            continue
        valid = []
        for name in values:
            if name in allowed:
                valid.append(name)
            else:
                notes.append(f"LLM 偏好中忽略非法策略名（维度 {dim}）：{name}")
        if valid:
            out[dim] = valid
    return out


def parse_llm_json(text: str, notes: list) -> Optional[dict]:
    m = _JSON_RE.search(text or "")
    if not m:
        notes.append("LLM 输出不是合法 JSON，忽略本次增强")
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        notes.append("LLM 输出 JSON 解析失败，忽略本次增强")
        return None
    return data if isinstance(data, dict) else None


def request_preferences(llm: LLMClient, decision_input: dict, candidates: dict,
                        notes: list) -> dict:
    """评分前请求候选偏好（仅 preference_bonus 开启时调用）。失败 → {}。"""
    try:
        text = llm.chat(build_preferences_messages(decision_input))
    except Exception as exc:
        notes.append(f"LLM 偏好请求异常（{type(exc).__name__}），不使用偏好加分")
        return {}
    if text is None:
        notes.append("LLM 偏好请求失败，不使用偏好加分")
        return {}
    data = parse_llm_json(text, notes)
    if data is None:
        return {}
    return validate_preferences(data.get("preferences"), candidates, notes)


# ---------------------------------------------------------------------------
# LLM 参与决策（decision_mode="llm_primary"）：LLM 选择策略，确定性为兜底
# ---------------------------------------------------------------------------


def validate_llm_decisions(raw: object, candidates: dict, applicable: dict,
                           requirements_met: dict, notes: list) -> dict:
    """合法性校验：策略名 ∈（候选 ∩ 目录）且维度适用且需求满足。非法条目丢弃。

    applicable      ：{dim: bool}（确定性评估的维度适用性）
    requirements_met：{dim: {name: bool}}（确定性评估的需求检查）
    返回 {dim: name}（全部通过校验的维度选择）。
    """
    out: dict = {}
    if not isinstance(raw, dict):
        notes.append("LLM 决策输出不是对象，忽略，回退确定性决策")
        return out
    for dim in DIMENSIONS:
        name = raw.get(dim)
        if name is None:
            continue   # LLM 认为不适用 → 该维度保持确定性决策
        if not applicable.get(dim, False):
            notes.append(f"LLM 决策忽略（维度不适用）：{dim}={name}")
            continue
        allowed = {c["name"] if isinstance(c, dict) else c
                   for c in (candidates.get(dim) or [])}
        if name not in allowed:
            notes.append(f"LLM 决策忽略（候选外策略名）：{dim}={name}")
            continue
        if requirements_met.get(dim, {}).get(name) is not True:
            notes.append(f"LLM 决策忽略（需求不满足）：{dim}={name}")
            continue
        out[dim] = name
    return out


def request_llm_decision(llm: LLMClient, decision_input: dict, candidates: dict,
                         applicable: dict, requirements_met: dict,
                         notes: list) -> dict:
    """请求 LLM 决策（decision_mode=llm_primary）。失败/非法 → 返回校验后的
    空/部分结果；调用方对未覆盖维度保持确定性决策。"""
    try:
        text = llm.chat(build_decision_messages(decision_input, candidates))
    except Exception as exc:
        notes.append(f"LLM 决策请求异常（{type(exc).__name__}），回退确定性决策")
        return {}
    if text is None:
        notes.append("LLM 决策请求失败（超时/网络/服务不可用），回退确定性决策")
        return {}
    data = parse_llm_json(text, notes)
    if data is None:
        notes.append("LLM 决策输出解析失败，回退确定性决策")
        return {}
    decisions = validate_llm_decisions(data.get("decisions"), candidates,
                                       applicable, requirements_met, notes)
    reasons = data.get("reasons") if isinstance(data, dict) else None
    if decisions:
        if isinstance(reasons, dict):
            return {"decisions": decisions, "reasons": reasons}
        return {"decisions": decisions, "reasons": {}}
    return {}


def build_llm_analysis(llm: Optional[LLMClient], decision_input: dict,
                       decision_output: dict, candidates: dict) -> dict:
    """生成决策输出的 llm_analysis 节。llm=None/失败 → available=false（兜底）。"""
    section = {
        "available": False,
        "semantic_reason": None,
        "preferences": {},
        "notes": [],
    }
    if llm is None:
        section["notes"].append("LLM 未启用（provider=none 或不可用）")
        return section
    try:
        text = llm.chat(build_reason_messages(decision_input, decision_output))
    except Exception as exc:
        section["notes"].append(f"LLM 调用异常（{type(exc).__name__}），回退确定性路径")
        return section
    if text is None:
        section["notes"].append("LLM 调用失败（超时/网络/服务不可用），回退确定性路径")
        return section
    data = parse_llm_json(text, section["notes"])
    if data is None:
        return section

    section["available"] = True
    reason = data.get("semantic_reason")
    if isinstance(reason, str) and reason.strip():
        section["semantic_reason"] = reason.strip()
    else:
        section["notes"].append("LLM 未给出决策解读，置为 null")
    section["preferences"] = validate_preferences(data.get("preferences"), candidates,
                                                  section["notes"])
    return section
