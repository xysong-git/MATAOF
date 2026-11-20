"""Knowledge Memory Agent 的 LLM 语义增强（混合增强模式）。

原则：历史记录是事实（append-only），相似度检索是权威；LLM 只提供解读与总结：
1. retrieve 增强：`semantic_summary` —— 对匹配结果/成功模式/失败经验的自然语言
   解读（llm_generated）。**禁止提出任何策略建议或推荐**（KM 不决策原则不变，
   prompt 与测试双重约束）；
2. update 增强：`experience_note` —— 对本次执行经验的自然语言总结，随记录存入
   知识库的 `llm_note` 字段（LLM 生成元数据，与事实字段隔离）。

LLM 不可用/超时/输出非法 → available=false + notes，检索结果与入库记录完全不变
（确定性兜底）。
"""

from __future__ import annotations

import json
import re
from typing import Optional

from mataof.llm import LLMClient
from mataof.prompts.knowledge_memory import (
    SYSTEM_PROMPT,
    build_retrieve_messages,
    build_retrieve_prompt,
    build_update_messages,
    build_update_prompt,
)


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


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


def _chat(llm: LLMClient, messages: list, notes: list) -> Optional[str]:
    try:
        return llm.chat(messages)
    except Exception as exc:
        notes.append(f"LLM 调用异常（{type(exc).__name__}），回退确定性路径")
        return None


def build_retrieve_llm_analysis(llm: Optional[LLMClient], retrieve_output: dict,
                                query_analysis: dict) -> dict:
    """retrieve 输出的 llm_analysis 节。"""
    section = {"available": False, "semantic_summary": None, "notes": []}
    if llm is None:
        section["notes"].append("LLM 未启用（provider=none 或不可用）")
        return section
    text = _chat(llm, build_retrieve_messages(retrieve_output), section["notes"])
    if text is None:
        if not section["notes"]:
            section["notes"].append("LLM 调用失败，回退确定性路径")
        return section
    data = parse_llm_json(text, section["notes"])
    if data is None:
        return section
    summary = data.get("semantic_summary")
    if isinstance(summary, str) and summary.strip():
        section["available"] = True
        section["semantic_summary"] = summary.strip()
    else:
        section["notes"].append("LLM 未给出语义解读，置为 null")
    return section


def request_experience_note(llm: Optional[LLMClient], feedback_input: dict,
                            update_output: dict, notes: list) -> Optional[str]:
    """请求本次执行经验总结。返回 None 表示不可用（不写入记录）。"""
    if llm is None:
        notes.append("LLM 未启用（provider=none 或不可用）")
        return None
    text = _chat(llm, build_update_messages(feedback_input, update_output), notes)
    if text is None:
        if not notes:
            notes.append("LLM 调用失败，不生成经验总结")
        return None
    data = parse_llm_json(text, notes)
    if data is None:
        return None
    note = data.get("experience_note")
    return note.strip() if isinstance(note, str) and note.strip() else None


def build_update_llm_analysis(experience_note: Optional[str], notes: list) -> dict:
    """update 输出的 llm_analysis 节。"""
    return {
        "available": experience_note is not None,
        "experience_note": experience_note,
        "notes": list(notes),
    }
