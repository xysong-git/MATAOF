"""The request_evidence tool for the optimization_decision agent."""

from __future__ import annotations

from mataof.runtime import ToolSpec


def request_evidence_tool(recall) -> ToolSpec:
    return ToolSpec(
        "request_evidence", recall,
        description="向知识记忆 Agent 请求补充历史证据（只读）",
        parameters={"required": [], "properties": {}},
        side_effect="read", cost="low",
    )


def request_evidence(bus_request, bus, query_id, recall_max_records) -> dict:
    """OD → KM：证据为空时请求一次更宽的历史检索。"""
    payload, error = bus_request(
        bus, "optimization_decision", "knowledge_memory",
        "recall",
        {"query_id": query_id,
         "max_records": recall_max_records(),
         "reason": "empty_evidence"})
    if error is not None:
        return {"ok": False, "error": error,
                "historical_records": []}
    retrieval = payload.get("retrieval") or {}
    meta = payload.get("agent")
    return {
        "ok": True,
        "historical_records":
            retrieval.get("matched_records_for_decision") or [],
        "retrieval": {
            "matched_count":
                len(retrieval.get("matched_records") or []),
            "usable_count":
                len(retrieval.get(
                    "matched_records_for_decision") or []),
            "knowledge_confidence":
                retrieval.get("knowledge_confidence"),
            "truncated": retrieval.get("truncated"),
        },
        # 补充检索也是一次 Agent 运行，摘要写入 evidence_recall
        "agent": ({
            "steps": meta.get("steps"),
            "terminated_by": meta.get("terminated_by"),
            "retrieval_termination":
                meta.get("retrieval_termination"),
            "final_max_records": meta.get("final_max_records"),
            "retrieval_ms_total": meta.get("retrieval_ms_total"),
        } if isinstance(meta, dict) else None),
    }
