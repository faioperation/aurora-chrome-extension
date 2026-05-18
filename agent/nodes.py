"""
LangGraph node functions — one per graph step.
"""

from typing import Any, Dict

from .cdaf import CDAFHybridModel
from .state import AgentState, CDAFCognitiveState

_cdaf = CDAFHybridModel()


async def preprocess_transcript(state: AgentState) -> Dict[str, Any]:
    raw     = state.get("raw_transcript", "").strip()
    cleaned = " ".join(raw.split()).strip(".,;")
    return {"cleaned_transcript": cleaned, "error": None}


async def check_relevance(state: AgentState) -> Dict[str, Any]:
    transcript = state["cleaned_transcript"]
    cdaf_state = state.get("cdaf_state") or CDAFCognitiveState()

    # Stage A — fast filter
    is_small_talk, fast_conf = _cdaf.fast_filter(transcript, cdaf_state)
    if is_small_talk and fast_conf >= 0.85:
        return {
            "is_relevant":      False,
            "relevance_score":  round(1.0 - fast_conf, 3),
            "relevance_reason": "Caught by fast rule-based filter",
            "relevance_meta":   {"category": "small_talk", "fast_filter": True},
            "needs_response":   False,
            "response":         None,
            "response_type":    "skip",
            "confidence":       0.0,
            "cdaf_state":       cdaf_state,
        }

    # Stage B — LLM scorer
    score, reason, meta = await _cdaf.score_relevance(transcript, cdaf_state)
    is_relevant = score >= cdaf_state.relevance_threshold

    return {
        "is_relevant":      is_relevant,
        "relevance_score":  round(score, 3),
        "relevance_reason": reason,
        "relevance_meta":   meta,
        "needs_response":   is_relevant,
        "cdaf_state":       cdaf_state,
    }


async def update_cognitive_context(state: AgentState) -> Dict[str, Any]:
    transcript = state["cleaned_transcript"]
    cdaf_state = state["cdaf_state"]
    meta       = state.get("relevance_meta", {})

    updated = await _cdaf.update_cognitive_state(transcript, meta, cdaf_state)
    return {"cdaf_state": updated}


async def generate_response(state: AgentState) -> Dict[str, Any]:
    transcript = state["cleaned_transcript"]
    cdaf_state = state["cdaf_state"]
    meta       = state.get("relevance_meta", {})

    response, rtype, confidence = await _cdaf.generate_grounded_response(
        transcript, cdaf_state, meta
    )

    history_entry: Dict[str, Any] = {
        "transcript":    transcript,
        "response":      response,
        "response_type": rtype,
        "confidence":    confidence,
        "topics":        meta.get("detected_topics", []),
        "phase":         cdaf_state.meeting_phase.value,
    }

    return {
        "response":        response,
        "response_type":   rtype,
        "confidence":      confidence,
        "meeting_history": [history_entry],
    }


async def skip_node(state: AgentState) -> Dict[str, Any]:
    return {
        "response":        None,
        "response_type":   "skip",
        "confidence":      0.0,
        "meeting_history": [],
    }


def route_relevance(state: AgentState) -> str:
    return "process" if state.get("is_relevant", False) else "skip"