"""
LangGraph graph builder + persistent MeetingAssistantGraph wrapper.
"""

from langgraph.graph import END, START, StateGraph

from .nodes import (
    check_relevance,
    generate_response,
    preprocess_transcript,
    route_relevance,
    skip_node,
    update_cognitive_context,
)
from .state import AgentState, CDAFCognitiveState


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("preprocess",      preprocess_transcript)
    g.add_node("check_relevance", check_relevance)
    g.add_node("update_context",  update_cognitive_context)
    g.add_node("generate",        generate_response)
    g.add_node("skip",            skip_node)

    g.add_edge(START, "preprocess")
    g.add_edge("preprocess", "check_relevance")

    g.add_conditional_edges(
        "check_relevance",
        route_relevance,
        {"process": "update_context", "skip": "skip"},
    )

    g.add_edge("update_context", "generate")
    g.add_edge("generate", END)
    g.add_edge("skip",     END)

    return g.compile()


class MeetingAssistantGraph:
    """One instance per WebSocket session — holds persistent CDAF state."""

    def __init__(self) -> None:
        self._graph           = build_graph()
        self._cdaf_state      = CDAFCognitiveState()
        self._meeting_history = []

    async def process(self, transcript: str) -> dict | None:
        if not transcript.strip():
            return None

        initial: AgentState = {
            "raw_transcript":     transcript,
            "cleaned_transcript": "",
            "is_relevant":        False,
            "relevance_score":    0.0,
            "relevance_reason":   "",
            "relevance_meta":     {},
            "cdaf_state":         self._cdaf_state,
            "needs_response":     False,
            "response":           None,
            "response_type":      "skip",
            "confidence":         0.0,
            "meeting_history":    [],
            "error":              None,
        }

        try:
            result = await self._graph.ainvoke(initial)

            self._cdaf_state = result["cdaf_state"]
            if result.get("meeting_history"):
                self._meeting_history.extend(result["meeting_history"])

            if result["response_type"] == "skip" or not result.get("response"):
                return None

            return {
                "response":      result["response"],
                "response_type": result["response_type"],
                "confidence":    result["confidence"],
                "relevance":     result["relevance_score"],
                "topics":        self._cdaf_state.main_topics[-3:],
                "phase":         self._cdaf_state.meeting_phase.value,
                "decisions":     self._cdaf_state.decisions_made[-2:],
                "action_items":  self._cdaf_state.action_items[-2:],
            }

        except Exception as exc:
            print(f"[Graph] Processing error: {exc}")
            return {
                "response":      f"Agent error: {exc}",
                "response_type": "error",
                "confidence":    0.0,
                "relevance":     0.0,
                "topics":        [],
                "phase":         "unknown",
                "decisions":     [],
                "action_items":  [],
            }

    @property
    def meeting_summary(self) -> dict:
        cs = self._cdaf_state
        return {
            "topics":       cs.main_topics,
            "entities":     cs.key_entities,
            "decisions":    cs.decisions_made,
            "action_items": cs.action_items,
            "questions":    cs.open_questions,
            "phase":        cs.meeting_phase.value,
            "utterances":   cs.utterance_count,
            "history_len":  len(self._meeting_history),
        }