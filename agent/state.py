"""
State definitions for the LangGraph Meeting Assistant Agent.

Co-pilot mode: the user hears the client through tab audio and Aurora
generates what the user should say back. Context entries are labeled
"client" (heard) and "assistant" (Aurora's suggested reply).
"""

import operator
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class MeetingPhase(str, Enum):
    INTRODUCTION    = "introduction"
    DISCUSSION      = "discussion"
    PROBLEM_SOLVING = "problem_solving"
    DECISION        = "decision"
    CLOSING         = "closing"


@dataclass
class CDAFCognitiveState:
    """Aurora's live mental model of the client conversation."""

    main_topics:     List[str]         = field(default_factory=list)
    key_entities:    Dict[str, List]   = field(default_factory=dict)
    decisions_made:  List[str]         = field(default_factory=list)
    action_items:    List[str]         = field(default_factory=list)
    open_questions:  List[str]         = field(default_factory=list)

    recent_context:      List[Dict[str, str]] = field(default_factory=list)
    context_window_size: int                  = 14

    meeting_phase:   MeetingPhase = MeetingPhase.INTRODUCTION
    utterance_count: int          = 0

    # Lowered from 0.65 → 0.45: in co-pilot mode almost every substantive
    # client utterance deserves a reply. The fast filter still catches
    # pleasantries before this threshold is even consulted.
    relevance_threshold: float = 0.45

    small_talk_patterns: List[str] = field(default_factory=lambda: [
        # Pure greetings and farewells
        "hello", "hi there", "hey there", "how are you", "how are we doing",
        "good morning", "good afternoon", "good evening",
        "nice to meet you", "how's your day",
        "bye", "goodbye", "see you", "see you later", "take care", "talk later",
        "have a good one", "have a good day",
        # Audio checks
        "can you hear me", "are you there", "is this working",
        "can everyone see", "can everyone hear",
        # Pure acknowledgment (without a meaningful follow-up)
        "thank you", "thanks", "thanks a lot",
        "uh huh", "mm", "mmm", "got it",
        # NOTE: removed "okay", "yeah", "sure", "absolutely", "exactly",
        # "correct", "understood", "makes sense", "sounds good", "perfect"
        # — these often precede or contain real content in client calls.
    ])

    def add_to_context(self, role: str, content: str) -> None:
        self.recent_context.append({"role": role, "content": content})
        if len(self.recent_context) > self.context_window_size:
            self.recent_context = self.recent_context[-self.context_window_size:]

    def increment_utterance(self) -> None:
        self.utterance_count += 1

    def to_prompt_summary(self) -> str:
        lines: List[str] = []

        if self.main_topics:
            lines.append(f"Topics discussed: {', '.join(self.main_topics[:6])}")

        entity_parts: List[str] = []
        for kind, items in self.key_entities.items():
            if items:
                entity_parts.append(f"{kind}: {', '.join(items[:4])}")
        if entity_parts:
            lines.append("Entities — " + " | ".join(entity_parts))

        if self.decisions_made:
            lines.append("Client decisions: " + " | ".join(self.decisions_made[-3:]))
        if self.action_items:
            lines.append("Action items: " + " | ".join(self.action_items[-3:]))
        if self.open_questions:
            lines.append("Open questions from client: " + " | ".join(self.open_questions[-3:]))

        lines.append(f"Phase: {self.meeting_phase.value}")
        lines.append(f"Client utterances so far: {self.utterance_count}")

        if self.recent_context:
            lines.append("Recent exchange:")
            for m in self.recent_context[-6:]:
                role_label = "CLIENT" if m["role"] == "client" else "USER"
                snippet = m["content"][:160].replace("\n", " ")
                lines.append(f"  [{role_label}] {snippet}")

        return "\n".join(lines) if lines else "Call just started — no context yet."


class AgentState(TypedDict):
    """State dict that flows through every node of the LangGraph graph."""

    raw_transcript:    str
    cleaned_transcript: str

    is_relevant:      bool
    relevance_score:  float
    relevance_reason: str
    relevance_meta:   Dict[str, Any]

    cdaf_state: CDAFCognitiveState

    needs_response: bool
    response:       Optional[str]
    response_type:  str
    confidence:     float

    meeting_history: Annotated[List[Dict[str, Any]], operator.add]

    error: Optional[str]