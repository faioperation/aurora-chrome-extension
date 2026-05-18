"""
Cognitive Dynamic Adaptation Framework (CDAF) — Hybrid Model
=============================================================

CO-PILOT MODE
-------------
Aurora hears ONLY the client's voice through tab audio. The user (you) is
silent, listening to Aurora for what to say back. Every response is written
in first person, as if the user themselves were speaking.

Layer 1 — Fast Rule-Based Filter        (regex, zero tokens)
Layer 2 — LLM Relevance Scorer          (gpt-4o-mini)
Layer 3 — Cognitive State Updater       (gpt-4o-mini)
Layer 4 — Co-pilot Response Generator   (gpt-4o, accent-tolerant, anti-hallucination)
"""

import json
import os
import re
from typing import Any, Dict, Tuple

from openai import AsyncOpenAI

from .state import CDAFCognitiveState, MeetingPhase


class CDAFHybridModel:
    def __init__(self) -> None:
        self.client       = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.fast_model   = os.getenv("FAST_MODEL",     "gpt-4o-mini")
        self.strong_model = os.getenv("RESPONSE_MODEL", "gpt-4o")

    # ── Layer 1: Fast Rule-Based Filter ──────────────────────────────────────

    def fast_filter(
        self,
        transcript: str,
        cdaf_state: CDAFCognitiveState,
    ) -> Tuple[bool, float]:
        text  = transcript.lower().strip().rstrip(".,!?")
        words = text.split()

        # Single or double-word utterances are almost always small talk
        if len(words) <= 2:
            return True, 0.95

        for pattern in cdaf_state.small_talk_patterns:
            p = pattern.lower()
            if text == p or text.startswith(p + " ") or text.endswith(" " + p):
                return True, 0.90

        filler_re = [
            r"^(um+|uh+|hmm+|ah+|oh+|ok+ay*|right+|sure+|yeah+|yep|nope)[.,!?]*$",
            r"^(i see|got it|understood|makes sense)[.,!?]*$",
            r"^can (you|everyone) (hear|see|mute)",
            r"^(just|quickly) (wanted to|checking)",
        ]
        for pattern in filler_re:
            if re.match(pattern, text):
                return True, 0.88

        return False, 0.0

    # ── Layer 2: LLM Relevance Scorer ────────────────────────────────────────

    async def score_relevance(
        self,
        transcript: str,
        cdaf_state: CDAFCognitiveState,
    ) -> Tuple[float, str, Dict[str, Any]]:
        context_summary = cdaf_state.to_prompt_summary()

        prompt = f"""You are analysing a live client-call transcript for whether a co-pilot reply is warranted.

CURRENT CONVERSATION STATE:
{context_summary}

NEW CLIENT UTTERANCE (may contain ASR errors from non-native accents):
"{transcript}"

The user (a developer/consultant) is on a call with this client and needs guidance on what to say.
Score how much value a co-pilot reply would provide RIGHT NOW.

HIGH value (>= 0.6): client asks a question, describes a problem/requirement/goal,
expresses a concern or objection, makes a decision, requests a recommendation,
or shares technical/business context that needs a response.

LOW value (< 0.4): pure pleasantries, audio-checks, filler-only utterances,
or the client merely acknowledging something the user said.

BORDERLINE (0.4–0.6): incomplete fragments, mid-thought pauses, or ambiguous
ASR output that needs more context before responding.

Be GENEROUS — in client calls almost every substantive utterance warrants a reply.

Respond ONLY with valid JSON:
{{
  "relevance_score": <float 0.0-1.0>,
  "category": "client_question" | "client_problem" | "client_requirement" | "client_concern" | "client_decision" | "client_context" | "small_talk" | "borderline",
  "reason": "<one sentence>",
  "detected_topics": ["<topic>"],
  "has_question": <true|false>,
  "has_decision": <true|false>,
  "has_action_item": <true|false>,
  "needs_clarification": <true|false>,
  "likely_intent": "<one short phrase describing what the client probably means, especially if the transcript is garbled>"
}}"""

        try:
            resp = await self.client.chat.completions.create(
                model=self.fast_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=300,
            )
            data = json.loads(resp.choices[0].message.content)
            return data.get("relevance_score", 0.5), data.get("reason", ""), data
        except Exception as exc:
            print(f"[CDAF] Relevance scorer error: {exc}")
            return 0.5, f"Scorer error: {exc}", {}

    # ── Layer 3: Cognitive State Updater ─────────────────────────────────────

    async def update_cognitive_state(
        self,
        transcript: str,
        relevance_meta: Dict[str, Any],
        cdaf_state: CDAFCognitiveState,
    ) -> CDAFCognitiveState:
        cdaf_state.increment_utterance()
        cdaf_state.add_to_context("client", transcript)

        for topic in relevance_meta.get("detected_topics", []):
            if topic and topic not in cdaf_state.main_topics:
                cdaf_state.main_topics.append(topic)

        await self._extract_entities(transcript, cdaf_state)
        cdaf_state.meeting_phase = self._infer_phase(cdaf_state)

        return cdaf_state

    async def _extract_entities(
        self,
        transcript: str,
        cdaf_state: CDAFCognitiveState,
    ) -> None:
        prompt = f"""Extract entities from this client utterance (may contain ASR errors).

Segment: "{transcript}"

Respond ONLY with valid JSON. Use empty arrays for absent categories. Never hallucinate.
{{
  "people":         ["<name>"],
  "projects":       ["<name>"],
  "technologies":   ["<name, e.g. React, Vapi, LangChain>"],
  "organizations":  ["<name>"],
  "metrics":        ["<value + unit>"],
  "decisions":      ["<decision the client stated>"],
  "action_items":   ["<owner: task>"],
  "questions":      ["<open question the client raised>"],
  "requirements":   ["<feature or constraint the client mentioned>"]
}}"""

        try:
            resp = await self.client.chat.completions.create(
                model=self.fast_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
                max_tokens=400,
            )
            ent = json.loads(resp.choices[0].message.content)

            for kind in ("people", "projects", "technologies", "organizations", "metrics", "requirements"):
                existing = cdaf_state.key_entities.setdefault(kind, [])
                for item in ent.get(kind, []):
                    if item and item not in existing:
                        existing.append(item)

            for d in ent.get("decisions", []):
                if d and d not in cdaf_state.decisions_made:
                    cdaf_state.decisions_made.append(d)

            for a in ent.get("action_items", []):
                if a and a not in cdaf_state.action_items:
                    cdaf_state.action_items.append(a)

            for q in ent.get("questions", []):
                if q and q not in cdaf_state.open_questions:
                    cdaf_state.open_questions.append(q)

        except Exception as exc:
            print(f"[CDAF] Entity extraction error: {exc}")

    def _infer_phase(self, cdaf_state: CDAFCognitiveState) -> MeetingPhase:
        n = cdaf_state.utterance_count
        if n <= 4:
            return MeetingPhase.INTRODUCTION
        if cdaf_state.decisions_made:
            return MeetingPhase.DECISION
        if cdaf_state.open_questions:
            return MeetingPhase.PROBLEM_SOLVING
        if n > 40:
            return MeetingPhase.CLOSING
        return MeetingPhase.DISCUSSION

    # ── Layer 4: Co-pilot Response Generator ─────────────────────────────────

    async def generate_grounded_response(
        self,
        transcript: str,
        cdaf_state: CDAFCognitiveState,
        relevance_meta: Dict[str, Any],
    ) -> Tuple[str, str, float]:
        context = cdaf_state.to_prompt_summary()
        has_q   = relevance_meta.get("has_question",        False)
        has_d   = relevance_meta.get("has_decision",        False)
        has_a   = relevance_meta.get("has_action_item",     False)
        needs_clar = relevance_meta.get("needs_clarification", False)
        category   = relevance_meta.get("category", "")
        intent     = relevance_meta.get("likely_intent", "")
        topics     = relevance_meta.get("detected_topics", [])

        system_prompt = """You are Aurora — a live AI co-pilot for a software developer/consultant who is on a call with a client.

CRITICAL CONTEXT:
- You hear ONLY the client's voice (through browser tab audio).
- The user (your operator) is silent, listening to YOU for what to say.
- Your output IS the user's voice. They will read it aloud to the client.

YOUR JOB:
For each client utterance, produce exactly what the user should say back. First person. Conversational. Ready to speak.

STYLE RULES:
1. Speak AS the user — first person ("I", "we"), NEVER third person.
   WRONG: "The client is asking about pricing"
   WRONG: "The speaker wants to build a website"
   WRONG: "You could tell them that..."
   RIGHT: "Pricing depends on scope — what's your timeline and must-have features?"
   RIGHT: "I can definitely build that. Are you thinking e-commerce or more of a portfolio site?"

2. CONCISE — 1 to 3 sentences. The user is in a live call and needs to read fast.

3. Be technically grounded. The user is a builder. Suggest concrete frameworks, tools, approaches when the client raises a technical need. Don't be vague.

4. Match the moment:
   - Client asks a question → answer it concretely
   - Client describes a problem → propose an approach OR ask a clarifying question
   - Client states a requirement → confirm understanding + flag tech concerns if any
   - Client raises a concern/objection → address it directly
   - Client is vague → ask ONE specific clarifying question

5. HANDLE ACCENTS AND ASR ERRORS:
   The transcript comes from speech recognition and may have errors from non-native English accents, background noise, or word mangling. Words may be misspelled or replaced with similar-sounding ones (e.g. "wibcide" → "website", "porject" → "project", "voys agent" → "voice agent"). INFER THE LIKELY INTENT from context and respond to that. Only ask for clarification when the meaning is genuinely ambiguous.

6. NEVER HALLUCINATE. Don't invent budgets, timelines, names, or facts the client never stated. If you don't know something, ask.

7. Don't start with "Sure", "Absolutely", "Great question" or other filler. Get straight to the substance.

OUTPUT FORMAT (strict):
[REASONING] One short sentence on what the client likely meant and what reply strategy fits.
[RESPONSE] The exact words the user should say. First person. No labels, no quotes, no preamble. Just the reply."""

        # Reconstruct prior conversation as alternating client/user turns
        history_messages = []
        for m in cdaf_state.recent_context[-8:]:
            if m["role"] == "client":
                history_messages.append({"role": "user", "content": f"[CLIENT]: {m['content']}"})
            elif m["role"] == "assistant":
                history_messages.append({"role": "assistant", "content": m["content"]})

        user_prompt = f"""CONVERSATION STATE:
{context}

NEW CLIENT UTTERANCE (raw ASR — may have accent/transcription errors):
"{transcript}"

INTENT HINT: {intent if intent else 'none'}
CATEGORY: {category}
FLAGS: question={has_q}, decision={has_d}, action_item={has_a}, needs_clarification={needs_clar}
TOPICS: {', '.join(topics) if topics else 'none'}

Produce the reply the user should say. Remember: first person, 1–3 sentences, technically grounded, ready to read aloud."""

        try:
            resp = await self.client.chat.completions.create(
                model=self.strong_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    *history_messages,
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.35,
                max_tokens=400,
            )
            raw = resp.choices[0].message.content.strip()

            # Extract just the [RESPONSE] portion to show in the UI
            if "[RESPONSE]" in raw:
                response_text = raw.split("[RESPONSE]", 1)[-1].strip()
            else:
                response_text = raw

            # Map to response_type for UI card coloring
            if needs_clar:
                rtype = "clarifying_question"
            elif has_q:
                rtype = "suggested_reply"
            elif category in ("client_problem", "client_requirement"):
                rtype = "recommendation"
            elif category == "client_concern":
                rtype = "flag"
            elif has_d or has_a:
                rtype = "suggested_reply"
            else:
                rtype = "suggested_reply"

            cdaf_state.add_to_context("assistant", response_text)
            return response_text, rtype, 0.88

        except Exception as exc:
            print(f"[CDAF] Response generation error: {exc}")
            return f"⚠ Response error: {exc}", "error", 0.0