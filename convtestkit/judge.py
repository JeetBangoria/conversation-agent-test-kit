"""A rubric-based judge that scores conversations on four dimensions.

The judge implements the same interface an LLM judge would — ``score()`` takes
a transcript and returns integer scores on a 1-5 scale per dimension — but it
is fully deterministic: each rule below is explicit, so scores can be
reproduced, debugged and validated against reference labels in CI. To use a
real LLM judge instead, wrap it behind the same interface and rerun the
evaluation; the point of the kit is measuring how well *any* judge agrees
with the reference labels.

Dimensions
----------
task_success
    Did the customer get what they came for? Anchored on milestones:
    5 = booking confirmed, 3 = a quote was presented but no booking,
    2 = the agent understood the city but never quoted, 1 = no progress.
politeness
    Courtesy of the agent's language: greeting, warmth, gratitude and a
    closing, minus robotic repetition.
coherence
    Whether agent turns make sense in context: penalises repeating itself
    verbatim and asking for information the customer already gave.
efficiency
    Customer effort: turns taken versus the minimum the reached milestone
    requires.
"""

from __future__ import annotations

import re
from typing import Dict, List

from convtestkit.agent import parse_city, parse_date, parse_nights
from convtestkit.conversation import AGENT, Conversation, Message

DIMENSIONS = ("task_success", "politeness", "coherence", "efficiency")

MIN_SCORE = 1
MAX_SCORE = 5

_GREETING_WORDS = ("hello", "welcome", "hi there")
_WARMTH_WORDS = ("great choice", "wonderful", "i understand", "please")
_CLOSING_WORDS = ("great trip", "stopping by", "thank")

#: Agent questions, mapped to the piece of information they ask for.
_QUESTIONS = (
    ("which city", "city"),
    ("which of these", "city"),
    ("check in", "checkin"),
    ("how many nights", "nights"),
)


def _clamp(score: int) -> int:
    return max(MIN_SCORE, min(MAX_SCORE, score))


def _repeated_lines(agent_messages: List[Message]) -> int:
    """Count adjacent pairs of identical agent lines (robotic repetition)."""
    texts = [m.text.strip() for m in agent_messages]
    return sum(1 for first, second in zip(texts, texts[1:]) if first == second)


def _redundant_questions(convo: Conversation) -> int:
    """Count agent questions about information the customer already gave.

    Replays the transcript, tracking what the customer has successfully
    communicated so far, using the same parsers the agent uses.
    """
    provided = set()
    violations = 0
    for message in convo.messages:
        if message.role == AGENT:
            lower = message.text.lower()
            for phrase, slot in _QUESTIONS:
                if phrase in lower and slot in provided:
                    violations += 1
        else:
            city, _unknown = parse_city(message.text)
            if city:
                provided.add("city")
            if parse_date(message.text):
                provided.add("checkin")
            if parse_nights(message.text) is not None:
                provided.add("nights")
    return violations


class RubricJudge:
    """Scores a conversation transcript against the rubric above."""

    def score(self, convo: Conversation) -> Dict[str, int]:
        agent_msgs = convo.agent_messages()
        customer_msgs = convo.customer_messages()
        if not agent_msgs or not customer_msgs:
            raise ValueError("conversation must contain both agent and customer messages")

        all_agent = " ".join(m.text.lower() for m in agent_msgs)
        booked = "confirmation code" in all_agent
        quoted = any("$" in m.text and "shall i" in m.text.lower() for m in agent_msgs)
        negotiated = "discount" in all_agent
        city_acknowledged = "great choice" in all_agent
        repeats = _repeated_lines(agent_msgs)
        redundant = _redundant_questions(convo)

        return {
            "task_success": self._task_success(booked, quoted, city_acknowledged),
            "politeness": self._politeness(agent_msgs[0].text.lower(), all_agent, repeats),
            "coherence": self._coherence(repeats + redundant),
            "efficiency": self._efficiency(convo, booked, quoted, negotiated),
        }

    @staticmethod
    def _task_success(booked: bool, quoted: bool, city_acknowledged: bool) -> int:
        if booked:
            return 5
        if quoted:
            return 3
        if city_acknowledged:
            return 2
        return 1

    @staticmethod
    def _politeness(opening: str, all_agent: str, repeats: int) -> int:
        score = MAX_SCORE
        if not any(word in opening for word in _GREETING_WORDS):
            score -= 1
        if not any(word in all_agent for word in _CLOSING_WORDS):
            score -= 1
        if not any(word in all_agent for word in _WARMTH_WORDS):
            score -= 1
        if repeats:
            score -= 1  # repeating yourself verbatim reads as robotic
        return _clamp(score)

    @staticmethod
    def _coherence(violations: int) -> int:
        if violations == 0:
            return 5
        if violations == 1:
            return 4
        if violations <= 3:
            return 3
        if violations <= 6:
            return 2
        return 1

    @staticmethod
    def _efficiency(convo: Conversation, booked: bool, quoted: bool, negotiated: bool) -> int:
        # Minimum customer turns for the milestone reached: stating the city,
        # the details, and a decision on the quote.
        expected = 3 if quoted else 1
        if negotiated:
            expected += 1  # a haggling round-trip
        if booked and convo.messages[-1].role != AGENT:
            expected += 1  # a closing thank-you
        over = max(0, convo.customer_turns - expected)
        return _clamp(MAX_SCORE - over)
