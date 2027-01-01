"""Core data model for a simulated conversation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

AGENT = "agent"
CUSTOMER = "customer"

# How a conversation can end.
BOOKED = "booked"  # the agent confirmed a booking
ABANDONED = "abandoned"  # the customer gave up or declined before booking
INCOMPLETE = "incomplete"  # the turn limit cut the conversation off

OUTCOMES = (BOOKED, ABANDONED, INCOMPLETE)


@dataclass(frozen=True)
class Message:
    """One utterance in a conversation."""

    role: str  # AGENT or CUSTOMER
    text: str


@dataclass
class Conversation:
    """A full transcript plus the metadata needed to reproduce it."""

    persona: str
    seed: int
    outcome: str
    messages: List[Message] = field(default_factory=list)

    def agent_messages(self) -> List[Message]:
        return [m for m in self.messages if m.role == AGENT]

    def customer_messages(self) -> List[Message]:
        return [m for m in self.messages if m.role == CUSTOMER]

    @property
    def customer_turns(self) -> int:
        return len(self.customer_messages())

    def transcript(self) -> str:
        return "\n".join(f"{m.role}: {m.text}" for m in self.messages)

    def to_dict(self) -> Dict[str, object]:
        return {
            "persona": self.persona,
            "seed": self.seed,
            "outcome": self.outcome,
            "messages": [{"role": m.role, "text": m.text} for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Conversation":
        return cls(
            persona=str(data["persona"]),
            seed=int(data["seed"]),
            outcome=str(data["outcome"]),
            messages=[Message(role=str(m["role"]), text=str(m["text"])) for m in data["messages"]],  # type: ignore[index]
        )
