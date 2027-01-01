"""Runs deterministic conversations between a simulated customer and an agent."""

from __future__ import annotations

from typing import Optional

from convtestkit.agent import CLOSED, CONFIRMED, BookingAgent
from convtestkit.conversation import (
    ABANDONED,
    AGENT,
    BOOKED,
    CUSTOMER,
    INCOMPLETE,
    Conversation,
    Message,
)
from convtestkit.personas import Customer, make_customer

DEFAULT_MAX_TURNS = 16


def simulate(
    customer: Customer,
    agent: BookingAgent,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> Conversation:
    """Play out one conversation.

    The agent speaks first (its greeting), then customer and agent alternate
    until the booking is confirmed, either side walks away, or ``max_turns``
    customer messages have been exhausted.
    """
    messages = [Message(AGENT, agent.opening())]
    text: Optional[str] = customer.start()

    for turn in range(max_turns):
        assert text is not None
        messages.append(Message(CUSTOMER, text))
        if customer.finished:
            return _end(customer, ABANDONED, messages)

        answer = agent.reply(text)
        messages.append(Message(AGENT, answer))

        if agent.state == CONFIRMED:
            closing = customer.reply(answer)
            # The thank-you is a customer message too: only add it when the
            # turn budget has room, so transcripts never exceed max_turns.
            if closing and turn + 2 <= max_turns:
                messages.append(Message(CUSTOMER, closing))
            return _end(customer, BOOKED, messages)
        if agent.state == CLOSED:
            return _end(customer, ABANDONED, messages)

        text = customer.reply(answer)
        if text is None:
            return _end(customer, ABANDONED, messages)

    return _end(customer, INCOMPLETE, messages)


def _end(customer: Customer, outcome: str, messages) -> Conversation:
    return Conversation(
        persona=customer.name,
        seed=customer.seed,
        outcome=outcome,
        messages=messages,
    )


def run_batch(persona: str, seeds, max_turns: int = DEFAULT_MAX_TURNS):
    """Convenience helper: simulate one persona across many seeds."""
    conversations = []
    for seed in seeds:
        customer = make_customer(persona, seed)
        conversations.append(simulate(customer, BookingAgent(), max_turns=max_turns))
    return conversations
