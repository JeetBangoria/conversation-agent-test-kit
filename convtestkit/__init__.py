"""convtestkit: a pytest harness for conversational agents.

Simulated customers with distinct personalities carry out booking
conversations with a sample agent, and a rubric-based judge's scores are
validated against reference labels.
"""

from convtestkit.conversation import (
    ABANDONED,
    AGENT,
    BOOKED,
    CUSTOMER,
    INCOMPLETE,
    Conversation,
    Message,
)

__all__ = [
    "ABANDONED",
    "AGENT",
    "BOOKED",
    "CUSTOMER",
    "INCOMPLETE",
    "Conversation",
    "Message",
]

__version__ = "0.1.0"
