"""Simulator tests: determinism, turn structure and termination."""

import pytest

from convtestkit.agent import BookingAgent
from convtestkit.conversation import ABANDONED, BOOKED, INCOMPLETE, OUTCOMES
from convtestkit.personas import make_customer
from convtestkit.simulator import run_batch, simulate


def test_simulation_is_deterministic():
    first = simulate(make_customer("confused", 7), BookingAgent())
    second = simulate(make_customer("confused", 7), BookingAgent())
    assert first == second


def test_roles_alternate_after_the_opening():
    convo = simulate(make_customer("polite", 3), BookingAgent())
    assert convo.messages[0].role == "agent"
    roles = [m.role for m in convo.messages[1:]]
    for left, right in zip(roles, roles[1:]):
        if left == right:
            # Only legal repeat: a closing customer thank-you after the agent.
            assert left == "customer"
    assert convo.messages[-1].role in ("agent", "customer")


def test_polite_customer_books():
    convo = simulate(make_customer("polite", 3), BookingAgent())
    assert convo.outcome == BOOKED
    assert "confirmation code" in convo.messages[-2].text.lower()


def test_impatient_customer_books_fast_when_agent_is_smooth():
    convo = simulate(make_customer("impatient", 3), BookingAgent())
    assert convo.outcome == BOOKED
    assert convo.customer_turns <= 4


def test_confused_customer_takes_more_turns():
    polite = simulate(make_customer("polite", 11), BookingAgent())
    confused = simulate(make_customer("confused", 11), BookingAgent())
    assert confused.customer_turns > polite.customer_turns


def test_max_turns_cap_produces_incomplete():
    class LoopingCustomer:
        name = "loopy"
        seed = 0
        finished = False

        def start(self):
            return "hello?"

        def reply(self, agent_text):
            return "hello?"

    convo = simulate(LoopingCustomer(), BookingAgent(), max_turns=5)
    assert convo.outcome == INCOMPLETE
    assert convo.customer_turns == 5


class _QuickBooker:
    """Books on its second message: details first, then confirmation."""

    name = "quick"
    seed = 0
    finished = False

    def __init__(self):
        self._confirmed = False

    def start(self):
        return "Paris, 2027-03-15, 2 nights"

    def reply(self, agent_text):
        if not self._confirmed:
            self._confirmed = True
            return "Yes, perfect"
        return "Thanks!"


def test_closing_thanks_never_exceeds_the_turn_cap():
    convo = simulate(_QuickBooker(), BookingAgent(), max_turns=2)
    assert convo.outcome == BOOKED
    assert convo.customer_turns == 2  # the thank-you is dropped, not appended


def test_closing_thanks_kept_when_budget_allows():
    convo = simulate(_QuickBooker(), BookingAgent(), max_turns=3)
    assert convo.outcome == BOOKED
    assert convo.customer_turns == 3  # details, confirmation, thank-you


def test_batch_covers_multiple_outcomes():
    conversations = [
        convo
        for persona in ("polite", "impatient", "confused", "budget")
        for convo in run_batch(persona, range(8))
    ]
    outcomes = {convo.outcome for convo in conversations}
    assert BOOKED in outcomes
    assert len(outcomes - {BOOKED}) >= 1  # some conversations do not end in a booking
    assert outcomes <= set(OUTCOMES)


@pytest.mark.parametrize("persona", ["polite", "impatient", "confused", "budget"])
def test_every_transcript_is_well_formed(persona):
    for convo in run_batch(persona, range(6)):
        assert convo.messages, "empty transcript"
        assert all(m.text.strip() for m in convo.messages)
        assert convo.outcome in OUTCOMES
        assert convo.persona == persona
