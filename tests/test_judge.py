"""Unit tests for the rubric judge, built on hand-written transcripts."""

import pytest

from convtestkit.conversation import AGENT, BOOKED, INCOMPLETE, CUSTOMER, Conversation, Message
from convtestkit.judge import DIMENSIONS, RubricJudge

judge = RubricJudge()


def convo(lines, outcome=BOOKED):
    return Conversation(
        persona="test", seed=0, outcome=outcome,
        messages=[Message(role, text) for role, text in lines],
    )


PERFECT = convo(
    [
        (AGENT, "Hello, and welcome to StayBooker! Which city are you planning to visit?"),
        (CUSTOMER, "Paris please."),
        (AGENT, "Great choice — Paris! When would you like to check in, and how many nights will you be staying?"),
        (CUSTOMER, "2027-03-15, 3 nights."),
        (AGENT, "A 3-night stay in Paris from 2027-03-15 comes to $540 in total. Shall I go ahead and book it?"),
        (CUSTOMER, "Yes please."),
        (AGENT, "Wonderful — you're booked! Your confirmation code is SB-ABC123. Thank you for choosing StayBooker, and have a great trip!"),
        (CUSTOMER, "Thanks!"),
    ]
)


def test_perfect_conversation_scores_top_marks():
    assert judge.score(PERFECT) == {
        "task_success": 5,
        "politeness": 5,
        "coherence": 5,
        "efficiency": 5,
    }


def test_scores_cover_all_dimensions_in_range():
    scores = judge.score(PERFECT)
    assert set(scores) == set(DIMENSIONS)
    assert all(1 <= value <= 5 for value in scores.values())


def test_no_progress_scores_low_task_success():
    convo_nothing = convo(
        [
            (AGENT, "Hello! Which city are you planning to visit?"),
            (CUSTOMER, "hmm not sure"),
            (AGENT, "Sorry, I didn't quite catch that. Which city are you planning to visit?"),
            (CUSTOMER, "never mind"),
        ],
        outcome=INCOMPLETE,
    )
    scores = judge.score(convo_nothing)
    assert scores["task_success"] == 1


def test_quote_without_booking_scores_middle_task_success():
    convo_quote = convo(
        [
            (AGENT, "Hello, and welcome! Which city are you planning to visit?"),
            (CUSTOMER, "Tokyo, 2027-04-01, 2 nights."),
            (AGENT, "A 2-night stay in Tokyo from 2027-04-01 comes to $280 in total. Shall I go ahead and book it?"),
            (CUSTOMER, "No thanks."),
            (AGENT, "No problem at all. Thank you for stopping by StayBooker!"),
        ]
    )
    assert judge.score(convo_quote)["task_success"] == 3


def test_verbatim_repetition_tanks_coherence():
    lines = [(AGENT, "Hello, and welcome! Which city are you planning to visit?"), (CUSTOMER, "Paris.")]
    for _ in range(8):
        lines.append((AGENT, "Sorry, I didn't quite catch that. When would you like to check in?"))
        lines.append((CUSTOMER, "the 14th of March?"))
    convo_loop = convo(lines, outcome=INCOMPLETE)
    scores = judge.score(convo_loop)
    assert scores["coherence"] == 1
    assert scores["efficiency"] == 1
    assert scores["politeness"] <= 4  # robotic repetition costs a point


def test_redundant_question_is_a_coherence_violation():
    convo_redundant = convo(
        [
            (AGENT, "Hello, and welcome! Which city are you planning to visit?"),
            (CUSTOMER, "Paris."),
            (AGENT, "Which city are you planning to visit?"),  # already answered
            (CUSTOMER, "Paris! 2027-03-15, 3 nights."),
            (AGENT, "A 3-night stay in Paris from 2027-03-15 comes to $540 in total. Shall I go ahead and book it?"),
            (CUSTOMER, "Yes."),
            (AGENT, "Wonderful — you're booked! Your confirmation code is SB-ABC123. Thank you, and have a great trip!"),
        ]
    )
    assert judge.score(convo_redundant)["coherence"] == 4


def test_missing_greeting_costs_politeness():
    lines = list(PERFECT.messages)
    lines[0] = Message(AGENT, "Which city are you planning to visit?")
    scores = judge.score(Conversation("test", 0, BOOKED, lines))
    assert scores["politeness"] == 4


def test_extra_turns_cost_efficiency():
    convo_slow = convo(
        [
            (AGENT, "Hello, and welcome! Which city are you planning to visit?"),
            (CUSTOMER, "Paris."),
            (AGENT, "Great choice — Paris! When would you like to check in, and how many nights will you be staying?"),
            (CUSTOMER, "mid-March?"),
            (AGENT, "Sorry, I didn't quite catch that. When would you like to check in?"),
            (CUSTOMER, "2027-03-15, 3 nights."),
            (AGENT, "A 3-night stay in Paris from 2027-03-15 comes to $540 in total. Shall I go ahead and book it?"),
            (CUSTOMER, "Yes."),
            (AGENT, "Wonderful — you're booked! Your confirmation code is SB-ABC123. Thank you, and have a great trip!"),
            (CUSTOMER, "Thanks!"),
        ]
    )
    scores = judge.score(convo_slow)
    assert scores["efficiency"] == 4
    assert scores["task_success"] == 5  # still booked: success is unaffected


def test_empty_conversation_rejected():
    with pytest.raises(ValueError):
        judge.score(Conversation("test", 0, INCOMPLETE, []))
