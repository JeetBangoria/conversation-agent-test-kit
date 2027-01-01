"""Persona behaviour tests: personality must actually change behaviour."""

from datetime import date

from convtestkit.personas import (
    PERSONAS,
    BudgetTraveler,
    ConfusedCustomer,
    Goal,
    ImpatientCustomer,
    PoliteCustomer,
    make_customer,
)

GOAL = Goal(city="paris", checkin=date(2027, 3, 15), nights=3)


def test_all_personas_registered():
    assert sorted(PERSONAS) == ["budget", "confused", "impatient", "polite"]


def test_make_customer_is_deterministic():
    first = make_customer("polite", 42)
    second = make_customer("polite", 42)
    assert first.goal == second.goal
    assert first.start() == second.start()


def test_details_line_dates_parse_and_do_not_depend_on_locale():
    import re

    from convtestkit.agent import parse_date

    long_form = 0
    for seed in range(30):
        customer = make_customer("polite", seed)
        line = customer._details_line()
        assert parse_date(line) == customer.goal.checkin
        if re.search(r"\d+ [A-Z][a-z]+ \d{4}", line):
            long_form += 1
    assert long_form > 0  # the non-ISO wording is exercised


def test_polite_customer_is_courteous_and_completes():
    customer = PoliteCustomer(GOAL, seed=1)
    opening = customer.start()
    assert "please" in opening.lower()
    reply = customer.reply("Great choice — Paris! When would you like to check in, and how many nights?")
    assert "2027-03-15" in reply or "15 march 2027" in reply.lower()
    accept = customer.reply("A 3-night stay in Paris from 2027-03-15 comes to $540 in total. Shall I go ahead and book it?")
    assert "yes" in accept.lower()
    thanks = customer.reply("Wonderful — you're booked! Your confirmation code is SB-ABC123.")
    assert thanks and "thank" in thanks.lower()


def test_impatient_customer_gives_up_when_conversation_drags():
    customer = ImpatientCustomer(GOAL, seed=1)
    assert customer.start() == "Paris."
    clarify = "Sorry, I didn't quite catch that. When would you like to check in?"
    for _ in range(customer.patience):
        assert not customer.finished
        customer.reply(clarify)
    final = customer.reply(clarify)
    assert customer.finished
    assert "forget it" in final.lower()


def test_impatient_customer_skips_thank_you():
    customer = ImpatientCustomer(GOAL, seed=1)
    assert customer.reply("You're booked! Your confirmation code is SB-ABC123.") is None


def test_confused_customer_starts_with_wrong_city_then_recovers():
    customer = ConfusedCustomer(GOAL, seed=1)
    first = customer.start()
    assert "paris" not in first.lower()
    corrected = customer.reply("I'm sorry, but we don't have properties there. We operate in Paris, London, New York, Tokyo and Sydney. Which of these would you like?")
    assert "paris" in corrected.lower()


def test_confused_customer_first_date_is_unparseable():
    customer = ConfusedCustomer(GOAL, seed=1)
    customer.start()
    line = customer.reply("When would you like to check in, and how many nights?")
    assert "2027-03-15" not in line  # vague: no ISO date yet


def test_budget_traveler_haggles_above_budget():
    goal = Goal(city="paris", checkin=date(2027, 3, 15), nights=3, max_budget=400)
    customer = BudgetTraveler(goal, seed=1)
    customer.start()
    reply = customer.reply("A 3-night stay in Paris from 2027-03-15 comes to $540 in total. Shall I go ahead and book it?")
    assert "discount" in reply.lower()
    # Even discounted ($486) is above budget: decline.
    decline = customer.reply("I can offer you a 10% discount, which brings it to $486. Shall I book it?")
    assert "no thanks" in decline.lower()


def test_budget_traveler_accepts_within_budget():
    goal = Goal(city="tokyo", checkin=date(2027, 3, 15), nights=2, max_budget=400)
    customer = BudgetTraveler(goal, seed=1)
    customer.start()
    reply = customer.reply("A 2-night stay in Tokyo from 2027-03-15 comes to $280 in total. Shall I go ahead and book it?")
    assert "book it" in reply.lower()


def test_budget_traveler_accepts_discounted_price_within_budget():
    goal = Goal(city="tokyo", checkin=date(2027, 3, 15), nights=3, max_budget=400)
    customer = BudgetTraveler(goal, seed=1)
    customer.start()
    assert "discount" in customer.reply(
        "A 3-night stay in Tokyo from 2027-03-15 comes to $420 in total. Shall I go ahead and book it?"
    ).lower()
    accept = customer.reply("I can offer you a 10% discount, which brings it to $378. Shall I book it?")
    assert "book it" in accept.lower()
