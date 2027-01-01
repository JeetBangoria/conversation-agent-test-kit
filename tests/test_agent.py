"""Unit tests for the StayBooker booking agent (the sample system under test)."""

from datetime import date

from convtestkit.agent import (
    CLOSED,
    CONFIRMED,
    COLLECT,
    QUOTE,
    BookingAgent,
    confirmation_code,
    parse_city,
    parse_date,
    parse_nights,
    quote_total,
)


def test_parse_date_iso():
    assert parse_date("I arrive 2027-03-14 please") == date(2027, 3, 14)


def test_parse_date_long_forms():
    assert parse_date("14 March 2027") == date(2027, 3, 14)
    assert parse_date("March 14, 2027") == date(2027, 3, 14)
    assert parse_date("checking in on 2nd april 2027") == date(2027, 4, 2)


def test_parse_date_rejects_invalid_or_ambiguous():
    assert parse_date("2027-13-40") is None
    assert parse_date("14/03/2027") is None
    assert parse_date("next Friday") is None
    assert parse_date("March 14") is None  # no year: agent must ask again


def test_parse_nights():
    assert parse_nights("3 nights") == 3
    assert parse_nights("staying 1 night") == 1
    assert parse_nights("a week") is None


def test_parse_nights_rejects_negative_and_fractional():
    assert parse_nights("-3 nights") is None
    assert parse_nights("2.5 nights") is None


def test_parse_city_known_and_unknown():
    assert parse_city("I'd like to stay in Paris") == ("paris", None)
    assert parse_city("New York please") == ("new york", None)
    assert parse_city("somewhere in Boston please") == (None, "boston")
    assert parse_city("not sure yet") == (None, None)


def test_parse_city_ignores_everyday_in_phrases():
    # "in town" / "in the morning" are not places; unknown cities are detected
    # however they are capitalized.
    assert parse_city("Yes, I'll be in town then") == (None, None)
    assert parse_city("make it 5 nights in boston") == (None, "boston")
    assert parse_city("In Boston, make it 5 nights") == (None, "boston")


def test_quote_total_weekday_and_weekend_nights():
    # 2027-03-15 is a Monday: 3 weekday nights in Paris at $180.
    assert quote_total("paris", date(2027, 3, 15), 3) == 540
    # 2027-03-12 is a Friday: Fri + Sat nights carry the 20% surcharge.
    assert quote_total("paris", date(2027, 3, 12), 2) == round(180 * 1.2 + 180 * 1.2)
    # Tokyo is cheaper; Sunday is not a weekend night.
    assert quote_total("tokyo", date(2027, 3, 14), 1) == 140


def run_script(agent: BookingAgent, lines):
    return [agent.reply(line) for line in lines]


def test_happy_path_booking():
    agent = BookingAgent()
    assert "welcome" in agent.opening().lower()
    replies = run_script(
        agent,
        [
            "I'd like to stay in Paris",
            "Checking in 2027-03-15 for 3 nights",
            "Yes, please book it",
        ],
    )
    assert "paris" in replies[0].lower() and "check in" in replies[0].lower()
    assert "$540" in replies[1]
    assert agent.state == CONFIRMED
    assert "confirmation code" in replies[2].lower()


def test_confirmation_code_is_deterministic():
    assert confirmation_code("paris", date(2027, 3, 15), 3, 540) == confirmation_code(
        "paris", date(2027, 3, 15), 3, 540
    )
    assert confirmation_code("paris", date(2027, 3, 15), 3, 540) != confirmation_code(
        "london", date(2027, 3, 15), 3, 540
    )


def test_slots_can_arrive_piecemeal_or_all_at_once():
    agent = BookingAgent()
    agent.reply("Paris please")
    reply = agent.reply("2 nights")
    assert "check in" in reply.lower()

    agent2 = BookingAgent()
    reply2 = agent2.reply("Tokyo, arriving 2027-04-01, staying 4 nights")
    assert "$" in reply2  # straight to a quote
    assert agent2.state == QUOTE


def test_unknown_city_gets_a_helpful_correction():
    agent = BookingAgent()
    reply = agent.reply("Do you have anything in Boston?")
    assert "boston" in reply.lower()
    assert "paris" in reply.lower()  # lists the cities it does serve
    assert agent.state == COLLECT
    # Customer recovers with a supported city.
    reply2 = agent.reply("Oh — London then")
    assert "london" in reply2.lower()


def test_malformed_date_triggers_clarification_then_recovers():
    agent = BookingAgent()
    agent.reply("Sydney, 5 nights")
    reply = agent.reply("the 14th of March, you know?")
    assert "didn't quite catch" in reply.lower() or "sorry" in reply.lower()
    reply2 = agent.reply("Sorry — I mean 2027-03-14")
    assert "$" in reply2
    assert agent.state == QUOTE


def test_discount_flow():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Hmm, that's a bit expensive. Any discount?")
    discounted = round(540 * 0.9)
    assert f"${discounted}" in reply
    reply2 = agent.reply("OK sure, book it")
    assert agent.state == CONFIRMED
    assert "confirmation code" in reply2.lower()


def test_decline_closes_politely():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("No thanks, I've changed my mind")
    assert agent.state == CLOSED
    assert "thank you" in reply.lower()


def test_price_pushback_after_discount_closes():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Too expensive!")
    reply = agent.reply("Still too much for my budget")
    assert agent.state == CLOSED


def test_nights_out_of_range_is_rejected():
    agent = BookingAgent()
    agent.reply("London please")
    reply = agent.reply("I'll stay 30 nights from 2027-05-01")
    assert "between 1 and 14" in reply
    assert agent.nights is None


def test_negated_booking_request_closes_instead_of_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Don't book it")
    assert agent.state == CLOSED
    assert "confirmation code" not in reply.lower()


def test_price_objection_inside_confirmation_gets_discount_not_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("OK, but that's too expensive")
    assert agent.state == QUOTE  # not booked
    assert "discount" in reply.lower()
    assert "confirmation code" not in reply.lower()


def test_followup_after_booking_keeps_final_state():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes please, book it")
    assert agent.state == CONFIRMED
    reply = agent.reply("Thanks so much!")
    assert agent.state == CONFIRMED
    assert "$" not in reply  # no fresh quote


def test_followup_after_decline_keeps_final_state():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("No thanks")
    assert agent.state == CLOSED
    reply = agent.reply("Have a good one")
    assert agent.state == CLOSED
    assert "$" not in reply


def test_customer_can_correct_details_before_deciding():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540 quote
    reply = agent.reply("Actually, make it 5 nights please")
    assert "$936" in reply  # 4 weekday nights at $180 + one Friday at $216
    assert agent.state == QUOTE
    reply2 = agent.reply("And London, not Paris")
    assert "$858" in reply2  # same nights at London's $165 rate
    final = agent.reply("Yes, perfect")
    assert agent.state == CONFIRMED
    assert "confirmation code" in final.lower()


def test_discount_acceptance_books_instead_of_closing():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # triggers the discount offer
    reply = agent.reply("Yes, the discount works for me")
    assert agent.state == CONFIRMED
    assert "confirmation code" in reply.lower()


def test_negated_booking_with_correction_requotes():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Don't book yet, make it 5 nights")
    assert agent.state == QUOTE
    assert "$936" in reply  # revised quote, not a close


def test_restatement_after_invalid_correction_requotes():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("make it London instead, 20 nights")  # rejected: over the cap
    reply = agent.reply("sorry, 3 nights")
    assert "London" in reply and "$495" in reply  # 3 weekday nights at $165


def test_unsupported_city_in_a_correction_is_flagged():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("actually make it 4 nights in Boston")
    assert "don't have properties in Boston" in reply
    assert agent.city == "paris"  # unchanged


def test_unsupported_city_correction_leaves_slots_untouched():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("make it 5 nights in Boston")
    assert agent.nights == 3  # the failed correction is rejected whole
    reply = agent.reply("yes book it")
    assert agent.state == CONFIRMED
    assert agent.total == 540  # the price the customer actually heard


def test_decision_repeating_quoted_details_is_acted_on():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes — 3 nights in Paris sounds good")
    assert agent.state == CONFIRMED
    assert "confirmation code" in reply.lower()


def test_conditional_discount_request_is_not_a_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("OK, but only with a discount")
    assert agent.state == QUOTE
    assert "discount" in reply.lower()  # offered, not booked at full price


def test_questions_and_uncertainty_are_not_consent():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Can you confirm it's 3 nights in Paris?")
    assert agent.state == QUOTE  # answered with the quote again, not booked
    agent2 = BookingAgent()
    agent2.reply("Paris, 2027-03-15, 3 nights")
    reply2 = agent2.reply("I'm not sure about 3 nights in Paris")
    assert agent2.state == QUOTE
    assert "confirmation code" not in reply2.lower()


def test_unparseable_date_correction_blocks_confirmation():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, Paris works, but can we check in on March 18 instead?")
    assert agent.state == QUOTE
    assert "year" in reply.lower()  # asked to pin down the date
    assert agent.checkin.isoformat() == "2027-03-15"  # unchanged


def test_counter_offer_is_not_acceptance():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # 10% offered
    reply = agent.reply("OK, but only with a 20% discount")
    assert agent.state == CLOSED  # negotiation the agent cannot meet ends politely
    agent2 = BookingAgent()
    agent2.reply("Paris, 2027-03-15, 3 nights")
    reply2 = agent2.reply("Yes, book it at the quoted price, no discount needed")
    assert agent2.state == CONFIRMED  # declining a discount is just a yes


def test_discount_condition_is_not_a_waiver():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, but if there's no discount, I'll pass")
    assert agent.state == QUOTE
    assert "discount" in reply.lower()  # offered, not booked at full price


def test_discount_question_after_offer_restates_quote():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # 10% offered -> $486
    reply = agent.reply("Can you confirm the discount is applied?")
    assert agent.state == QUOTE
    assert "$486" in reply  # re-quoted with the discount, not closed


def test_year_only_reply_does_not_book_old_date():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("can we check in on March 18 instead?")  # missing year: pinned down
    reply = agent.reply("yes, 2027")
    assert agent.state == QUOTE
    assert agent.checkin.isoformat() == "2027-03-15"  # unchanged, still unpinned


def test_later_in_phrases_do_not_hide_a_city():
    assert parse_city("yes, in the morning works — actually make it in boston") == (None, "boston")


def test_prices_are_not_years():
    agent = BookingAgent()
    agent.reply("Sydney, 2027-03-01, 14 nights")  # quoted total is a 4-digit number
    agent.reply(f"yes, book it at ${agent.total}")
    assert agent.state == CONFIRMED
    agent2 = BookingAgent()
    agent2.reply("Sydney, 2027-03-01, 14 nights")
    agent2.reply(f"yes, the {agent2.total} total is fine")
    assert agent2.state == CONFIRMED


def test_discount_absence_in_the_quote_is_a_request():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("yes, but the quote shows no discount - apply it please")
    assert agent.state == QUOTE
    assert "discount" in reply.lower()  # offered, not booked at full price


def test_with_no_discount_is_a_waiver_not_a_request():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes, book it with no discount")
    assert agent.state == CONFIRMED
    assert agent.total == 540


def test_year_correction_wins_even_when_it_matches_the_total():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")  # quoted total happens to be $2040
    assert agent.total == 2040
    reply = agent.reply("Yes, but in 2040 instead")
    assert agent.state == QUOTE
    assert "year" in reply.lower()  # pinned down, not booked with old dates


def test_payment_amount_matching_the_quote_confirms():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")
    agent.reply("I can pay 2040. Go ahead and book it.")
    assert agent.state == CONFIRMED


def test_naming_a_lower_price_is_a_counter_offer():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Yes, book it for $2000")
    assert agent.state != CONFIRMED  # never books above what the customer accepted


def test_discount_condition_with_consequence_is_not_a_waiver():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, but with no discount, I'll have to pass")
    assert agent.state == QUOTE
    assert "discount" in reply.lower()  # offered, not booked at full price


def test_skipping_a_coupon_is_a_plain_waiver():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Book it with no discount; I'll skip the coupon")
    assert agent.state == CONFIRMED
    assert agent.total == 540


def test_comma_formatted_amount_acceptance_books():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")  # $2040
    agent.reply("Yes, book it at $2,040")
    assert agent.state == CONFIRMED


def test_payment_limit_below_the_quote_blocks_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Yes, I can pay 200")  # bare amount, no currency sign
    assert agent.state != CONFIRMED


def test_year_correction_alongside_payment_talk_still_pins_down():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")
    reply = agent.reply("Yes, I can pay now, but make that 2028")
    assert agent.state == QUOTE
    assert "year" in reply.lower()


def test_pass_on_the_booking_is_still_a_condition():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, but no discount, I'll pass on the booking")
    assert agent.state == QUOTE
    assert "discount" in reply.lower()


def test_repeating_the_quoted_date_does_not_block_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes, book it for 2027-03-15")
    assert agent.state == CONFIRMED


def test_correction_word_with_currency_amount_still_books():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")  # $2040
    agent.reply("Actually, yes, book it at $2040")
    assert agent.state == CONFIRMED


def test_discount_acceptance_naming_both_prices_books():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Yes, book it for $486 instead of $540")
    assert agent.state == CONFIRMED


def test_lower_price_instead_of_quote_is_a_counter_offer():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Book it for $450 instead of $540")
    assert agent.state != CONFIRMED


def test_price_range_below_quote_is_a_counter_offer():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Book it for 450-500")
    assert agent.state != CONFIRMED


def test_price_repeat_with_year_correction_still_pins_down():
    agent = BookingAgent()
    agent.reply("New York, 2027-05-01, 13 nights")  # $2040
    reply = agent.reply("Yes, the $2040 price works, but make that 2028")
    assert agent.state == QUOTE
    assert "year" in reply.lower()


def test_impossible_iso_date_correction_blocks_confirmation():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, I can pay now — just move it to 2027-02-30")
    assert agent.state == QUOTE
    assert "date" in reply.lower()


def test_partial_date_correction_blocks_confirmation():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    reply = agent.reply("Yes, move it to 2028-03")
    assert agent.state == QUOTE
    assert "date" in reply.lower()  # day still missing


def test_arrival_time_window_is_not_a_price():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes, book it. I'll arrive at 1500-1600")
    assert agent.state == CONFIRMED


def test_at_amount_with_money_word_is_a_counter_offer():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes, book it at 450 total")  # quote is $540
    assert agent.state != CONFIRMED


def test_verb_attached_amount_wins_over_a_repeated_quote():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Yes, the quote is $540. Book it for 450")
    assert agent.state != CONFIRMED  # 450 is the operative counter-offer


def test_rejected_price_never_counts_as_acceptance():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Book it for $486, not for 540")
    assert agent.state == CONFIRMED  # the accepted discounted price governs
    agent2 = BookingAgent()
    agent2.reply("Paris, 2027-03-15, 3 nights")
    agent2.reply("Yes, book it for $540, not for 500")  # accepts the full quote
    assert agent2.state == CONFIRMED


def test_price_limit_alone_blocks_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Book it, but not for $500 or more")
    assert agent.state != CONFIRMED  # the limit covers the quote; nothing accepted


def test_insisting_on_the_full_price_books_at_the_full_price():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Book it for $540, not for $486")
    assert agent.state == CONFIRMED
    assert agent.total == 540  # the discount was explicitly declined


def test_rejecting_the_superseded_full_price_still_books_the_discount():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Yes, the discount works, not for $540")
    assert agent.state == CONFIRMED  # rejecting the old price is not a counter-offer
    assert agent.total == 486


def test_repeating_the_old_quote_does_not_cancel_the_discount():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Great — was $540, now $486. Book it")
    assert agent.state == CONFIRMED
    assert agent.total == 486  # recounting the quote is not declining the discount


def test_waiving_the_discount_at_the_full_price_books_full():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Book it for $540, no discount")
    assert agent.state == CONFIRMED
    assert agent.total == 540  # the waiver plus the full price declines the discount


def test_rejected_ceiling_below_the_quote_blocks_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Book it, but not for $500 or less")
    assert agent.state != CONFIRMED  # $486 falls inside the rejected range


def test_recounting_the_quote_with_a_waiver_keeps_the_discount():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("The original was $540 — no discount code needed, book it")
    assert agent.state == CONFIRMED
    assert agent.total == 486  # recounting (no pay/for/at) is not choosing the full price


def test_second_bound_of_a_rejected_range_governs():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Book it, but not for $500 or less than 600 dollars")
    assert agent.state != CONFIRMED  # prices below 600 were ruled out


def test_amount_after_instead_of_is_not_the_offer():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("That's too expensive")  # discounted to $486
    agent.reply("Book it at $450 instead of the quote for $540")
    assert agent.state != CONFIRMED  # $450 is the counter-offer, not acceptance


def test_rejecting_the_exact_quote_price_blocks_booking():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")  # $540
    agent.reply("Book it, but not for $540 or less than $500")
    assert agent.state != CONFIRMED  # $540 was ruled out explicitly


def test_arrival_time_before_total_on_next_line_is_not_a_price():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("Yes, book it. I arrive at 1500\nTotal is fine")
    assert agent.state == CONFIRMED


def test_pay_in_cash_is_not_a_destination():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("yes! i'll check in at 3 and pay in cash")
    assert agent.state == CONFIRMED


def test_bare_discount_waiver_books_at_full_price():
    agent = BookingAgent()
    agent.reply("Paris, 2027-03-15, 3 nights")
    agent.reply("No discount, thanks. Go ahead and book it.")
    assert agent.state == CONFIRMED
    assert agent.total == 540  # full price, no discount invented


def test_agent_never_echoes_customer_text_verbatim():
    agent = BookingAgent()
    lines = ["Paris", "2027-03-15, 3 nights", "yes"]
    for line in lines:
        reply = agent.reply(line)
        assert reply.strip() != line.strip()
