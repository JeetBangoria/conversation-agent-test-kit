"""StayBooker: a deterministic rule-based hotel booking agent.

This is the sample *system under test* for the kit. It is deliberately simple —
a small slot-filling state machine — so that tests are reproducible and every
behaviour can be traced back to a rule. Real agents (including LLM-backed ones)
can be tested with the same harness by wrapping them behind the same API:
``opening()`` and ``reply(text)``.
"""

from __future__ import annotations

import re
import zlib
from datetime import date, timedelta
from typing import Dict, Optional, Tuple

#: Nightly base rate per city, in USD.
CITIES: Dict[str, int] = {
    "paris": 180,
    "london": 165,
    "new york": 150,
    "tokyo": 140,
    "sydney": 130,
}

#: Friday/Saturday nights cost 20% more.
WEEKEND_SURCHARGE = 1.20

#: One-time discount the agent can offer when a customer pushes back on price.
DISCOUNT_RATE = 0.10

MAX_NIGHTS = 14

_MONTHS = {
    name: number
    for number, name in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
}

_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_MONTH_NAMES = "|".join(_MONTHS)
_DAY_FIRST_DATE = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + _MONTH_NAMES + r")\s+[,\s]*(\d{4})\b")
_MONTH_FIRST_DATE = re.compile(r"\b(" + _MONTH_NAMES + r")\s+(\d{1,2})(?:st|nd|rd|th)?[,\s]+(\d{4})\b")
# Negative or fractional stays are not parseable: the lookbehind keeps the
# regex from matching the digits after a "-" or "." (so "-3 nights" or
# "2.5 nights" yield None and the agent asks again).
_NIGHTS = re.compile(r"(?<![\d.-])(\d{1,2})\s*nights?\b")

_CONFIRM_WORDS = ("yes", "sure", "confirm", "book it", "go ahead", "sounds good", "perfect", "ok", "yep", "yeah")
_DECLINE_WORDS = ("no thanks", "no thank", "cancel", "never mind", "nevermind", "forget it", "not interested")
_PRICE_WORDS = ("expensive", "cheaper", "too much", "budget", "pricey", "afford")
# "discount" is not an objection: customers say it while haggling *and* while
# accepting the offer ("the discount works for me"), so reply() checks it on
# its own instead of treating it as a price complaint.


def _intent_re(phrases) -> "re.Pattern[str]":
    # Word-boundary matching so "ok" does not fire inside "book".
    return re.compile("|".join(r"\b" + re.escape(p) + r"\b" for p in phrases))


_CONFIRM_RE = _intent_re(_CONFIRM_WORDS)
_DECLINE_RE = _intent_re(_DECLINE_WORDS)
_PRICE_RE = _intent_re(_PRICE_WORDS)
_NEGATED_BOOK_RE = re.compile(r"\b(?:don'?t|do not)\s+book\b")
_NO_DISCOUNT_RE = re.compile(r"\bno\s+discount\b")
# ...unless "no discount" describes the quote itself ("if there's no discount",
# "the quote shows no discount") — that is a request, not a waiver.
_DISCOUNT_ABSENCE_RE = re.compile(
    r"(?:there'?s|there\s+is|if|shows?|see|has|includes?|applied)\s+(?:a\s+|any\s+)?no\s+discount\b"
    # "no discount, I'll pass" — but not "I'll skip the coupon", where the verb
    # takes an object and the waiver stands.
    r"|\bno\s+discount\b[^.!?]{0,30}\b(?:pass|walk|cancel|skip)\s*(?:on\s+(?:it|this|that|the\s+(?:booking|stay|reservation)))?\s*[.!?]?\s*$"
)
_NOT_SURE_RE = re.compile(r"\bnot\s+sure\b")
# The only discount ever offered is 10%: any other percentage is a counter-offer.
_COUNTER_OFFER_RE = re.compile(r"\b(?!10\b)\d{1,2}\s*%")
_MONTHISH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\b")
# With a money cue nearby, a 4-digit number is the customer repeating the price.
_MONEY_CUE_RE = re.compile(r"[$£€]|\b(?:total|price|cost|dollars?|usd|pay(?:ing)?)\b")
# Correction words make a 4-digit number a year even next to money talk
# ("I can pay now, but make that 2028").
_CORRECTION_CUE_RE = re.compile(r"\b(?:instead|change|move|switch|actually)\b|\bmake\s+that\b")
_DOLLAR_AMOUNT_RE = re.compile(
    # Bare amounts only follow pay/for — or "at" when a money word follows,
    # since it otherwise collides with clock times ("arrive at 1500-1600").
    r"\$\s?(\d[\d,]*)|\b(?:pay|for)\s+\$?(\d{3,}(?:,\d{3})*)(?:-\$?(\d{3,}(?:,\d{3})*))?(?![\d-])"
    r"|\bat[ \t]+(\d{3,}(?:,\d{3})*)[ \t]+(?:total|dollars?|usd)\b"
)


_REJECTED_AMOUNT_RE = re.compile(
    r"\b(?:not|never)\s+(?:for|paying|pay)\s+\$?(\d[\d,]*)"
    r"(\s+or\s+(more|less)(?:\s+than\s+\$?(\d[\d,]*))?)?"
)


def _operative_amount(text: str) -> Tuple[Optional[int], bool, list]:
    """The amount the customer means to pay: verb-attached (pay/for/at) first,
    else the first currency-signed figure ("$486 instead of $540" = $486).
    Returns (amount, verb_attached, rejections). Amounts the customer rejects
    are stripped before scanning; the named amount is kept as an exact
    rejection and any range ("or more" / "or less than 600") as a directional
    one, so rejecting exactly what the stay costs always blocks booking.
    Verb-attached amounts in an "instead of / rather than" clause describe
    what is being replaced, not the offer."""
    rejected = []
    for m in _REJECTED_AMOUNT_RE.finditer(text):
        first = int(m.group(1).replace(",", ""))
        if m.group(3) and m.group(4):
            rejected.append((first, "exact"))
            rejected.append((int(m.group(4).replace(",", "")), m.group(3)))
        elif m.group(3):
            rejected.append((first, m.group(3)))
        else:
            rejected.append((first, "exact"))
    text = _REJECTED_AMOUNT_RE.sub("", text)
    replaced_from = len(text)
    marker = re.search(r"\b(?:instead\s+of|rather\s+than|as\s+opposed\s+to)\b", text)
    if marker:
        replaced_from = marker.start()
    verbal = []
    signed = []
    for match in _DOLLAR_AMOUNT_RE.finditer(text):
        if match.group(1):
            signed.append(int(match.group(1).replace(",", "")))
        elif match.start() < replaced_from:
            for group in match.groups()[1:]:
                if group:
                    verbal.append(int(group.replace(",", "")))
    if verbal:
        return verbal[0], True, rejected
    return (signed[0] if signed else None), False, rejected


def _bare_years(text: str):
    """Year-shaped numbers that are neither currency-attached nor date fragments."""
    for match in re.finditer(r"\b20\d\d\b", text):
        if match.start() > 0 and text[match.start() - 1] in "$£€":
            continue
        # Only a full ISO date (yyyy-mm-dd) disqualifies a trailing dash; a
        # partial one like "2028-03" is still an incomplete correction.
        if re.match(r"-\d\d-\d\d\b", text[match.end():]):
            continue
        yield match.group(0)

COLLECT = "collect"
QUOTE = "quote"
CONFIRMED = "confirmed"
CLOSED = "closed"


def parse_date(text: str) -> Optional[date]:
    """Parse an ISO date or a '14 March 2027' / 'March 14, 2027' date (year required).

    Returns None when no valid date is present, so the agent can ask again.
    """
    match = _ISO_DATE.search(text)
    if match:
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    else:
        lowered = text.lower()
        match = _DAY_FIRST_DATE.search(lowered) or _MONTH_FIRST_DATE.search(lowered)
        if match is None:
            return None
        if match.re is _DAY_FIRST_DATE:
            day, month_name, year = int(match.group(1)), match.group(2), int(match.group(3))
        else:
            month_name, day, year = match.group(1), int(match.group(2)), int(match.group(3))
        month = _MONTHS[month_name]
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_nights(text: str) -> Optional[int]:
    match = _NIGHTS.search(text.lower())
    if match:
        return int(match.group(1))
    return None


#: Words that commonly follow "in" but are not places.
_IN_STOPWORDS = frozenset(
    list(_MONTHS) + [
        "staying", "mind", "advance", "general", "particular", "total",
        "that", "this", "mid", "the", "town", "city", "morning", "afternoon", "evening",
        "cash",  # "pay in cash" is a payment method, not a destination
    ]
)


def parse_city(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (known_city, unknown_city). Exactly one is set when a city is mentioned.

    With several known cities in one utterance ("London, not Paris"), the
    earliest mention wins. Unknown destinations are only guessed from "in X"
    when X is not an everyday in-word ("in town", "in the morning") — see
    _IN_STOPWORDS.
    """
    lowered = text.lower()
    best: Optional[Tuple[int, str]] = None
    for city in CITIES:
        match = re.search(r"\b" + re.escape(city) + r"\b", lowered)
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), city)
    if best:
        return best[1], None
    for match in re.finditer(r"\bin\s+([a-z]+)", lowered):
        candidate = match.group(1)
        if candidate not in _IN_STOPWORDS and len(candidate) > 2:
            return None, candidate
    return None, None


def quote_total(city: str, checkin: date, nights: int) -> int:
    """Total price in USD, with the weekend surcharge applied per night."""
    rate = CITIES[city]
    total = 0.0
    for i in range(nights):
        night = checkin + timedelta(days=i)
        total += rate * (WEEKEND_SURCHARGE if night.weekday() in (4, 5) else 1.0)
    return int(round(total))


def confirmation_code(city: str, checkin: date, nights: int, total: int) -> str:
    digest = zlib.crc32(f"{city}|{checkin.isoformat()}|{nights}|{total}".encode()) & 0xFFFFFF
    return f"SB-{digest:06X}"


def _title(city: str) -> str:
    return " ".join(part.capitalize() for part in city.split())


class BookingAgent:
    """Slot-filling booking agent. One instance per conversation."""

    def __init__(self) -> None:
        self.state = COLLECT
        self.city: Optional[str] = None
        self.checkin: Optional[date] = None
        self.nights: Optional[int] = None
        self.total: Optional[int] = None
        self.discount_offered = False

    def opening(self) -> str:
        return "Hello, and welcome to StayBooker! Which city are you planning to visit?"

    # -- helpers ---------------------------------------------------------

    def _missing_slots(self) -> Tuple[bool, bool]:
        return (self.checkin is None, self.nights is None)

    def _ask_missing(self) -> str:
        missing_date, missing_nights = self._missing_slots()
        if self.city is None:
            return "Which city are you planning to visit?"
        if missing_date and missing_nights:
            return (
                f"Great choice — {_title(self.city)}! When would you like to check in, "
                "and how many nights will you be staying?"
            )
        if missing_date:
            return "When would you like to check in?"
        return "And how many nights will you be staying?"

    def _quote(self) -> str:
        assert self.city and self.checkin and self.nights
        self.total = quote_total(self.city, self.checkin, self.nights)
        if self.discount_offered:
            self.total = int(round(self.total * (1 - DISCOUNT_RATE)))
        self.state = QUOTE
        return (
            f"A {self.nights}-night stay in {_title(self.city)} from {self.checkin.isoformat()} "
            f"comes to ${self.total} in total. Shall I go ahead and book it?"
        )

    def _discount(self) -> str:
        self.discount_offered = True
        assert self.total is not None
        discounted = int(round(self.total * (1 - DISCOUNT_RATE)))
        self.total = discounted
        return (
            f"I understand. I can offer you a 10% discount, which brings it to ${discounted}. "
            "Shall I book it?"
        )

    def _book(self) -> str:
        assert self.city and self.checkin and self.nights and self.total is not None
        self.state = CONFIRMED
        code = confirmation_code(self.city, self.checkin, self.nights, self.total)
        return (
            f"Wonderful — you're booked! Your confirmation code is {code}. "
            "Thank you for choosing StayBooker, and have a great trip!"
        )

    def _close(self) -> str:
        self.state = CLOSED
        return "No problem at all. Thank you for stopping by StayBooker!"

    # -- main entry point -------------------------------------------------

    def reply(self, text: str) -> str:
        lowered = text.lower()

        # Once the conversation has ended, keep it ended: a farewell is not
        # a new booking request.
        if self.state in (CONFIRMED, CLOSED):
            return "Thank you for stopping by StayBooker — have a great day!"

        # Slot filling comes first: whether the message carries a correction
        # decides how the intent checks below should read it. Parse before
        # applying: a message naming an unsupported city is rejected whole, so
        # the slots never drift away from what the customer was quoted.
        city, unknown_city = parse_city(text)
        if unknown_city:
            return (
                f"I'm sorry, but we don't have properties in {_title(unknown_city)}. "
                "We currently operate in Paris, London, New York, Tokyo and Sydney. "
                "Which of these would you like?"
            )
        before = (self.city, self.checkin, self.nights)
        if city:
            self.city = city
        found_date = parse_date(text)
        if found_date:
            self.checkin = found_date
        invalid_nights = False
        found_nights = parse_nights(text)
        if found_nights is not None:
            if 1 <= found_nights <= MAX_NIGHTS:
                self.nights = found_nights
            else:
                invalid_nights = True
        changed = (self.city, self.checkin, self.nights) != before
        gave_info = bool(city or found_date or found_nights is not None)

        if invalid_nights:
            return f"Sorry, stays must be between 1 and {MAX_NIGHTS} nights. How many nights would you like?"

        if self.state == QUOTE:
            # A correction means the customer is still deciding: answer with
            # the revised quote, never a booking or a close.
            if changed:
                return self._quote()
            if found_date is None and (
                _MONTHISH_RE.search(lowered)
                or _ISO_DATE.search(lowered)  # ISO-shaped but impossible (Feb 30)
                # A bare year keeps the date correction unpinned, unless money
                # cues make clear the number is the quoted price.
                or (
                    any(True for _ in _bare_years(lowered))
                    and (_CORRECTION_CUE_RE.search(lowered) or not _MONEY_CUE_RE.search(lowered))
                )
            ):
                # A date correction we could not parse (no year): confirm
                # nothing until the date is pinned down.
                return (
                    "Happy to move the date — could you give me the full new date, "
                    "including the year?"
                )
            if _DECLINE_RE.search(lowered) or _NEGATED_BOOK_RE.search(lowered):
                return self._close()
            objecting = _PRICE_RE.search(lowered) is not None
            confirming = _CONFIRM_RE.search(lowered) is not None
            is_question = lowered.rstrip().endswith("?")
            if is_question or _NOT_SURE_RE.search(lowered):
                # A question about the quote — or an explicit "not sure" — is
                # not consent.
                confirming = False
            wants_discount = "discount" in lowered
            discount_waived = False
            if _NO_DISCOUNT_RE.search(lowered) and not _DISCOUNT_ABSENCE_RE.search(lowered):
                wants_discount = False
                discount_waived = True
            counter_offer = _COUNTER_OFFER_RE.search(lowered) is not None
            amount, verb_attached, rejected = None, False, []
            if self.total is not None:
                # Naming an amount other than the quoted (or discounted) total
                # is a counter-offer, not acceptance at the quoted price. The
                # undiscounted total is recomputed: self.total already reflects
                # any discount offered.
                undiscounted = quote_total(self.city, self.checkin, self.nights)
                accepted = {undiscounted, int(round(undiscounted * (1 - DISCOUNT_RATE)))}
                amount, verb_attached, rejected = _operative_amount(lowered)
                if amount is not None and amount not in accepted:
                    counter_offer = True
                elif amount is None and any(
                    r == self.total
                    if direction == "exact"
                    else (r <= self.total) if direction == "more" else (self.total <= r)
                    for r, direction in rejected
                ):
                    # "Book it, but not for $540" — the customer ruled out a
                    # price the stay costs, or a range covering it: nothing
                    # was actually accepted.
                    counter_offer = True
            # Price objections take precedence over confirmation: never book
            # someone objecting to the price, counter-offering, or conditioning
            # the booking on a discount not yet offered — in the same breath.
            if confirming and not objecting and not counter_offer and not (wants_discount and not self.discount_offered):
                discounted = int(round(quote_total(self.city, self.checkin, self.nights) * (1 - DISCOUNT_RATE)))
                if self.discount_offered and amount == undiscounted and verb_attached and (
                    discounted in {r for r, _ in rejected} or discount_waived
                ):
                    # The customer means to pay the full price while declining
                    # the discount — explicitly ("not for $486") or by waiving
                    # it ("no discount"): book at the full price. Merely
                    # recounting the quote (no pay/for/at) keeps the discount.
                    self.total = amount
                return self._book()
            if objecting or wants_discount:
                if not self.discount_offered:
                    return self._discount()
                if is_question:
                    # "Can you confirm the discount is applied?" — answer by
                    # re-stating the discounted quote, never by closing.
                    return self._quote()
                return self._close()

        if self.city and self.checkin and self.nights:
            if self.state == QUOTE and not gave_info:
                return (
                    "Sorry, I didn't quite catch that. Would you like me to book the stay, "
                    "or is the price a concern?"
                )
            return self._quote()  # first quote, or a corrected one

        if not gave_info and lowered.strip():
            missing = self._ask_missing()
            return f"Sorry, I didn't quite catch that. {missing}"
        return self._ask_missing()
