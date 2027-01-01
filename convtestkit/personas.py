"""Simulated customers with distinct personalities.

Each persona is a deterministic test double: given the same seed it produces
exactly the same utterances, so conversations are fully reproducible. The
personality shows up in *how* the customer answers (terse vs. chatty, correct
vs. muddled, price-sensitive vs. easygoing) and in how much patience it has
before abandoning the conversation.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, Optional, Type

from convtestkit.agent import CITIES

# Fixed English month names: strftime("%B") would follow the process locale,
# and the agent only parses English, so seeded outcomes must not depend on it.
_EN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


@dataclass(frozen=True)
class Goal:
    """What the customer wants out of the conversation."""

    city: str
    checkin: date
    nights: int
    max_budget: Optional[int] = None  # total-price ceiling in USD


def make_goal(rng: random.Random) -> Goal:
    """A reproducible random travel goal."""
    city = rng.choice(sorted(CITIES))
    checkin = date(2027, 3, 8) + timedelta(days=rng.randint(0, 21))
    nights = rng.randint(2, 5)
    return Goal(city=city, checkin=checkin, nights=nights)


class Customer:
    """Base simulated customer. Subclasses override the utterance builders."""

    name = "customer"
    patience = 10  # agent replies tolerated before giving up

    def __init__(self, goal: Goal, seed: int) -> None:
        self.goal = goal
        self.seed = seed
        self.rng = random.Random(seed)
        self.turns_taken = 0
        self.finished = False

    # -- utterance builders: the personality lives here ------------------

    def _city_line(self) -> str:
        return f"I'd like to stay in {_title(self.goal.city)}, please."

    def _corrected_city_line(self) -> str:
        return self._city_line()

    def _details_line(self) -> str:
        return (
            f"Checking in on {self.goal.checkin.isoformat()} "
            f"and staying {self.goal.nights} nights."
        )

    def _accept_line(self) -> str:
        return "Yes please, go ahead and book it."

    def _haggle_line(self) -> str:
        return "That's a bit over my budget — is there any discount?"

    def _decline_line(self) -> str:
        return "Sorry, that's still too much for me. No thanks."

    def _thanks_line(self) -> Optional[str]:
        return "Thanks for your help!"

    def _give_up_line(self) -> str:
        return "This is taking too long — forget it, I'll book somewhere else."

    # -- conversation logic ----------------------------------------------

    def start(self) -> str:
        return self._city_line()

    def reply(self, agent_text: str) -> Optional[str]:
        lower = agent_text.lower()
        self.turns_taken += 1

        if "confirmation code" in lower:
            return self._thanks_line()
        if self.turns_taken > self.patience:
            self.finished = True
            return self._give_up_line()
        if "don't have properties" in lower:
            return self._corrected_city_line()
        if "shall i" in lower and "$" in lower:
            return self._decide(agent_text)
        if "would you like me to book" in lower:
            return self._accept_line()
        if "between 1 and" in lower:
            return self._details_line()
        if "check in" in lower or "how many nights" in lower:
            return self._details_line()
        if "which city" in lower or "which of these" in lower:
            return self._city_line()
        # Fallback: restate the details, which is usually what is missing.
        return self._details_line()

    def _decide(self, agent_text: str) -> str:
        match = re.search(r"\$(\d+)", agent_text)
        price = int(match.group(1)) if match else 0
        budget = self.goal.max_budget
        if budget is not None and price > budget:
            if "discount" in agent_text.lower():
                return self._decline_line()
            return self._haggle_line()
        return self._accept_line()


class PoliteCustomer(Customer):
    """Cooperative and courteous; answers fully and always says thanks."""

    name = "polite"

    def start(self) -> str:
        return f"Hello! {self._city_line()}"

    def _details_line(self) -> str:
        iso = self.rng.random() < 0.5
        when = (
            self.goal.checkin.isoformat()
            if iso
            else f"{self.goal.checkin.day} {_EN_MONTHS[self.goal.checkin.month - 1]} {self.goal.checkin.year}"
        )
        return (
            f"We'd like to check in on {when} and stay for "
            f"{self.goal.nights} nights, please."
        )

    def _accept_line(self) -> str:
        return "Yes please, that sounds great — go ahead and book it."

    def _thanks_line(self) -> Optional[str]:
        return "Thank you so much for all your help. Have a lovely day!"


class ImpatientCustomer(Customer):
    """Terse and in a hurry; gives up quickly if the conversation drags."""

    name = "impatient"
    patience = 4

    def _city_line(self) -> str:
        return f"{_title(self.goal.city)}."

    def _details_line(self) -> str:
        return f"{self.goal.checkin.isoformat()}, {self.goal.nights} nights."

    def _accept_line(self) -> str:
        return "Yep, book it."

    def _thanks_line(self) -> Optional[str]:
        return None  # hangs up without pleasantries

    def _give_up_line(self) -> str:
        return "Forget it, this is taking forever."


class ConfusedCustomer(Customer):
    """Well-meaning but muddled: wrong city first, unclear dates, tangents.

    Keeps trying for a long time, so when the agent cannot make sense of its
    date formats the conversation only ends at the simulator's turn cap.
    """

    name = "confused"
    patience = 20

    _WRONG_CITIES = ("Boston", "Austin", "Madrid")
    _MUDDLED_DATES = (
        "The {day}th of March, 2027?",
        "{day}/03/2027, I think?",
        "March the {day}th, 2027.",
    )

    def __init__(self, goal: Goal, seed: int) -> None:
        super().__init__(goal, seed)
        self._wrong_city_pending = True
        self._bad_date_pending = True
        self._tangent_pending = self.rng.random() < 0.5
        self._extra_muddle_pending = self.rng.random() < 0.4
        self._very_confused = self.rng.random() < 0.25

    def _city_line(self) -> str:
        if self._wrong_city_pending:
            self._wrong_city_pending = False
            wrong = self.rng.choice(self._WRONG_CITIES)
            return f"Hmm, let me think... somewhere in {wrong}, I think?"
        return f"Oh — sorry, I meant {_title(self.goal.city)}!"

    def _corrected_city_line(self) -> str:
        return self._city_line()

    def _details_line(self) -> str:
        if self._bad_date_pending:
            self._bad_date_pending = False
            return (
                f"Sometime in mid-March? The {self.goal.checkin.day}th I think, "
                f"for {self.goal.nights} nights."
            )
        if self._very_confused:
            # Never manages a format the agent understands.
            template = self.rng.choice(self._MUDDLED_DATES)
            return template.format(day=self.goal.checkin.day)
        if self._extra_muddle_pending:
            self._extra_muddle_pending = False
            return f"The {self.goal.checkin.day}th of March, 2027, for {self.goal.nights} nights."
        if self._tangent_pending:
            self._tangent_pending = False
            return (
                f"Right — {self.goal.checkin.isoformat()}, {self.goal.nights} nights. "
                "Oh, and do the rooms have breakfast included?"
            )
        return (
            f"Right, sorry — that's {self.goal.checkin.isoformat()} "
            f"for {self.goal.nights} nights."
        )

    def _accept_line(self) -> str:
        return "Oh wonderful, yes — confirm it please."

    def _thanks_line(self) -> Optional[str]:
        return "Thanks! Sorry again for the confusion."


class BudgetTraveler(Customer):
    """Price-sensitive: haggles once, and walks away if it stays too expensive."""

    name = "budget"

    def __init__(self, goal: Goal, seed: int) -> None:
        if goal.max_budget is None:
            goal = Goal(goal.city, goal.checkin, goal.nights, max_budget=400)
        super().__init__(goal, seed)

    def _city_line(self) -> str:
        return (
            f"I'm watching my spending — what do you have in {_title(self.goal.city)}?"
        )

    def _accept_line(self) -> str:
        return "That works for me. Sure, go ahead and book it."

    def _thanks_line(self) -> Optional[str]:
        return "Great, thanks a lot!"


PERSONAS: Dict[str, Type[Customer]] = {
    persona.name: persona
    for persona in (PoliteCustomer, ImpatientCustomer, ConfusedCustomer, BudgetTraveler)
}


def make_customer(persona: str, seed: int) -> Customer:
    """Build a persona instance with a reproducible random goal."""
    if persona not in PERSONAS:
        raise ValueError(f"unknown persona {persona!r}; choose from {sorted(PERSONAS)}")
    rng = random.Random(seed)
    goal = make_goal(rng)
    if persona == BudgetTraveler.name:
        goal = Goal(goal.city, goal.checkin, goal.nights, max_budget=rng.choice([300, 400, 500]))
    return PERSONAS[persona](goal, seed)


def _title(city: str) -> str:
    return " ".join(part.capitalize() for part in city.split())
