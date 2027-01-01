# conversation-agent-test-kit

A pytest harness for testing conversational agents. Simulated customers with
different personalities carry out booking conversations with a sample agent,
and a deterministic rule-based judge's scores are validated against reference
labels — so you know whether the judge is worth trusting before you point it
at real traffic.

## Why this exists

"LLM-as-a-judge" is the standard way to evaluate chatbots at scale, but an
unvalidated judge is just noise: if it scores polite-but-useless loops as
success, every downstream quality gate is meaningless. The disciplined approach
is the one used for human annotators: before trusting the judge, measure its
**agreement with reference labels** on a small calibration set. This kit closes
that loop end to end:

1. **Simulate** conversations between personality-driven customers and an agent.
2. **Score** the transcripts with a judge on a fixed rubric.
3. **Validate** the judge against reference labels with standard agreement metrics.

Everything is deterministic — seeded randomness, no network calls, no wall-clock
dependence — so `pytest` gives the same results on every run.

## How it fits together

```
┌─────────────┐   utterance   ┌───────────┐
│   persona   │ ◄───────────► │  booking  │      system under test
│ (customer)  │               │   agent   │
└──────┬──────┘               └───────────┘
       │  transcript (seeded, reproducible)
       ▼
┌─────────────┐    scores     ┌──────────────┐
│ rubric judge│ ────────────► │  agreement   │   exact / within-one / MAE /
└─────────────┘               │   metrics    │   Spearman / weighted kappa
                              └──────▲───────┘
                                     │
                              reference labels (bundled dataset)
```

| Module | Role |
| --- | --- |
| `convtestkit/conversation.py` | `Message` / `Conversation` transcript model |
| `convtestkit/agent.py` | StayBooker, a rule-based hotel booking agent — the sample system under test |
| `convtestkit/personas.py` | Simulated customers: `polite`, `impatient`, `confused`, `budget` |
| `convtestkit/simulator.py` | The seeded turn-taking loop |
| `convtestkit/judge.py` | Rubric judge scoring four dimensions on a 1–5 scale |
| `convtestkit/metrics.py` | Agreement metrics in pure Python (no numpy/scipy) |
| `convtestkit/evaluate.py` | The judge-vs-reference report (`python -m convtestkit.evaluate`) |
| `convtestkit/data/labeled_conversations.json` | 16 transcripts with reference labels |

## Quickstart

```bash
python -m pip install -e ".[dev]"
python -m pytest                    # 124 tests
python -m convtestkit.evaluate      # judge-vs-reference report
python -m convtestkit.evaluate -v   # adds per-conversation scores
```

The only dependency is pytest. Python 3.9+.

## A sample conversation

The `impatient` persona in three turns — terse, no pleasantries:

```
agent:    Hello, and welcome to StayBooker! Which city are you planning to visit?
customer: Sydney.
agent:    Great choice — Sydney! When would you like to check in, and how many nights
          will you be staying?
customer: 2027-03-21, 2 nights.
agent:    A 2-night stay in Sydney from 2027-03-21 comes to $260 in total.
          Shall I go ahead and book it?
customer: Yep, book it.
agent:    Wonderful — you're booked! Your confirmation code is SB-A5E9B2.
          Thank you for choosing StayBooker, and have a great trip!
```

The personas behave genuinely differently: the `confused` customer names the
wrong city first and mangles date formats (sometimes never recovering — the
conversation hits the turn cap while the agent robotically repeats itself),
the `budget` traveller haggles once and walks if the discounted price is still
too high, and the `impatient` customer abandons any conversation that drags.

## The judge's rubric

Each dimension is scored 1–5 with explicit rules (see `judge.py` for the exact
anchors):

- **task_success** — did the customer get what they came for? Milestone-based:
  5 = booking confirmed, 3 = quote presented but no booking, 1 = no progress.
- **politeness** — courtesy of the agent's language: greeting, warmth,
  gratitude, closing; robotic repetition costs a point.
- **coherence** — penalises repeating itself verbatim and asking for
  information the customer already gave.
- **efficiency** — customer effort: turns taken vs. the minimum the reached
  milestone requires.

## Judge vs. reference labels

`python -m convtestkit.evaluate` scores the 16 labeled transcripts and
reports agreement. Current results:

```
dimension       exact  within-1    MAE  spearman  kappa
-------------------------------------------------------
task_success     0.88      1.00   0.12      1.00   0.96
politeness       0.75      1.00   0.25      0.64   0.60
coherence        0.94      0.94   0.12      1.00   0.94
efficiency       0.81      1.00   0.19      1.00   0.95
overall          0.84      0.98   0.17      0.94   0.93
```

Reading it: the judge is near-perfect on the objective dimensions (whether the
task succeeded, whether the conversation stayed coherent) and weakest exactly
where you'd expect — **politeness**, the most subjective dimension, where a
forgiving reader overlooks repetition the rubric penalises. That gap
(κ = 0.60) is the kind of finding this kit exists to surface before a judge is
trusted in a pipeline. `pytest` pins these agreement floors so a judge
regression fails loudly instead of silently corrupting results.

The bundled labels are AI-written **reference labels** — a starting calibration
set, not human judgments. Replace them with your own scores (same JSON shape)
to get a true human baseline; the metrics and tests are unchanged.

The labeled transcripts are real simulator output: a test regenerates each one
from its `(persona, seed)` pair and requires an exact match, so the calibration
set can never silently drift away from the code that produced it.

## Using it on your own agent

The harness only needs two methods — `opening()` and `reply(text)`:

```python
from convtestkit.personas import make_customer
from convtestkit.simulator import simulate

class MyAgent:                      # your chatbot, LLM-backed or otherwise
    def opening(self) -> str: ...
    def reply(self, text: str) -> str: ...

convo = simulate(make_customer("confused", seed=7), MyAgent())
print(convo.transcript())
```

To try a real LLM judge, implement `score(conversation) -> dict` with the four
dimension keys and pass your scores through `convtestkit.metrics` — or rerun
`evaluate()` — to measure its agreement with the bundled reference labels.

## Design decisions

- **Determinism first.** Seeds drive all randomness; nothing touches the
  network or the clock. Flaky tests would defeat the purpose.
- **The sample agent is intentionally simple.** A transparent slot-filling
  state machine — its failure modes (rigid date parsing, verbatim repetition)
  are features: they give the judge and the reference labels something real to
  disagree about.
- **Pure standard library + pytest.** Spearman and quadratic-weighted kappa are
  implemented by hand in `metrics.py`; installation is one `pip install`.
- **Labels are data, not code.** Reference judgments live in JSON, so
  recalibrating — or swapping in real human scores — never means editing Python.
