"""Evaluate the judge against reference labels and print a report.

Usage: ``python -m convtestkit.evaluate`` (add ``--verbose`` for per-conversation detail).
"""

from __future__ import annotations

import argparse
import json
from importlib import resources
from typing import Dict, List, Tuple

from convtestkit.conversation import Conversation
from convtestkit.judge import DIMENSIONS, RubricJudge
from convtestkit.metrics import (
    exact_match_rate,
    mean_absolute_error,
    quadratic_weighted_kappa,
    spearman,
    within_one_accuracy,
)

DATA_RESOURCE = "data/labeled_conversations.json"


def load_labeled() -> List[Tuple[Conversation, Dict[str, int]]]:
    """Load the reference-labeled conversation dataset bundled with the package."""
    text = resources.files("convtestkit").joinpath(DATA_RESOURCE).read_text()
    entries = json.loads(text)
    labeled = []
    for entry in entries:
        convo = Conversation.from_dict(entry["conversation"])
        reference = {dimension: int(score) for dimension, score in entry["reference"].items()}
        labeled.append((convo, reference))
    return labeled


def evaluate(
    labeled: List[Tuple[Conversation, Dict[str, int]]] = None,
) -> Dict[str, Dict[str, float]]:
    """Score every labeled conversation and compute agreement metrics per dimension."""
    if labeled is None:
        labeled = load_labeled()
    judge = RubricJudge()
    report: Dict[str, Dict[str, float]] = {}
    for dimension in DIMENSIONS:
        predicted = [judge.score(convo)[dimension] for convo, _ in labeled]
        gold = [reference[dimension] for _, reference in labeled]
        report[dimension] = {
            "exact": exact_match_rate(predicted, gold),
            "within_one": within_one_accuracy(predicted, gold),
            "mae": mean_absolute_error(predicted, gold),
            "spearman": spearman(predicted, gold),
            "kappa": quadratic_weighted_kappa(predicted, gold),
        }
    pooled_predicted: List[int] = []
    pooled_gold: List[int] = []
    judge_scores = [judge.score(convo) for convo, _ in labeled]
    for scores, (_, reference) in zip(judge_scores, labeled):
        for dimension in DIMENSIONS:
            pooled_predicted.append(scores[dimension])
            pooled_gold.append(reference[dimension])
    report["overall"] = {
        "exact": exact_match_rate(pooled_predicted, pooled_gold),
        "within_one": within_one_accuracy(pooled_predicted, pooled_gold),
        "mae": mean_absolute_error(pooled_predicted, pooled_gold),
        "spearman": spearman(pooled_predicted, pooled_gold),
        "kappa": quadratic_weighted_kappa(pooled_predicted, pooled_gold),
    }
    return report


def format_report(report: Dict[str, Dict[str, float]]) -> str:
    header = f"{'dimension':<14} {'exact':>6} {'within-1':>9} {'MAE':>6} {'spearman':>9} {'kappa':>6}"
    lines = [header, "-" * len(header)]
    for dimension in DIMENSIONS + ("overall",):
        metrics = report[dimension]
        lines.append(
            f"{dimension:<14} {metrics['exact']:>6.2f} {metrics['within_one']:>9.2f} "
            f"{metrics['mae']:>6.2f} {metrics['spearman']:>9.2f} {metrics['kappa']:>6.2f}"
        )
    return "\n".join(lines)


def format_per_conversation(labeled: List[Tuple[Conversation, Dict[str, int]]]) -> str:
    judge = RubricJudge()
    header = f"{'persona':<10} {'seed':>4} {'outcome':<11} " + " ".join(
        f"{d[:4]}(j/r)" for d in DIMENSIONS
    )
    lines = [header, "-" * len(header)]
    for convo, reference in labeled:
        scores = judge.score(convo)
        cells = " ".join(f"{scores[d]}/{reference[d]:>2}      "[:10] for d in DIMENSIONS)
        lines.append(f"{convo.persona:<10} {convo.seed:>4} {convo.outcome:<11} {cells}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", "-v", action="store_true", help="per-conversation scores")
    args = parser.parse_args(argv)

    labeled = load_labeled()
    report = evaluate(labeled)
    print(f"Judge vs reference labels — {len(labeled)} conversations x {len(DIMENSIONS)} dimensions\n")
    print(format_report(report))
    if args.verbose:
        print("\nPer conversation (judge/reference):\n")
        print(format_per_conversation(labeled))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
