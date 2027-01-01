"""The headline tests: does the judge agree with the reference labels?

The bundled dataset (convtestkit/data/labeled_conversations.json) holds 16
simulator transcripts with reference scores. These tests pin both the dataset
itself (transcripts must reproduce exactly from their seeds) and the judge's
agreement with the reference labels.
"""

from convtestkit.agent import BookingAgent
from convtestkit.evaluate import evaluate, format_report, load_labeled, main
from convtestkit.judge import DIMENSIONS, MAX_SCORE, MIN_SCORE
from convtestkit.personas import make_customer
from convtestkit.simulator import simulate

# Overall agreement floors, with comfortable margin below the measured values
# (exact 0.84, within-1 0.98, MAE 0.17, spearman 0.94, kappa 0.93).
MIN_EXACT = 0.70
MIN_WITHIN_ONE = 0.90
MAX_MAE = 0.50
MIN_SPEARMAN = 0.80
MIN_KAPPA = 0.70


def test_dataset_is_well_formed():
    labeled = load_labeled()
    assert len(labeled) == 16
    for convo, reference in labeled:
        assert convo.messages
        assert set(reference) == set(DIMENSIONS)
        assert all(MIN_SCORE <= score <= MAX_SCORE for score in reference.values())


def test_labeled_transcripts_reproduce_from_their_seeds():
    """The dataset is real simulator output: each transcript must regenerate exactly."""
    for convo, _reference in load_labeled():
        regenerated = simulate(make_customer(convo.persona, convo.seed), BookingAgent())
        assert regenerated == convo


def test_judge_agrees_with_reference_labels_overall():
    overall = evaluate()["overall"]
    assert overall["exact"] >= MIN_EXACT
    assert overall["within_one"] >= MIN_WITHIN_ONE
    assert overall["mae"] <= MAX_MAE
    assert overall["spearman"] >= MIN_SPEARMAN
    assert overall["kappa"] >= MIN_KAPPA


def test_objective_dimensions_agree_best():
    """Task success is nearly objective, so the judge should track it closely."""
    report = evaluate()
    assert report["task_success"]["exact"] >= 0.80
    assert report["task_success"]["within_one"] == 1.0


def test_every_dimension_within_one_on_nearly_all_labels():
    report = evaluate()
    for dimension in DIMENSIONS:
        assert report[dimension]["within_one"] >= 0.85, dimension


def test_report_formatting_and_cli(capsys):
    labeled = load_labeled()
    text = format_report(evaluate(labeled))
    for dimension in DIMENSIONS + ("overall",):
        assert dimension in text
    assert main([]) == 0
    assert "Judge vs reference labels" in capsys.readouterr().out
    assert main(["--verbose"]) == 0
    out = capsys.readouterr().out
    assert "polite" in out and "budget" in out
