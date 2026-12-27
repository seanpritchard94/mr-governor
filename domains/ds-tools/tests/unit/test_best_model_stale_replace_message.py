"""Tests for the stale-replace branch of ``_format_best_model_note``.

The 2026-05-28-22:23 s6e5 run produced a misleading log line:

    Test roc_auc: 0.9464. ... New best roc_auc: beats previous 0.9465.
    Saved as 'best_model'.

,  but 0.9464 is LESS than 0.9465. The promotion happened because
``maybe_update_best_model`` correctly identified the prior best_model
as stale (its fit-time feature schema doesn't match the current
dataset, so it can't predict) and replaced it with a fresh fit on
the current schema. The replacement is defensible (the stale prior
is effectively unusable); the misleading "beats previous" wording
is not.

The fix passes ``current_score`` to ``_format_best_model_note`` so
it can render an accurate stale-replace message when the new score
doesn't beat the prior on the metric's natural direction.
"""

from __future__ import annotations

from governor_ds_tools.tools.classification import (
    _format_best_model_note,
    _new_score_beats_prior,
)

# ---------------------------------------------------------------------------
# _new_score_beats_prior, direction-aware comparison.
# ---------------------------------------------------------------------------


def test_new_score_beats_prior_higher_better() -> None:
    # roc_auc: higher is better
    assert _new_score_beats_prior(0.9465, 0.9464, "roc_auc") is True
    assert _new_score_beats_prior(0.9464, 0.9465, "roc_auc") is False
    assert _new_score_beats_prior(0.9465, 0.9465, "roc_auc") is False


def test_new_score_beats_prior_lower_better() -> None:
    # rmse: lower is better
    assert _new_score_beats_prior(1.4, 1.5, "rmse") is True
    assert _new_score_beats_prior(1.6, 1.5, "rmse") is False
    assert _new_score_beats_prior(1.5, 1.5, "rmse") is False


# ---------------------------------------------------------------------------
# _format_best_model_note, stale-replace branch.
# ---------------------------------------------------------------------------


def test_stale_replace_message_when_current_worse_than_prior_higher_better() -> None:
    # The bug case: 0.9464 < 0.9465 prior on roc_auc, but is_new_best=True.
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=0.9465,
        metric_name="roc_auc",
        current_score=0.9464,
    )
    # No misleading "beats previous" anywhere.
    assert "beats previous" not in msg
    # Clear stale-replace language.
    assert "Replaced stale best_model" in msg
    assert "0.9465" in msg
    assert "0.9464" in msg
    # Explicit "not an improvement" callout so the agent doesn't
    # read this as progress.
    assert "NOT an improvement" in msg


def test_stale_replace_message_when_current_worse_than_prior_lower_better() -> None:
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=1.5,
        metric_name="rmse",
        current_score=1.6,
    )
    assert "beats previous" not in msg
    assert "Replaced stale best_model" in msg
    assert "1.5000" in msg
    assert "1.6000" in msg
    assert "NOT an improvement" in msg


def test_genuine_improvement_keeps_original_message_higher_better() -> None:
    # Sanity: when the new score really IS better, the old "beats
    # previous" message is preserved.
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=0.9450,
        metric_name="roc_auc",
        current_score=0.9465,
    )
    assert "New best roc_auc=0.9465: beats previous 0.9450" in msg
    assert "Replaced stale" not in msg


def test_genuine_improvement_keeps_original_message_lower_better() -> None:
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=1.5,
        metric_name="rmse",
        current_score=1.4,
    )
    assert "New best rmse=1.4000: beats previous 1.5000" in msg
    assert "Replaced stale" not in msg


def test_tied_score_treated_as_stale_replace() -> None:
    # Tie doesn't strictly beat, the promotion only fires when the
    # caller decided it's a new best (which on a tie typically means
    # the prior was stale). The message should still avoid the
    # misleading "beats previous" phrasing.
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=0.9465,
        metric_name="roc_auc",
        current_score=0.9465,
    )
    assert "beats previous" not in msg
    assert "Replaced stale" in msg


def test_no_current_score_falls_back_to_legacy_message() -> None:
    # Backward-compat: callers that don't pass current_score (older
    # tests, future tools that don't have the score in scope) get the
    # original "beats previous X" wording. Old behavior preserved.
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=0.9450,
        metric_name="roc_auc",
    )
    assert "New best roc_auc: beats previous 0.9450" in msg


def test_first_tracked_when_prior_is_none() -> None:
    # Unaffected by the fix: no prior → "First tracked" message.
    msg = _format_best_model_note(
        is_new_best=True,
        prior_best=None,
        metric_name="roc_auc",
        current_score=0.9464,
    )
    assert "First tracked roc_auc" in msg


def test_not_new_best_keeps_existing_kept_message() -> None:
    msg = _format_best_model_note(
        is_new_best=False,
        prior_best=0.9500,
        metric_name="roc_auc",
        current_score=0.9464,
    )
    # Old "best_model still holds" message is independent of current_score.
    assert "best_model" in msg
    assert "0.9500" in msg
