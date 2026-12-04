"""2026-12-04: an interrupted round must not be checkpointed as done, and a
resume must restart at the first round missing from history. Regression for
3 seed-3 runs whose checkpoint said round 19 while history ended at 17/18."""
import pytest

from crypto.ristretto import backend_name as _backend_name

if _backend_name() is None:
    pytest.skip("fl.round_loop imports the group backend; set JANUS_ALLOW_PURE_PYTHON_GROUP=1",
                allow_module_level=True)

from fl.round_loop import resume_start_round, round_completed  # noqa: E402


def test_round_completed_only_when_its_entry_was_appended():
    h = [{"round": 0}, {"round": 1}]
    assert round_completed(h, 1)
    assert not round_completed(h, 2)       # round 2 raised before appending
    assert not round_completed([], 0)
    assert round_completed(h + [{"round": 2, "aborted": True}], 2)  # aborted rounds still count


def test_resume_from_consistent_checkpoint_continues_after_it():
    ck = {"round": 4, "history": [{"round": r} for r in range(5)]}
    assert resume_start_round(ck) == 5


def test_resume_from_bad_checkpoint_reruns_missing_rounds():
    # exactly the observed case: checkpoint round 19, history 0..17
    ck = {"round": 19, "history": [{"round": r} for r in range(18)]}
    assert resume_start_round(ck) == 18


def test_resume_with_empty_history_starts_at_zero():
    assert resume_start_round({"round": 0, "history": []}) == 0
