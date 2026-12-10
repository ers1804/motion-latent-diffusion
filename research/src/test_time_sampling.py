#!/usr/bin/env python3
"""Known-answer checks of the helpers of time_sampling.py. Run: python research/src/test_time_sampling.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from time_sampling import pick_full_length, set_guidance, summarize, timed_calls


def test_pick_full_length():
    assert list(pick_full_length([196, 80, 196, 196, 120], 2)) == [0, 2]
    assert list(pick_full_length([50, 60, 60], 2)) == [1, 2]
    try:
        pick_full_length([196, 80, 120], 2)
    except ValueError:
        return
    raise AssertionError("too few full-length windows must fail")


def test_summarize():
    s = summarize([0.010, 0.020, 0.030], batch=4)
    assert abs(s["median"] - 20.0) < 1e-9 and abs(s["per_motion"] - 5.0) < 1e-9 and s["calls"] == 3
    assert s["low"] < s["median"] < s["high"]


def test_timed_calls():
    calls, syncs = [], []
    seconds = timed_calls(lambda: calls.append(1), warmup=2, repeats=3, synchronize=lambda: syncs.append(1))
    assert len(calls) == 5 and len(seconds) == 3 and len(syncs) == 6  # warm-up calls run, are not timed
    assert all(s >= 0 for s in seconds)


def test_set_guidance():
    class Model:
        guidance_scale = 15.0
        do_classifier_free_guidance = True
    m = Model()
    set_guidance(m, 1)
    assert m.guidance_scale == 1.0 and m.do_classifier_free_guidance is False
    set_guidance(m, 15)
    assert m.guidance_scale == 15.0 and m.do_classifier_free_guidance is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("time_sampling: all checks passed")
