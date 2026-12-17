"""One event list: resolving, sharing across overlapping recordings, and migrating old events."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import events as evx  # noqa: E402
import timeparse as tp  # noqa: E402


@pytest.fixture
def ss(monkeypatch):
    state = {}
    monkeypatch.setattr(evx.st, "session_state", state)
    tp.SPANS.clear()
    tp.SPANS["A"] = (pd.Timestamp("2026-12-05 10:06:00"), 6 * 3600)
    tp.SPANS["B"] = (pd.Timestamp("2026-12-05 11:00:00"), 3 * 3600)
    tp.SPANS["C"] = (pd.Timestamp("2026-12-06 10:00:00"), 3 * 3600)
    yield state
    tp.SPANS.clear()


def _table(state, rows):
    state["events_cur"] = pd.DataFrame(rows, columns=evx.COLS)
    return evx.refresh(["A", "B", "C"])


def test_event_on_one_recording_shows_on_overlapping_ones(ss):
    _, bad = _table(ss, [["Pup in", "11:00am", "11:30am", "A", "Red"]])
    assert not bad
    a = evx.for_recording("A", tp.SPANS["A"][0])
    b = evx.for_recording("B", tp.SPANS["B"][0])
    c = evx.for_recording("C", tp.SPANS["C"][0])
    assert [(e["start_sec"], e["end_sec"]) for e in a] == [(3240.0, 5040.0)]
    assert [(e["start_sec"], e["end_sec"]) for e in b] == [(0.0, 1800.0)]
    assert c == []  # the next day: not running then


def test_time_since_start_for_all_is_per_recording(ss):
    _table(ss, [["Food", "0:30:00", "", evx.ALL, "Blue"]])
    for n in "ABC":
        assert [e["start_sec"] for e in evx.for_recording(n, tp.SPANS[n][0])] == [1800.0]
    # not tied to a clock moment, so an intake-only FED graph does not show it
    assert evx.for_clock(pd.Timestamp("2026-12-05 09:00"), 0, 12 * 3600) == []


def test_clock_event_on_fed_graph_without_recording(ss):
    _table(ss, [["Pup in", "11:00am", "", "B", "Red"]])
    got = evx.for_clock(pd.Timestamp("2026-12-05 10:00"), 0, 6 * 3600)
    assert [e["start_sec"] for e in got] == [3600.0]


def test_crop_moves_events_with_the_clock(ss):
    _table(ss, [["Pup in", "11:00am", "", "B", "Red"]])
    cropped_start = pd.Timestamp("2026-12-05 10:36:00")  # A cropped by 30 min, clock re-zeroed
    assert [e["start_sec"] for e in evx.for_recording("A", cropped_start)] == [1440.0]


def test_bad_time_and_end_before_start(ss):
    _, bad = _table(ss, [["X", "lunch", "", "A", "Red"], ["Y", "2pm", "1pm", "A", "Red"]])
    assert len(bad) == 2
    assert evx.for_recording("A", tp.SPANS["A"][0])[0]["end_sec"] is None


def test_clicked_time_reads_back(ss):
    txt = evx.clock_text("A", tp.SPANS["A"][0], 5000)
    assert txt == "day 1, 11:29:20 AM"
    _table(ss, [["Click", txt, "", "A", "Red"]])
    assert evx.for_recording("A", tp.SPANS["A"][0])[0]["start_sec"] == pytest.approx(5000.0)


def test_old_events_are_migrated(ss):
    ss["_pp_restore_widgets"] = {
        "num_events": 2, "ev_name_0": "Pup in", "ev_timekind_0": "Clock time", "ev_clock_0": "11am",
        "ev_duration_0": True, "ev_clock_end_0": "11:30am", "ev_target_recordings_0": ["A"],
        "ev_name_1": "Inj", "ev_start_hms_1": "01:00:00"}
    ss["grp_events_base"] = pd.DataFrame([{"event": "Food", "recording": evx.ALL, "time": "16:30",
                                           "time is": "Clock time"}])
    t = evx.table()
    assert t[["Event", "Start", "End", "Recording"]].values.tolist() == [
        ["Pup in", "11am", "11:30am", "A"], ["Inj", "01:00:00", "", evx.ALL], ["Food", "4:30:00 PM", "", evx.ALL]]
