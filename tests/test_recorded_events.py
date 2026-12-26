"""Events labelled in the recorder (kept in the .ppd header) reach the events table and the graphs."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import events as evx  # noqa: E402
import intake  # noqa: E402
import timeparse as tp  # noqa: E402

BASE = {"subject_ID": "m1", "date_time": "2026-11-30T00:53:20.000", "sampling_rate": 130, "mode": "2EX_2EM_pulsed",
        "version": "1.1", "n_analog_signals": 2, "n_digital_signals": 2, "volts_per_division": [1e-4, 1e-4]}
EVENTS = [
    {"label": "Injection", "kind": "event", "sample": 7799, "start_s": 59.992, "in_gap": False, "colour": "Red"},
    {"label": "Handling", "kind": "event", "sample": 15599, "start_s": 119.992, "end_sample": 19499,
     "end_s": 149.992, "in_gap": False, "colour": "Blue"},
    {"label": "Mouse moved to the nest", "kind": "note", "sample": 23399, "start_s": 179.992, "in_gap": False},
    {"label": "Food", "kind": "event", "sample": 31199, "start_s": 239.992, "in_gap": True, "colour": "Green"},
]


def _ppd(path, **extra):
    h = json.dumps({**BASE, **extra}).encode()
    path.write_bytes(struct.pack("<H", len(h)) + h + np.zeros(400, "<u2").tobytes())
    return path


@pytest.fixture
def ss(monkeypatch):
    state = {}
    monkeypatch.setattr(evx.st, "session_state", state)
    tp.SPANS.clear()
    tp.SPANS["rec"] = (pd.Timestamp("2026-11-30 00:53:20"), 300.0)
    yield state
    tp.SPANS.clear()


def _rows(state):
    return state["events_cur"].values.tolist()


def test_header_events_fill_the_table(ss):
    assert evx.import_recorded("rec", {**BASE, "events": EVENTS, "n_events": 4, "events_left_out": 0}) == 4
    assert _rows(ss) == [["Injection", "0:01:00", "", "rec", "Red"],
                         ["Handling", "0:02:00", "0:02:30", "rec", "Blue"],
                         ["Mouse moved to the nest", "0:03:00", "", "rec", "Red"],
                         ["Food", "0:04:00", "", "rec", "Green"]]


def test_exact_times_are_kept_and_an_edit_wins(ss):
    evx.import_recorded("rec", {**BASE, "events": EVENTS})
    inst, bad = evx.refresh(["rec"])
    assert not bad
    assert [(e["sec"], e["end"]) for e in inst] == [(59.992, None), (119.992, 149.992), (179.992, None),
                                                    (239.992, None)]
    t = ss["events_cur"].copy()
    t.loc[0, "Start"] = "0:01:10"          # the user moves the event: the typed time is used
    t.loc[1, "End"] = "0:02:40"
    ss["events_cur"] = t
    inst, _ = evx.refresh(["rec"])
    assert inst[0]["sec"] == 70.0 and (inst[1]["sec"], inst[1]["end"]) == (119.992, 160.0)


def test_same_file_again_adds_nothing_and_deleted_rows_stay_deleted(ss):
    hdr = {**BASE, "events": EVENTS}
    evx.add("Pup in", "0:00:30", "", "rec", "Purple")
    assert evx.import_recorded("rec", hdr) == 4
    ss["events_cur"] = ss["events_cur"].drop(index=2).reset_index(drop=True)   # the user deletes Handling
    assert evx.import_recorded("rec", hdr) == 0
    assert [r[0] for r in _rows(ss)] == ["Pup in", "Injection", "Mouse moved to the nest", "Food"]


def test_event_already_typed_by_the_user_is_not_added_twice(ss):
    evx.add("Injection", "1:00", "", "rec", "Black")
    assert evx.import_recorded("rec", {**BASE, "events": EVENTS}) == 3
    assert _rows(ss)[0] == ["Injection", "1:00", "", "rec", "Black"]
    assert [r[0] for r in _rows(ss)].count("Injection") == 1


def test_older_file_without_events_changes_nothing(ss):
    assert evx.import_recorded("rec", dict(BASE)) == 0
    assert "events_table" not in ss and "events_cur" not in ss and not evx.import_notes()
    assert evx.header_events({"events": "nonsense"}) == []


def test_period_cut_by_a_snapshot_is_drawn_inside_the_file_only(ss):
    tp.SPANS["rec"] = (pd.Timestamp("2026-11-30 00:55:00"), 100.0)
    evx.import_recorded("rec", {**BASE, "events": [
        {"label": "Before", "start_s": -10.0, "end_s": 20.0, "colour": "Blue"},
        {"label": "After", "start_s": 80.0, "end_s": 130.0, "colour": "Orange"}]})
    assert [r[1:3] for r in _rows(ss)] == [["-0:00:10", "0:00:20"], ["0:01:20", "0:02:10"]]
    evx.refresh(["rec"])
    drawn = evx.for_recording("rec", tp.SPANS["rec"][0])
    assert [(d["name"], d["start_sec"], d["end_sec"]) for d in drawn] == [("Before", 0.0, 20.0),
                                                                           ("After", 80.0, 100.0)]


def test_labels_are_plain_text_and_gaps_are_flagged(ss, monkeypatch):
    nasty = 'He said "hi" <b>&\nline two 🐭'
    evx.import_recorded("rec", {**BASE, "events": [{"label": nasty, "start_s": 5.0, "in_gap": True,
                                                    "note": "<i>x</i>", "colour": "pinkish"}]})
    assert _rows(ss) == [['He said "hi" <b>& line two 🐭', "0:00:05", "", "rec", "Red"]]
    evx.refresh(["rec"])
    out = []
    monkeypatch.setattr(evx.st, "markdown", lambda text, **k: out.append(text), raising=False)
    evx.summary()
    assert "&lt;b&gt;&amp;" in out[0] and "<b>&" not in out[0] and "&lt;i&gt;x" in out[0]
    assert "data was lost" in out[0]


def test_left_out_events_come_from_the_csv(ss, tmp_path):
    csv = tmp_path / "rec.csv"
    csv.write_text("Event,Start,End,Recording,Colour\nInjection,0:01:00,,rec,Red\nHandling,0:02:00,0:02:30,rec,Blue\n"
                   "Food,0:04:00,,rec,Green\n")
    hdr = {**BASE, "events": EVENTS[:1], "n_events": 3, "events_left_out": 2}
    assert evx.import_recorded("rec", hdr, csv) == 3
    assert [r[:3] for r in _rows(ss)] == [["Injection", "0:01:00", ""], ["Handling", "0:02:00", "0:02:30"],
                                          ["Food", "0:04:00", ""]]
    assert "2 event(s) did not fit" in evx.import_notes()[0]
    ss.clear()
    assert evx.import_recorded("rec", hdr) == 1 and "Upload its _events.csv" in evx.import_notes()[0]


def test_raw_and_events_copy_show_one_recording(tmp_path):
    raw = _ppd(tmp_path / "m1-2026-11-30-005320.ppd")
    copy = _ppd(tmp_path / "anything.ppd", events=EVENTS, events_copy_of=raw.name)
    snap = _ppd(tmp_path / "m1-2026-11-30-005320_range-from-2026-11-30-005500.ppd", events=EVENTS[1:3],
                snapshot_mode="range", snapshot_of=raw.name, snapshot_time="2026-12-26T07:36:42.360")
    ecsv = tmp_path / "anything.csv"
    ecsv.write_text("Event,Start,End,Recording,Colour\n")
    res = intake.classify([raw, copy, snap, ecsv])
    assert res["photometry"] == [copy] and res["events_csv"] == [ecsv] and res["csv"] == []
    assert sorted(n for n, _ in res["skipped"]) == [raw.name, snap.name]
    assert intake.classify([copy, snap])["photometry"] == [copy]       # snapshot dropped: the recording is here
    assert intake.classify([raw, snap])["photometry"] == [raw]
    assert intake.classify([snap])["photometry"] == [snap]


def test_events_copy_is_matched_by_name_when_the_header_does_not_say(tmp_path):
    raw = _ppd(tmp_path / "m2.ppd")
    copy = _ppd(tmp_path / "m2_events.ppd", events=EVENTS)
    old = _ppd(tmp_path / "m3_events.ppd")          # an older file that only happens to end in _events
    old_raw = _ppd(tmp_path / "m3.ppd")
    assert intake.classify([raw, copy, old, old_raw])["photometry"] == [raw.parent / "m2_events.ppd", old_raw, old]
