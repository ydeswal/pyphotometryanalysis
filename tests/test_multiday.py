"""Checks of day-aware clock times ("day 2, 4pm") and of matching FED files to recordings.
Run:  python tests/test_multiday.py   (or pytest tests/test_multiday.py)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import fed3  # noqa: E402
import timeparse as tp  # noqa: E402

START = pd.Timestamp("2026-11-24 10:00:00")      # Tue Nov 24, 10:00 AM
H = 3600.0
DUR = 50 * H                                     # ends Thu Nov 26, 12:00 PM


def sec(text, start=START, dur=DUR, **kw):
    return tp.resolve(text, start, dur, **kw).sec


# ---------------------------------------------------------------- reading a typed time

def test_day_formats_all_mean_the_same_moment():
    for text in ["day 2, 4pm", "day2,4pm", "Day 2 4 PM", "d2 4pm", "D2, 4:00 pm", "4pm day 2", "4pm, day 2",
                 "day 2 16:00", "Day 2 @ 4pm", "day 2, 4:00:00 PM"]:
        assert sec(text) == 30 * H, text


def test_day_3_and_minutes():
    w = tp.resolve("day 3, 9:30am", START, DUR)
    assert w.sec == 47.5 * H and w.day == 3 and w.note == ""


def test_bare_time_takes_the_first_one_inside_and_says_there_is_another():
    w = tp.resolve("4pm", START, DUR)
    assert w.sec == 6 * H and w.day == 1
    assert "day 2" in w.note.lower()


def test_bare_time_before_the_start_goes_to_the_next_day():
    # 9:30 AM on day 1 is before a 10:00 AM start; the 9:30 AM inside the recording is on day 2
    w = tp.resolve("9:30 AM", START, 23.75 * H)
    assert w.sec == 23.5 * H and w.day == 2
    assert "before the recording started" in w.note


def test_explicit_day_1_before_the_start_is_kept_but_flagged():
    w = tp.resolve("day 1, 9:30am", START, DUR)
    assert w.sec == -0.5 * H and w.note


def test_day_past_the_end_is_flagged():
    w = tp.resolve("day 4, 4pm", START, DUR)
    assert w.sec == 78 * H and "only has 3 days" in w.note and w.outside


def test_dates_without_a_year_use_the_recordings_year():
    assert sec("11/25 9:30 AM") == 23.5 * H
    assert sec("Nov 25 4pm") == 30 * H
    assert sec("2026-11-25 16:00") == 30 * H


def test_date_without_year_across_new_year():
    s = pd.Timestamp("2026-12-31 20:00")
    assert tp.resolve("1/1 2am", s, 10 * H).sec == 6 * H


def test_unreadable_text_gives_none_and_a_reason():
    w = tp.resolve("day two", START, DUR)
    assert w.sec is None and w.error
    w = tp.resolve("day 2", START, DUR)
    assert w.sec is None and "time" in w.error
    assert tp.resolve("", START, DUR).sec is None


def test_without_a_duration_the_old_rule_is_kept():
    # same day unless more than an hour before the start
    assert sec("4pm", dur=None) == 6 * H
    assert sec("8am", dur=None) == 22 * H
    assert sec("9:30am", dur=None) == -0.5 * H


def test_no_clock_start():
    w = tp.resolve("day 2, 4pm", None, DUR)
    assert w.sec is None and "no clock time" in w.error


def test_anchor_keeps_day_numbers_after_a_crop():
    # a crop that starts on day 2 at 6 AM: "day 2, 4pm" is still Wed Nov 25, 4 PM
    crop_start = START + pd.Timedelta(hours=20)
    w = tp.resolve("day 2, 4pm", crop_start, 10 * H, anchor=START)
    assert w.sec == 10 * H


def test_looks_like_clock():
    for t in ["4pm", "4:00 PM", "day 2, 4pm", "d2 16:00", "11/25 4pm", "Nov 25 4pm", "2026-11-25 16:00"]:
        assert tp.looks_like_clock(t), t
    for t in ["1:30:00", "90", "1h30m", "0:30", ""]:
        assert not tp.looks_like_clock(t), t


def test_describe():
    txt = tp.describe(30 * H, START)
    assert txt.startswith("Day 2 · Wed Nov 25, 4:00 PM") and "30:00:00 into the recording" in txt


def test_day_label():
    assert tp.day_label(START + pd.Timedelta(hours=30), START) == "Day 2 · Wed Nov 25"


def test_spans_registry_resolves_on_the_uncropped_recording():
    tp.SPANS.clear()
    tp.SPANS["rec"] = (START, DUR)
    crop_start = START + pd.Timedelta(hours=20)       # cropped and restarted at 0
    assert tp.resolve_for("rec", "day 2, 4pm", crop_start, 10 * H).sec == 10 * H
    # a bare 4pm is the first 4 PM of the whole recording (day 1), which is before this crop
    assert tp.resolve_for("rec", "4pm", crop_start, 10 * H).sec == -14 * H
    tp.SPANS.clear()


# ---------------------------------------------------------------- matching FED files to recordings

def fed_data(rows):
    """rows: (animal, session, [pellet times], coverage start, coverage stop)."""
    ev, cov = [], []
    for a, s, times, c0, c1 in rows:
        for t in times:
            ev.append({"animal": a, "session": s, "kind": "pellet", "event": "Pellet", "time": pd.Timestamp(t),
                       "fed": 0, "file": f"FED000_{a}_data.csv"})
        cov.append({"animal": a, "session": s, "start": pd.Timestamp(c0), "stop": pd.Timestamp(c1)})
    return fed3.FedData(events=pd.DataFrame(ev), coverage=pd.DataFrame(cov))


D4, D5 = "Group-4_20261204_121438", "Group-4_20261205_100441"
FED = fed_data([
    ("d10", D4, ["2026-12-04 13:00", "2026-12-05 09:00"], "2026-12-04 12:14", "2026-12-05 10:03"),
    ("d10", D5, ["2026-12-05 11:00", "2026-12-05 19:00"], "2026-12-05 10:04", "2026-12-05 20:16"),
    ("d9", D4, ["2026-12-04 14:00"], "2026-12-04 12:14", "2026-12-05 10:03"),
    ("d9", D5, ["2026-12-05 12:00"], "2026-12-05 10:04", "2026-12-05 20:16"),
])
REAL = (pd.Timestamp("2026-12-05 10:06"), pd.Timestamp("2026-12-05 20:16"))
TWO_DAY = (pd.Timestamp("2026-12-04 12:30"), pd.Timestamp("2026-12-05 20:15"))


def test_match_by_name():
    m = fed3.match_recording("Gp4_D10_midlac_pup intro-2026-12-05-100600", FED, *REAL)
    assert m.ids == ["d10"] and "name" in m.how and not m.ambiguous


def test_match_ignores_case_and_separators():
    f = fed_data([("k_m8", "s", ["2026-11-04 10:00"], "2026-11-04 09:00", "2026-11-04 11:00")])
    assert fed3.match_recording("k_M8_linear_maze-2026-11-04-100000", f).ids == ["k_m8"]
    assert fed3.match_recording("kM8 maze", f).ids == ["k_m8"]


def test_short_name_and_long_name():
    f = fed_data([("p1_8424g", "s", ["2026-11-19 11:00"], "2026-11-19 10:00", "2026-11-19 20:00"),
                  ("p2_8424b", "s", ["2026-11-19 11:00"], "2026-11-19 10:00", "2026-11-19 20:00")])
    t = (pd.Timestamp("2026-11-19 10:08"), pd.Timestamp("2026-11-19 19:00"))
    assert fed3.match_recording("P1_8424G_pup intro-2026-11-19-100857", f, *t).ids == ["p1_8424g"]
    assert fed3.match_recording("Group 3_Patrick_Lac_P1-2026-11-19-100857", f, *t).ids == ["p1_8424g"]
    assert fed3.match_recording("8424G_1hrbaseline-2026-11-19-100857", f, *t).ids == ["p1_8424g"]


def test_number_only_when_unique_and_never_guess():
    f = fed_data([("p1_8424g", "s", ["2026-11-19 11:00"], "2026-11-19 10:00", "2026-11-19 20:00"),
                  ("p2_8424b", "s", ["2026-11-19 11:00"], "2026-11-19 10:00", "2026-11-19 20:00")])
    t = (pd.Timestamp("2026-11-19 10:08"), pd.Timestamp("2026-11-19 19:00"))
    m = fed3.match_recording("8424_day2-2026-11-19-100857", f, *t)
    assert m.ids == [] and set(m.ambiguous) == {"p1_8424g", "p2_8424b"}
    m = fed3.match_recording("mouse10_day2", FED, *REAL)
    assert m.ids == ["d10"] and "number" in m.how


def test_number_ignores_mice_that_were_not_logging_then():
    f = fed_data([("d10", "a", ["2026-12-05 11:00"], "2026-12-05 10:00", "2026-12-05 20:00"),
                  ("k10", "b", ["2026-11-01 11:00"], "2026-11-01 10:00", "2026-11-01 20:00")])
    assert fed3.match_recording("mouse10", f, *REAL).ids == ["d10"]


def test_never_link_a_different_mouse():
    assert fed3.match_recording("Gp4_D10_midlac", FED, *REAL).ids == ["d10"]
    assert fed3.match_recording("Gp4_D1_midlac", FED, *REAL).ids == []


def test_same_mouse_under_two_ids_is_merged():
    f = fed_data([("d10", D4, ["2026-12-04 13:00"], "2026-12-04 12:14", "2026-12-05 10:03"),
                  ("d10_b", D5, ["2026-12-05 11:00"], "2026-12-05 10:04", "2026-12-05 20:16")])
    m = fed3.match_recording("Gp4_D10_midlac", f, *TWO_DAY)
    assert m.ids == ["d10", "d10_b"]


def test_pellets_from_two_files_in_one_two_day_recording():
    m = fed3.match_recording("Gp4_D10_2day", FED, *TWO_DAY)
    p = fed3.pellets_in(FED, m.ids, *TWO_DAY)
    assert len(p) == 4
    p = fed3.pellets_in(FED, m.ids, *REAL)
    assert len(p) == 2


def test_merge_ids_dedupes_the_same_pellet():
    f = fed_data([("d10", D4, ["2026-12-05 11:00"], "2026-12-05 10:00", "2026-12-05 12:00"),
                  ("d10_b", D5, ["2026-12-05 11:00", "2026-12-05 11:30"], "2026-12-05 10:00", "2026-12-05 12:00")])
    g = fed3.merge_ids(f, {"d10_b": "d10"})
    assert g.animals == ["d10"]
    assert len(g.times("d10")) == 2
    assert np.array_equal(f.events["animal"].unique(), ["d10", "d10_b"])     # the original is untouched


if __name__ == "__main__":
    n = 0
    for k, fn in list(globals().items()):
        if k.startswith("test_") and callable(fn):
            fn()
            n += 1
    print(f"{n} checks passed")


def test_day_label_before_day_one_has_no_day_number():
    start = pd.Timestamp("2026-12-05 10:06")
    assert tp.day_label(pd.Timestamp("2026-11-25 01:00"), start) == "Wed Nov 25"
    assert tp.day_label(pd.Timestamp("2026-12-06 01:00"), start) == "Day 2 · Sun Dec 6"


def test_describe_after_the_end():
    start = pd.Timestamp("2026-12-05 10:06")
    assert tp.describe(11 * 3600, start, duration=10 * 3600).endswith("after the recording ended")
    assert tp.describe(3600, start, duration=10 * 3600).endswith("01:00:00 into the recording")
