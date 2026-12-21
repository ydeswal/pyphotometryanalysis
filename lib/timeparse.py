"""Typed times for recordings that run over more than one day.

One reader for every box that takes a clock time (event lines, the group event table, crop, cut, baseline and
window boxes). Day 1 is the calendar date the recording started, day 2 the next date, and so on.

  "day 2, 4pm", "day2,4pm", "d2 4pm", "4pm day 2", "Day 2 16:00"   the given day
  "4pm"                                                            the first 4 PM inside the recording
  "11/25 4pm", "Nov 25 4pm", "2026-11-25 16:00"                     that date (the recording's year if none)
"""
from __future__ import annotations

import re
from collections.abc import MutableMapping
from dataclasses import dataclass

import pandas as pd

class _PerSession(MutableMapping):
    """A dict kept in the browser session's own state when run inside the app (so two open tabs, each with its
    own recordings, do not overwrite each other's), and in a plain dict otherwise (scripts, tests)."""

    def __init__(self, key):
        self._key, self._plain = key, {}

    def _d(self):
        try:
            from streamlit.runtime.scriptrunner import get_script_run_ctx
            if get_script_run_ctx() is not None:
                import streamlit as st
                return st.session_state.setdefault(self._key, {})
        except Exception:
            pass
        return self._plain

    def __getitem__(self, k):
        return self._d()[k]

    def __setitem__(self, k, v):
        self._d()[k] = v

    def __delitem__(self, k):
        del self._d()[k]

    def __iter__(self):
        return iter(dict(self._d()))

    def __len__(self):
        return len(self._d())


# recording name -> (clock start, duration in s) of the recording as loaded, before any crop. Set by app.py on
# every run, so a typed "day 2, 4pm" means the same moment whether or not the recording is cropped.
SPANS = _PerSession("_tp_spans")
# clock start (ms) of a cropped recording -> clock start of the recording it was cut from (for day numbers)
ANCHORS = _PerSession("_tp_anchors")

_DAY_FIRST = re.compile(r"^(?:day|d)\s*(\d{1,3})(?![\d:])\s*[,;@]?\s*(.*)$", re.I)
_DAY_LAST = re.compile(r"^(.*?)[\s,;@]*(?<![a-z])(?:on\s+)?(?:day|d)\s*(\d{1,3})$", re.I)
_TOD = re.compile(r"^(\d{1,2})(?::(\d{2}))?(?::(\d{2}(?:\.\d+)?))?(am|pm|a|p)?$")
_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
                   r"[a-z]*\.?\s*\d{1,2}\b", re.I)
_AMPM = re.compile(r"\d\s*(?:[ap]\.?m\.?|[ap])\b", re.I)


@dataclass
class When:
    """sec: seconds since the recording's time 0 (None if not understood). day: 1 = the start date."""
    sec: float | None
    day: int | None = None
    ts: pd.Timestamp | None = None
    note: str = ""
    error: str = ""
    outside: bool = False


def _ms(ts):
    return int(pd.Timestamp(ts).value // 1_000_000)


def anchor_for(clock_start):
    """The clock start whose date is day 1: the original recording's start for a cropped one."""
    if clock_start is None:
        return None
    return ANCHORS.get(_ms(clock_start), pd.Timestamp(clock_start))


def tod_seconds(text):
    """'4pm', '4:15 PM', '16:00', '4:15:30.5 p.m.' -> seconds after midnight, or None."""
    s = re.sub(r"([ap])\.m\.?", r"\1m", str(text or "").strip().lower())
    s = re.sub(r"\s+", "", s)
    m = _TOD.match(s)
    if not m:
        return None
    h, mi, se, ap = int(m.group(1)), int(m.group(2) or 0), float(m.group(3) or 0), m.group(4)
    if mi > 59 or se >= 60:
        return None
    if ap:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ap.startswith("p") else 0)
    elif h > 23:
        return None
    return h * 3600.0 + mi * 60.0 + se


def split_day(text):
    """'day 2, 4pm' -> (2, '4pm'); '4pm day 2' -> (2, '4pm'); '4pm' -> (None, '4pm')."""
    s = str(text or "").strip()
    m = _DAY_FIRST.match(s)
    if m:
        return int(m.group(1)), m.group(2).strip()
    m = _DAY_LAST.match(s)
    if m and m.group(1).strip():
        return int(m.group(2)), m.group(1).strip()
    return None, s


def has_date(text):
    return bool(_DATE.search(str(text or "")))


def looks_like_clock(text):
    """True for text that can only be a clock time: AM/PM, a day number or a date."""
    s = str(text or "").strip()
    if not s:
        return False
    return split_day(s)[0] is not None or bool(_AMPM.search(s)) or has_date(s)


def _clock_txt(ts):
    ts = pd.Timestamp(ts)
    h = ts.hour % 12 or 12
    out = f"{h}:{ts.minute:02d}"
    if ts.second or ts.microsecond:
        out += f":{ts.second:02d}"
    return out + (" AM" if ts.hour < 12 else " PM")


def _hms(sec):
    sec = int(round(abs(float(sec))))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 36000 else \
        f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def day_of(ts, anchor):
    return int((pd.Timestamp(ts).normalize() - pd.Timestamp(anchor).normalize()).days) + 1


def day_label(ts, anchor):
    """'Day 2 · Wed Nov 25'."""
    ts = pd.Timestamp(ts)
    d = day_of(ts, anchor)
    return f"Day {d} · {ts:%a %b} {ts.day}" if d >= 1 else f"{ts:%a %b} {ts.day}"


def describe(sec, clock_start, anchor=None, rec_time=True, duration=None):
    """'Day 2 · Wed Nov 25, 4:00 PM · 30:00:00 into the recording'."""
    if sec is None or clock_start is None:
        return ""
    cs = pd.Timestamp(clock_start)
    anc = pd.Timestamp(anchor) if anchor is not None else anchor_for(cs)
    ts = cs + pd.Timedelta(seconds=float(sec))
    out = f"{day_label(ts, anc)}, {_clock_txt(ts)}"
    if rec_time:
        if sec < -1.0:
            out += f" · {_hms(sec)} before the recording started"
        elif duration is not None and sec > float(duration) + 1.0:
            out += " · after the recording ended"
        else:
            out += f" · {_hms(max(sec, 0.0))} into the recording"
    return out


def _days_text(n, d0, d1):
    return f"{n} day{'s' if n != 1 else ''} ({d0:%b} {d0.day}" + (f" to {d1:%b} {d1.day})" if n > 1 else ")")


def resolve(text, clock_start, duration=None, after=0.0, anchor=None):
    """Typed clock time -> When. `duration` (s) lets a bare time pick the first one inside the recording;
    without it a bare time is on the start date unless that is more than an hour before the start (next day).
    `after` (s): for the end of a window, the first time at or after it. `anchor`: whose date is day 1."""
    s = str(text or "").strip()
    if not s:
        return When(None)
    if clock_start is None:
        return When(None, error="this recording has no clock time; type the time since it started instead")
    cs = pd.Timestamp(clock_start)
    anc = pd.Timestamp(anchor) if anchor is not None else anchor_for(cs)
    day0 = anc.normalize()
    end = cs + pd.Timedelta(seconds=float(duration)) if duration is not None else None
    n_days = day_of(end, anc) if end is not None else None

    def done(ts, note=""):
        sec = (ts - cs).total_seconds()
        outside = duration is not None and (sec < -1.0 or sec > float(duration) + 1.0)
        if outside and not note:
            note = ("this is before the recording started" if sec < 0 else "this is after the recording ended")
        return When(sec, day_of(ts, anc), ts, note, "", outside)

    day, rest = split_day(s)
    if day is not None:
        if not rest:
            return When(None, error=f"add a time of day, e.g. day {day}, 4pm")
        tod = tod_seconds(rest)
        if tod is None:
            return When(None, error=f"can't read the time '{rest}' (try day {day}, 4pm or day {day}, 16:30)")
        if day < 1:
            return When(None, error="days start at 1 (day 1 is the date the recording started)")
        w = done(day0 + pd.Timedelta(days=day - 1, seconds=tod))
        if n_days is not None and day > n_days:
            w.note = f"this recording only has {_days_text(n_days, day0, end)}"
        return w

    if has_date(s):
        s2 = re.sub(r"(?i)\b([ap])\.m\.?", r"\1m", s).replace(",", " ")
        try:
            ts = pd.Timestamp(s2)
        except (ValueError, TypeError):
            return When(None, error=f"can't read '{s}' (try 11/25 4pm, or day 2, 4pm)")
        if not re.search(r"\d{4}", s2):
            ts = ts.replace(year=anc.year)
            if ts < anc - pd.Timedelta(days=183):
                ts = ts.replace(year=anc.year + 1)
            elif ts > anc + pd.Timedelta(days=183):
                ts = ts.replace(year=anc.year - 1)
        return done(ts)

    tod = tod_seconds(s)
    if tod is None:
        return When(None, error=f"can't read '{s}' (try 4pm, 4:30 PM, 16:30 or day 2, 4pm)")
    base = cs.normalize()
    if duration is None:
        ts = base + pd.Timedelta(seconds=tod)
        if (ts - cs).total_seconds() < -3600:
            ts += pd.Timedelta(days=1)
        return done(ts)
    cands = [base + pd.Timedelta(days=k, seconds=tod) for k in range(-1, int(float(duration) // 86400) + 3)]
    inside = [c for c in cands if after - 1.0 <= (c - cs).total_seconds() <= float(duration) + 1.0]
    if not inside:
        ts = base + pd.Timedelta(seconds=tod)
        if (ts - cs).total_seconds() < -3600:
            ts += pd.Timedelta(days=1)
        return done(ts)
    ts = inside[0]
    notes = []
    just_before = [c for c in cands if -3600.0 <= (c - cs).total_seconds() < after - 1.0]
    if just_before and after <= 0:
        notes.append(f"{_clock_txt(ts)} on day {day_of(just_before[-1], anc)} is before the recording started, "
                     f"so this is day {day_of(ts, anc)}")
    if len(inside) > 1:
        others = [day_of(c, anc) for c in inside[1:]]
        notes.append(f"{_clock_txt(ts)} is on {len(inside)} days of this recording and this is the first; "
                     + ("type " + " or ".join(f"day {d}, {s}" for d in others[:3])
                        + (" for the other one" if len(others) == 1 else " for the others")))
    return done(ts, ". ".join(n[0].upper() + n[1:] for n in notes))


def resolve_for(name, text, clock_start, duration=None, after=0.0):
    """resolve() for a loaded recording, on its timeline as loaded (before any crop), then moved onto the
    current one. Day numbers and 'the first 4 PM' therefore never change when the recording is cropped."""
    span = SPANS.get(str(name)) if name is not None else None
    if span and span[0] is not None and clock_start is not None:
        cs0, dur0 = pd.Timestamp(span[0]), span[1]
        shift = (cs0 - pd.Timestamp(clock_start)).total_seconds()
        w = resolve(text, cs0, dur0, after=(after - shift) if after else 0.0, anchor=cs0)
        if w.sec is not None:
            w.sec += shift
        return w
    return resolve(text, clock_start, duration, after)


def seconds(text, clock_start, duration=None, after=0.0, name=None):
    """Just the seconds (or None)."""
    return resolve_for(name, text, clock_start, duration, after).sec
