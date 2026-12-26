"""One list of events (food in, pup in, injection ...) for every graph in the app.

Each row of the table is an event: a name, a start, an optional end and the recording it belongs to (or all of
them). A start such as 11:30am or day 2, 4pm is a clock time; 1:30:00 is the time since the recording started.

An event marked on one recording is a real moment in time, so it is also drawn on every other recording (and FED
graph) that was running at that moment. An "All recordings" event given as time since start is placed on each
recording's own timeline.
"""
from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd
import streamlit as st

import timeparse as tp

ALL = "All recordings"
COLS = ["Event", "Start", "End", "Recording", "Colour"]
COLOURS = {"Red": "#dc2626", "Blue": "#2563eb", "Green": "#16a34a", "Purple": "#9333ea", "Orange": "#ea580c",
           "Pink": "#db2777", "Teal": "#0d9488", "Black": "#111827"}
_T, _V, _CUR, _INST, _OFF = "events_table", "events_ver", "events_cur", "_event_instances", "_event_crop_offset"
_REC, _NOTES = "events_recorded", "_events_import_notes"


def _hms(sec):
    sec = float(sec)
    sign = "-" if sec < 0 else ""
    sec = abs(sec)
    h, r = divmod(int(round(sec)), 3600)
    m, s = divmod(r, 60)
    return f"{sign}{h:02d}:{m:02d}:{s:02d}"


def parse_since_start(text):
    """'75', '1:15', '0:01:15', '1h30m' -> seconds since the recording started (or None)."""
    s = str(text or "").strip().lower().replace(" ", "")
    if not s:
        return None
    neg = s.startswith(("-", "−"))
    s = s.lstrip("-−")
    try:
        if ":" in s:
            v = 0.0
            for p in s.split(":"):
                v = v * 60 + float(p)
        elif any(c in s for c in "hms"):
            import re
            if not re.fullmatch(r"(?:[\d.]+[hms])+", s):
                return None
            v = sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"([\d.]+)([hms])", s))
        else:
            v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def is_clock(text):
    return tp.looks_like_clock(text)


def _blank(v):
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() in ("", "nan", "None")


# ---------------------------------------------------------------- table (session state) --------------------------

def _migrate(ss):
    """Events typed in older versions (sidebar boxes, group table) -> rows of the one table."""
    pend = ss.get("_pp_restore_widgets") or {}

    def get(k, d=None):
        return pend.get(k, ss.get(k, d))
    def as_clock(t):
        if _blank(t) or tp.looks_like_clock(t):
            return t
        sec = tp.tod_seconds(t)
        if sec is None:
            return t
        return (pd.Timestamp("2000-01-01") + pd.Timedelta(seconds=sec)).strftime("%I:%M:%S %p").lstrip("0")
    rows = []
    for i in range(int(get("num_events", 0) or 0)):
        clock = get(f"ev_timekind_{i}") == "Clock time"
        start = get(f"ev_clock_{i}" if clock else f"ev_start_hms_{i}", "")
        start = as_clock(start) if clock else start
        if _blank(start):
            continue
        end = (get(f"ev_clock_end_{i}" if clock else f"ev_end_hms_{i}", "")
               if get(f"ev_duration_{i}") else "")
        end = as_clock(end) if clock else end
        tr = get(f"ev_target_recordings_{i}") or [ALL]
        col = str(get(f"ev_color_{i}", "#dc2626")).lower()
        cname = next((k for k, v in COLOURS.items() if v == col), "Red")
        for rec in ([ALL] if ALL in tr else tr):
            rows.append({"Event": get(f"ev_name_{i}", f"Event {i + 1}"), "Start": start, "End": end or "",
                         "Recording": rec, "Colour": cname})
    old = ss.get("grp_events_cur", ss.get("grp_events_base"))
    if isinstance(old, pd.DataFrame):
        for _, r in old.iterrows():
            if _blank(r.get("time")):
                continue
            t = str(r.get("time"))
            t = as_clock(t) if str(r.get("time is") or "").startswith("Clock") else t
            rows.append({"Event": r.get("event") or "Event", "Start": t, "End": "",
                         "Recording": r.get("recording") or ALL, "Colour": "Red"})
    return pd.DataFrame(rows, columns=COLS)


def table():
    ss = st.session_state
    if _T not in ss:
        ss[_T] = _migrate(ss)
        ss[_V] = 0
    t = ss[_T]
    for c in COLS:
        if c not in t:
            t[c] = "" if c != "Colour" else "Red"
    return t[COLS]


def count():
    t = st.session_state.get(_CUR, table())
    return int(sum(not _blank(v) for v in t["Start"])) if len(t) else 0


def add(name, start, end="", recording=ALL, colour=None):
    """Add one event row (from the quick-add boxes or a click on a graph)."""
    ss = st.session_state
    cur = ss.get(_CUR, table())
    colour = colour or list(COLOURS)[len(cur) % len(COLOURS)]
    row = pd.DataFrame([{"Event": str(name).strip() or "Event", "Start": str(start).strip(),
                         "End": str(end or "").strip(), "Recording": recording or ALL, "Colour": colour}])
    ss[_T] = pd.concat([cur, row], ignore_index=True)[COLS]
    ss[_CUR] = ss[_T]
    ss[_V] = ss.get(_V, 0) + 1


def clock_text(recording, clock_start, sec):
    """A moment on a recording's graph -> 'day 1, 11:32:05 AM' (the form the table reads back)."""
    span = tp.SPANS.get(str(recording))
    anc = pd.Timestamp(span[0]) if span and span[0] is not None else tp.anchor_for(clock_start)
    ts = pd.Timestamp(clock_start) + pd.Timedelta(seconds=float(sec))
    return f"day {tp.day_of(ts, anc)}, {ts.strftime('%I:%M:%S %p').lstrip('0')}"


# ---------------------------------------------------------------- events saved by the recorder --------------------
# The recorder writes the events labelled during a recording into the file's header. They become ordinary rows of
# the table (so they can be edited or deleted), and the exact times stay in session state under "events_recorded":
# a row whose Start still reads as it was imported is placed at the exact time, not at the rounded one shown.

def plain(text, default="Event"):
    """A label or note as one line of plain text (line breaks and tabs become spaces)."""
    return re.sub(r"\s+", " ", str(text if text is not None else "")).strip() or default


def shown(sec):
    """Seconds since the start -> the text shown in the table: 0:01:00 (and -0:00:10 before the start)."""
    sec = float(sec)
    h, r = divmod(int(round(abs(sec))), 3600)
    return f"{'-' if sec < 0 and round(abs(sec)) else ''}{h}:{r // 60:02d}:{r % 60:02d}"


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def header_events(header, start_unix=None):
    """The events in a recording's header -> clean entries (exact seconds kept). Older files give [].

    `start_unix`: the clock time of the graphs' time 0, given when the graphs run on the PC clock. An event is
    then placed by its own clock time, so it stays on the right sample when the board's clock drifts from the
    PC clock or data was lost; otherwise by its sample count (start_s)."""
    evs = (header or {}).get("events")
    out = []
    if not isinstance(evs, list):
        return out
    fs = _num((header or {}).get("sampling_rate"))
    for e in evs:
        if not isinstance(e, dict):
            continue
        s = _num(e.get("start_s"))
        if s is None and fs and _num(e.get("sample")) is not None:
            s = _num(e.get("sample")) / fs
        if s is None:
            continue
        end = _num(e.get("end_s"))
        if end is None and fs and _num(e.get("end_sample")) is not None:
            end = _num(e.get("end_sample")) / fs
        raw_s = s
        if start_unix is not None and _num(e.get("unix")) is not None:
            if end is not None:
                end = _num(e.get("end_unix")) - start_unix if _num(e.get("end_unix")) is not None else \
                    end - s + _num(e.get("unix")) - start_unix
            s = _num(e.get("unix")) - start_unix
        if end is not None and end <= s:
            end = None
        colour = str(e.get("colour") or e.get("color") or "").strip().title()
        note = str(e.get("kind") or "").lower() == "note"
        out.append({"label": plain(e.get("label"), "Note" if note else "Event"), "start_s": s, "end_s": end,
                    "start": shown(s), "end": shown(end) if end is not None else "",
                    "colour": colour if colour in COLOURS else "Red", "in_gap": bool(e.get("in_gap")),
                    "kind": "note" if note else "event", "note": plain(e.get("note"), ""), "raw_s": raw_s})
    return out


def csv_events(path):
    """The recorder's <name>_events.csv (Event, Start, End, Recording, Colour; whole seconds) -> entries."""
    out = []
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return out
    df.columns = [str(c).strip() for c in df.columns]
    if not {"Event", "Start"} <= set(df.columns):
        return out
    for _, r in df.iterrows():
        s = parse_since_start(r.get("Start"))
        if s is None:
            continue
        end = parse_since_start(r.get("End", ""))
        end = end if end is not None and end > s else None
        colour = str(r.get("Colour", "")).strip().title()
        out.append({"label": plain(r.get("Event")), "start_s": float(s), "end_s": end, "start": shown(s),
                    "end": shown(end) if end is not None else "", "colour": colour if colour in COLOURS else "Red",
                    "in_gap": False, "kind": "event", "note": ""})
    return out


def _entry_key(e):
    """The same for an event however the graphs' time axis is set, so a second upload never adds it twice."""
    s = e.get("raw_s", e["start_s"])
    return f"{e['label']}|{s:.3f}|{'' if e['end_s'] is None else format(e['end_s'] - e['start_s'], '.3f')}"


def import_recorded(recording, header, csv_path=None, start_unix=None):
    """Put the events saved in a recording's file into the table, once. Returns how many rows were added.

    Uploading the same file again adds nothing: an event that was imported before (even if the row was edited or
    deleted since) is not added again, and neither is one that matches a row already typed in the table."""
    ss = st.session_state
    recording = str(recording)
    header = header or {}
    entries = header_events(header, _num(start_unix))
    notes = ss.setdefault(_NOTES, {})
    notes.pop(recording, None)
    left = int(_num(header.get("events_left_out")) or 0)
    if left > 0:
        extra = []
        if csv_path is not None:
            for c in csv_events(csv_path):
                if not any(c["label"] == e["label"] and abs(c["start_s"] - e.get("raw_s", e["start_s"])) <= 1.0
                           for e in entries):
                    extra.append(c)
        entries += extra
        msg = (f"{left} event(s) did not fit inside the recording file {recording}. "
               + (f"{len(extra)} of them were read from its _events.csv instead (to the whole second)."
                  if csv_path is not None else
                  "Upload its _events.csv file together with it and the missing ones are read from there."))
        notes[recording] = msg
    if not entries:
        return 0
    reg = ss.setdefault(_REC, {})
    known = reg.setdefault(recording, [])
    have = {k["key"] for k in known}
    cur = ss.get(_CUR, table())
    mine = cur[cur["Recording"].astype(str) == recording] if len(cur) else cur
    typed = [(plain(r["Event"]), parse_since_start(r["Start"])) for _, r in mine.iterrows()
             if not is_clock(r["Start"])]
    rows = []
    for e in entries:
        key = _entry_key(e)
        if key in have:
            continue
        have.add(key)
        known.append({**e, "key": key})
        if any(lbl == e["label"] and t is not None and abs(t - e["start_s"]) <= 1.0 for lbl, t in typed):
            continue
        rows.append({"Event": e["label"], "Start": e["start"], "End": e["end"], "Recording": recording,
                     "Colour": e["colour"]})
    if rows:
        ss[_T] = pd.concat([cur, pd.DataFrame(rows, columns=COLS)], ignore_index=True)[COLS]
        ss[_CUR] = ss[_T]
        ss[_V] = ss.get(_V, 0) + 1
    return len(rows)


def import_notes():
    """Things to tell the user about imported events (events that did not fit in a file's header)."""
    return list((st.session_state.get(_NOTES) or {}).values())


def _recorded(recording, label, start_text):
    """The imported event behind a table row, while its Start still reads as it was imported (else None)."""
    known = (st.session_state.get(_REC) or {}).get(str(recording)) or []
    hits = [k for k in known if k["start"] == str(start_text).strip()]
    return next((k for k in hits if k["label"] == label), hits[0] if hits else None)


# ---------------------------------------------------------------- resolving ---------------------------------------

def resolve(tab, names):
    """Table -> event instances on the recordings as loaded (before any crop), and problems to show.
    Instance: name, colour, owner (recording), sec/end (s since the owner's start), ts/ts_end (clock), shared."""
    out, bad = [], []
    if tab is None or tab.empty:
        return out, bad
    names = [str(n) for n in names]
    for i, row in tab.reset_index(drop=True).iterrows():
        start, end = row.get("Start"), row.get("End")
        if _blank(start):
            continue
        label = str(row.get("Event") or "").strip() or "Event"
        rec = str(row.get("Recording") or ALL)
        targets = names if rec.startswith("All") else [rec] if rec in names else []
        if not targets:
            bad.append(f"'{label}': the recording {rec} is not loaded")
            continue
        clock = is_clock(start)
        rec_ev = _recorded(rec, label, start) if not clock and not rec.startswith("All") else None
        colour = COLOURS.get(str(row.get("Colour")), str(row.get("Colour") or COLOURS["Red"]))
        if not str(colour).startswith("#"):
            colour = COLOURS["Red"]
        for r in targets:
            cs0, dur = tp.SPANS.get(r, (None, None))
            if clock:
                w = tp.resolve_for(r, start, cs0, dur)
                s, err = w.sec, w.error
                e = None
                if not _blank(end) and s is not None:
                    we = tp.resolve_for(r, end, cs0, dur, after=s + 0.001) if is_clock(end) else None
                    e = we.sec if we is not None else (s + parse_since_start(end)
                                                      if parse_since_start(end) is not None else None)
            else:
                s = parse_since_start(start)
                err = "" if s is not None else f"can't read '{start}' (try 11:30am, day 2, 4pm or 1:30:00)"
                e = None
                if not _blank(end) and s is not None:
                    e = parse_since_start(end) if not is_clock(end) else (
                        tp.resolve_for(r, end, cs0, dur, after=s + 0.001).sec if cs0 is not None else None)
                if rec_ev is not None and s is not None:   # imported: the exact time, not the rounded text
                    s = rec_ev["start_s"]
                    if rec_ev["end_s"] is not None and str(end).strip() == rec_ev["end"]:
                        e = rec_ev["end_s"]
            if s is None:
                bad.append(f"'{label}' at {start}: {err or 'not understood'}")
                break
            if e is not None and e <= s:
                bad.append(f"'{label}': the end {end} is not after the start, so no period is shaded")
                e = None
            ts = pd.Timestamp(cs0) + pd.Timedelta(seconds=s) if cs0 is not None else None
            out.append({"name": label, "color": colour, "owner": r, "sec": float(s),
                        "end": float(e) if e is not None else None, "ts": ts,
                        "ts_end": ts + pd.Timedelta(seconds=round(e - s, 3)) if ts is not None and e is not None else None,
                        "shared": not rec.startswith("All"), "clock": bool(clock), "row": i,
                        "recorded": rec_ev})
    return out, bad


def refresh(names, crop_offset=0.0):
    """Resolve the table for the loaded recordings; every graph then reads the result."""
    inst, bad = resolve(table() if _CUR not in st.session_state else st.session_state[_CUR], names)
    st.session_state[_INST] = inst
    st.session_state[_OFF] = float(crop_offset or 0.0)
    return inst, bad


def instances():
    return st.session_state.get(_INST, [])


def _as_drawn(e, x, xe):
    return {"name": e["name"], "start_sec": float(x), "end_sec": float(xe) if xe is not None else None,
            "start_hhmmss": _hms(max(x, 0)), "end_hhmmss": _hms(xe) if xe is not None else None,
            "color": e["color"], "alpha": 0.8, "shade_alpha": 0.16, "owner": e["owner"],
            "target_recordings": [ALL], "target_graphs": ["All graphs"]}


def for_recording(name, clock_start, t0=None, t1=None):
    """Events to draw on one recording's graph, in its current seconds (after any crop): its own events plus
    every event marked on another recording that falls while this one was running."""
    name = str(name)
    off = st.session_state.get(_OFF, 0.0)
    cs = pd.Timestamp(clock_start) if clock_start is not None else None
    if t0 is None or t1 is None:
        span = tp.SPANS.get(name)
        if span and span[0] is not None and cs is not None:
            a = (pd.Timestamp(span[0]) - cs).total_seconds()
            t0, t1 = a, a + float(span[1] or 0.0)
    out, seen = [], set()
    for e in instances():
        own = e["owner"] == name
        if e["ts"] is not None and cs is not None:
            x = (e["ts"] - cs).total_seconds()
            xe = (e["ts_end"] - cs).total_seconds() if e["ts_end"] is not None else None
        elif own:
            x = e["sec"] - off
            xe = e["end"] - off if e["end"] is not None else None
        else:
            continue
        if not own and not e["shared"]:
            continue
        if t0 is not None and t1 is not None and (x > t1 + 1 or (xe if xe is not None else x) < t0 - 1):
            continue
        if e.get("recorded") and xe is not None and t0 is not None and t1 is not None:
            x, xe = max(x, t0), min(xe, t1)   # a period cut by a snapshot: only the part inside the file
            if xe <= x:
                xe = None
        k = (e["name"], round(x))
        if k in seen:
            continue
        seen.add(k)
        out.append(_as_drawn(e, x, xe))
    return sorted(out, key=lambda d: d["start_sec"])


def for_clock(clock_start, t0, t1):
    """Events (any recording) that fall in [t0, t1] seconds after clock_start: for a FED graph with no recording."""
    if clock_start is None:
        return []
    cs = pd.Timestamp(clock_start)
    out, seen = [], set()
    for e in instances():
        if e["ts"] is None or not (e["shared"] or e["clock"]):
            continue
        x = (e["ts"] - cs).total_seconds()
        xe = (e["ts_end"] - cs).total_seconds() if e["ts_end"] is not None else None
        if x > t1 + 1 or (xe if xe is not None else x) < t0 - 1:
            continue
        k = (e["name"], round(x))
        if k not in seen:
            seen.add(k)
            out.append(_as_drawn(e, x, xe))
    return sorted(out, key=lambda d: d["start_sec"])


# ---------------------------------------------------------------- the editor --------------------------------------

def _when_text(e):
    if e["ts"] is None:
        return f"{_hms(e['sec'])} after start"
    span = tp.SPANS.get(e["owner"])
    anc = pd.Timestamp(span[0]) if span and span[0] is not None else e["ts"]
    multi = span and span[1] and tp.day_of(pd.Timestamp(span[0]) + pd.Timedelta(seconds=span[1]), anc) > 1

    def one(ts):
        ts = ts.round("s")
        t = ts.strftime("%I:%M %p").lstrip("0") if ts.second == 0 else ts.strftime("%I:%M:%S %p").lstrip("0")
        return (f"day {tp.day_of(ts, anc)}, " if multi else "") + t
    return one(e["ts"]) + (f" → {one(e['ts_end'])}" if e["ts_end"] is not None else "")


def _short(n):
    import re
    return re.sub(r"[-_ ]?\d{4}-\d{2}-\d{2}[-_ ]?\d{6}$", "", str(n)) or str(n)


def editor(names, key="ev"):
    """The events panel: quick-add boxes, the table of every event, and where each one lands."""
    ss = st.session_state
    tab = table()
    opts = [ALL] + [str(n) for n in names]
    with st.form(f"{key}_quick", clear_on_submit=True, border=False):
        c = st.columns([1.4, 1.2, 1.2, 1.8, 0.9], vertical_alignment="bottom")
        nm = c[0].text_input("Event", placeholder="Pup in", key=f"{key}_q_name")
        s = c[1].text_input("Start", placeholder="11:30am", key=f"{key}_q_start",
                            help="A clock time (11:30am, 4:15:30 PM, day 2, 4pm) or the time since the recording "
                                 "started (1:30:00 or 90m).")
        e = c[2].text_input("End (optional)", placeholder="12:00pm", key=f"{key}_q_end",
                            help="Fill this in to shade a period, e.g. pup in from 11:30am to 12:00pm.")
        r = c[3].selectbox("Recording", opts, key=f"{key}_q_rec",
                           help="All recordings, or the one it happened in. An event on one recording also shows on "
                                "every recording and FED graph running at that moment.")
        go_ = c[4].form_submit_button("➕ Add", type="primary", width="stretch")
    if go_:
        if not str(s).strip():
            st.warning("Type a start time, e.g. 11:30am.")
        else:
            add(nm or "Event", s, e, r)
            st.rerun()

    k = f"{key}_table_{ss.get(_V, 0)}"
    if k not in ss and _CUR in ss:
        tab = ss[_T] = ss[_CUR][COLS]
    if len(tab):
        ed = st.data_editor(
            tab, key=k, num_rows="dynamic", hide_index=True, width="stretch",
            column_config={
                "Event": st.column_config.TextColumn("Event", required=True, width="small"),
                "Start": st.column_config.TextColumn("Start", width="small",
                                                     help="11:30am, day 2, 4pm, or 1:30:00 since the start"),
                "End": st.column_config.TextColumn("End", width="small", help="Optional: shades a period"),
                "Recording": st.column_config.SelectboxColumn("Recording", options=opts, required=True, default=ALL),
                "Colour": st.column_config.SelectboxColumn("Colour", options=list(COLOURS), default="Red",
                                                           width="small"),
            })
        ss[_CUR] = ed[COLS]
    else:
        ss[_CUR] = tab
        st.caption("No events yet. Add one above, or turn on **📍 Add event** above any graph and click the moment.")


def summary(where=None):
    """One line per event: when it is and how many recordings show it."""
    where = where or st
    inst = instances()
    if not inst:
        return
    by_row = {}
    for e in inst:
        by_row.setdefault(e["row"], []).append(e)
    lines = []
    for _, es in sorted(by_row.items()):
        e = es[0]
        def _inside(x):
            cs0, dur = tp.SPANS.get(x["owner"], (None, None))
            return cs0 is None or dur is None or (
                x["sec"] <= float(dur) + 1 and (x["end"] if x["end"] is not None else x["sec"]) >= -1)
        shown = {x["owner"] for x in es if _inside(x)}
        if e["shared"]:
            for n, (cs0, dur) in tp.SPANS.items():
                if cs0 is not None and e["ts"] is not None and \
                        0 <= (e["ts"] - pd.Timestamp(cs0)).total_seconds() <= float(dur or 0):
                    shown.add(n)
        dot = f"<span style='color:{e['color']}'>●</span>"
        where_ = (_short(next(iter(shown))) if len(shown) == 1 else f"{len(shown)} recordings" if shown
                  else "no recording (it is outside every recording)")
        if len({_when_text(x) for x in es}) > 1:
            when = "at that clock time in each recording" if e["clock"] else f"{_hms(e['sec'])} after each start"
        else:
            when = _when_text(e)
        rec_ev = e.get("recorded") or {}
        extra = ""
        if rec_ev.get("note"):
            extra += f" · <i>{html.escape(rec_ev['note'])}</i>"
        if rec_ev.get("in_gap"):
            extra += " · <span style='color:#b45309'>⚠ data was lost at this moment</span>"
        lines.append(f"{dot} <b>{html.escape(e['name'])}</b>: {when} · on {html.escape(where_)}{extra}")
    where.markdown("<div style='font-size:0.88rem;line-height:1.55'>" + "<br>".join(lines) + "</div>",
                   unsafe_allow_html=True)
