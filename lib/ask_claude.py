"""Ask Claude: hand the loaded analysis to claude.ai, with no API key.

The panel writes a plain-text summary of what is loaded (recordings, processing settings, summary numbers,
FED3 feeding, marked events, what is on screen) and opens claude.ai in a new browser tab with that summary and
the user's question already typed in. The user chats there with their own Claude account. Nothing is sent
from this app: the text only leaves the computer when the user presses send in Claude.

Everything about AI in the app is in this one file plus `_ask_claude_panel` in app.py, so it is easy to leave
out of a version that should have none.
"""
from __future__ import annotations

import math
import urllib.parse

import numpy as np
import pandas as pd
import streamlit as st

import fed3
import graph_tools as gt

CLAUDE_NEW_CHAT = "https://claude.ai/new"
URL_TEXT_LIMIT = 6000      # characters of prompt put in the link; longer prompts are shortened in the link only
MAX_RECORDINGS = 24        # recordings described one by one; the rest are counted
SIGNALS = (("dF/F", ("dF/F (%)", "dF/F (ratio)")), ("z-score", ("z-score (dF/F)",)))

RULES = """How to answer:
- Use only the numbers given here or in files I attach. If something is not here, say what you would need \
(I can paste a table or attach a CSV or screenshot from the app).
- Keep what the data show separate from interpretation. Do not claim causation from correlation.
- The 405 nm channel is the control: a low 405 fit R² means the motion correction removed little, not that \
there was little motion.
- For several animals the animal is the unit (n = animals), and small samples should be called small.
- FED3 gaps mean "not logged", not "not eating"."""

INTRO = ("I am analysing fibre photometry data (pyPhotometry, 465 nm GCaMP with a 405 nm isosbestic control) "
         "and FED3 feeding data in the Sweeney lab's PyPhotometry Analysis app. The app's pipeline follows "
         "Douglass et al. 2025 (Cell Metabolism): fit the 405 to the 465, subtract it, divide by the baseline "
         "F0 to get dF/F, then z-score. Below is a summary of what I have loaded.")


def _r(x, sig=4):
    """A number rounded to `sig` significant figures, or None when it is missing."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    if x == 0:
        return 0
    v = round(x, max(sig - int(math.floor(math.log10(abs(x)))) - 1, 0))
    return int(v) if float(v).is_integer() else v


def _when(sec, clock_start):
    s = "rec " + gt.fmt_hms(float(sec), 0)
    if clock_start is not None:
        s = gt.fmt12(clock_start + pd.Timedelta(seconds=float(sec)), 0) + " (" + s + ")"
    return s


def _signal_line(df, roi, label, kinds, clock_start):
    types = gt.panel_types(df, roi)
    kind = next((k for k in kinds if k in types), None)
    if kind is None:
        return None
    t, y, unit, _ = gt._panel_series(df, roi, kind, 0.0)
    ok = np.isfinite(t) & np.isfinite(y)
    if not ok.any():
        return None
    t, y = t[ok], y[ok]
    hi, lo = int(np.argmax(y)), int(np.argmin(y))
    u = f" {unit}" if unit and unit != "z" else ""
    line = (f"  {label}: mean {_r(y.mean())}{u}, SD {_r(y.std(ddof=1)) if y.size > 1 else 'n/a'}, "
            f"median {_r(np.median(y))}; max {_r(y[hi])} at {_when(t[hi], clock_start)}; "
            f"min {_r(y[lo])} at {_when(t[lo], clock_start)}")
    if y.size > 10 and t[-1] > t[0]:
        line += f"; linear trend {_r(np.polyfit((t - t[0]) / 3600.0, y, 1)[0])} per hour"
    return line


def _animal_of(i, res, fed, fed_map):
    a = (fed_map or {}).get(i)
    if a in (None, "(none)"):
        sid = (res.get("settings") or {}).get("subject_ID", "")
        a = (fed3.guess_animal(res["name"], fed.animals, sid) if fed is not None else None) \
            or fed3.animal_from_name(res["name"]) or fed3.animal_from_name(sid)
    return a


def _recording_lines(i, res, roi, fed, fed_map, groups):
    name = str(res["name"])
    df, s = res["df"], (res.get("settings") or {})
    cs = gt.clock_start_of(df, s)
    t = pd.to_numeric(df["time_sec"], errors="coerce")
    head = [f"length {gt.fmt_hms(float(t.max() - t.min()), 0)}"]
    if cs is not None:
        head.insert(0, f"starts {gt.fmt12(cs + pd.Timedelta(seconds=float(t.min())), 0)}")
    animal = _animal_of(i, res, fed, fed_map)
    if animal:
        head.append(f"animal {animal}")
    if (groups or {}).get(name):
        head.append(f"group {groups[name]}")
    L = [f"- {name}: " + "; ".join(head)]
    bits = []
    for key, text in (("pipeline", "pipeline {}"), ("fit_method", "405 fit {}"), ("baseline_method", "baseline {}"),
                      ("f0_method", "F0 {}"), ("zscore_mode", "z-score {}"), ("lowpass_hz", "low-pass {} Hz"),
                      ("sampling_rate_hz", "{} Hz sampling")):
        v = s.get(key)
        if v not in (None, ""):
            bits.append(text.format(_r(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v))
    if _r(s.get("fit_R2")) is not None:
        bits.append(f"405 fit R² {_r(s['fit_R2'], 3)}")
    if s.get("fit_slope_clamped"):
        bits.append("405 slope was negative and clamped")
    if bits:
        L.append("  processing: " + "; ".join(bits))
    for label, kinds in SIGNALS:
        line = _signal_line(df, roi, label, kinds, cs)
        if line:
            L.append(line)
    for w in list(s.get("warnings") or [])[:3]:
        L.append(f"  warning: {str(w)[:200]}")
    return L


def build_context(results, fed, roi, view=None, fed_map=None, sessions=None, pellet_mg=None, groups=None,
                  events=None):
    """Plain-text summary of the loaded data and of what is on screen."""
    results = list(results or [])
    fed = fed if (fed is not None and not fed.events.empty) else None
    L = [f"ROI: {roi}."]
    if results:
        L.append(f"PHOTOMETRY RECORDINGS ({len(results)}):")
        for i, r in enumerate(results[:MAX_RECORDINGS]):
            try:
                L.extend(_recording_lines(i, r, roi, fed, fed_map, groups))
            except Exception as e:  # one odd recording must not hide the rest
                L.append(f"- {r.get('name')}: (could not summarise: {e})")
        if len(results) > MAX_RECORDINGS:
            L.append(f"- ... and {len(results) - MAX_RECORDINGS} more recordings not listed.")
    else:
        L.append("No photometry recording loaded.")
    if fed is not None:
        if sessions is None and not fed.sessions.empty:
            sessions = [x for x in fed.sessions["session"] if not str(x).lower().startswith("test")]
        mg = pellet_mg or fed3.PELLET_MG_DEFAULT
        L.append(f"FED3 FEEDING DATA (pellet mass {_r(mg)} mg; sessions used: "
                 f"{', '.join(map(str, sessions or [])) or 'all'}):")
        for an in fed.animals:
            try:
                n = len(fed.times(an, "pellet", sessions))
                cov = fed.coverage_of(an, sessions)
                segs = "; ".join(f"{c.start:%m-%d} {gt.fmt12(c.start, 0, False, False)} to "
                                 f"{c.stop:%m-%d} {gt.fmt12(c.stop, 0, False, False)}" for c in cov.itertuples())
                L.append(f"- {an}: {n} pellets ({_r(n * mg / 1000.0)} g); FED logging {segs or 'unknown'}")
            except Exception as e:
                L.append(f"- {an}: (could not summarise: {e})")
    else:
        L.append("No FED3 data loaded.")
    evs = [(n, sec, lab) for n, v in (events or {}).items() for sec, lab in (v or [])]
    if evs:
        L.append("EVENTS I MARKED (recording: label at recording time): " + "; ".join(
            f"{n}: {lab} at {gt.fmt_hms(float(sec), 1)}" for n, sec, lab in evs[:40])
            + (" ..." if len(evs) > 40 else ""))
    shown = {k: v for k, v in (view or {}).items() if v not in (None, "", [], {})}
    if shown:
        L.append("ON SCREEN NOW: " + "; ".join(f"{k} = {v}" for k, v in shown.items()))
    return "\n".join(L)


def build_prompt(question, context):
    q = (question or "").strip() or "(I will type my question next. For now, just tell me you have read this.)"
    return f"{INTRO}\n\n{context}\n\n{RULES}\n\nMY QUESTION: {q}"


def claude_url(prompt, limit=URL_TEXT_LIMIT):
    """(link that opens a new Claude chat with the prompt typed in, True when the prompt had to be shortened).

    Browsers and servers refuse very long links, so a long summary is cut in the link and the question is kept.
    """
    shortened = len(prompt) > limit
    if shortened:
        marker = "\n\nMY QUESTION: "
        body, _, q = prompt.rpartition(marker)
        tail = ("\n[The summary was cut to fit in a link. I can paste the full summary from the app.]"
                + marker + q[:1500])
        prompt = body[:max(limit - len(tail), 0)] + tail
    return CLAUDE_NEW_CHAT + "?q=" + urllib.parse.quote(prompt, safe=""), shortened


def render_panel(results, fed, roi, view=None, fed_map=None, sessions=None, pellet_mg=None, groups=None,
                 events=None):
    """The Ask Claude panel. Call once per page run."""
    with st.container(key="claude-panel"):
        with st.expander("Ask Claude", expanded=False):
            _panel(results, fed, roi, view, fed_map, sessions, pellet_mg, groups, events)


@st.fragment
def _panel(results, fed, roi, view, fed_map, sessions, pellet_mg, groups, events):
    st.caption("Opens Claude (claude.ai) in a new tab with a summary of what is loaded here and your question "
               "already typed in. You use your own Claude account, a free one works, and no key or password "
               "is needed in this app. Nothing is sent until you press send in Claude.")
    question = st.text_area("Your question", key="claude_question", height=80,
                            placeholder="e.g. Is the rise after the meal real, or could it be motion?")
    context = build_context(results, fed, roi, view=view, fed_map=fed_map, sessions=sessions,
                            pellet_mg=pellet_mg, groups=groups, events=events)
    prompt = build_prompt(question, context)
    url, shortened = claude_url(prompt)
    st.link_button("Open Claude with this summary", url, type="primary", icon=":material/open_in_new:")
    if shortened:
        st.info("The summary is too long for a link, so the link carries a shortened one. To give Claude all "
                "of it, copy the full text below and paste it into the chat.")
    with st.expander("See or copy what will be sent"):
        st.caption("Use the copy button at the top right of the box. You can paste this into any Claude chat, "
                   "including the Claude desktop app.")
        st.code(prompt, language=None, wrap_lines=True, height=320)
    st.caption("For questions about a graph or a table, attach a screenshot or a downloaded CSV in the Claude "
               "chat. Claude only sees what you send it.")
