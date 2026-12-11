"""The "Linear maze" display: every mouse's pup-retrieval trials laid over each other."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import graph_tools as gt
import linear_maze as lm
import theme as th

TRIAL_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#7c3aed", "#65a30d"]
CHOW_COLOR = "#6b7280"
DASH = {"retrieved": "solid", "not_retrieved": "dash", "partial": "dot", "": "dashdot"}
SHOW = ["All trials", "Retrieved only", "Not retrieved only"]
ORDER = ["Mouse", "Trial", "Outcome"]
OUTCOME_RANK = {"retrieved": 0, "partial": 1, "not_retrieved": 2, "": 3}


def _trial_rank(trial):
    try:
        return int(trial)
    except (TypeError, ValueError):
        return 10_000

MARK = {"start_s": ("diamond", "door opens"), "reach_s": ("triangle-up", "reaches the pup"),
        "end_s": ("circle", "retrieved")}


@st.cache_data(show_spinner=False)
def _load(path, mtime, size):
    p = Path(path)
    try:
        if p.suffix.lower() == ".csv":
            shape = lm.table_shape(p)
            if shape == "events":
                return "csv", lm.read_events_csv(p), []
            if shape == "wide":
                df, msgs = lm.read_wide_csv(p)
                return "book", df, msgs
            return "table", lm.read_table_csv(p), []
        df, msgs = lm.read_workbook(p)
        return "book", df, msgs
    except ImportError:
        return "error", None, [f"{p.name}: reading Excel workbooks needs the 'openpyxl' package "
                               "(restart the app once so it installs, or use the CSV)."]
    except Exception as e:
        return "error", None, [f"{p.name}: could not be read ({e})."]


COLOUR_BY = ["Outcome", "Trial order (one hue, light to dark)", "Trial (separate colours)"]
OUTCOME_COLORS = {"retrieved": "#0072B2", "not_retrieved": "#D55E00", "partial": "#E69F00", "": "#9aa3ad"}
MEAN_COLORS = {"retrieved": "#00344f", "not_retrieved": "#6e2f00"}
LAYOUT = ["Trials overlaid", "Retrieved and not retrieved side by side"]
SECTIONS = ["Trials overlaid", "Door to trial end", "First success vs failures", "Retrieval", "Slopes"]
RAMP = ((158, 202, 225), (8, 48, 107))
COND_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6b7280"]


def _color(trial, outcome="", scheme=None, n_trials=4):
    """Line colour of one trial under the chosen scheme."""
    if str(trial).lower() == "chow":
        return CHOW_COLOR
    if scheme in (None, COLOUR_BY[0]):
        return OUTCOME_COLORS.get(outcome, OUTCOME_COLORS[""])
    try:
        k = int(trial)
    except ValueError:
        return TRIAL_COLORS[-1]
    if scheme == COLOUR_BY[1]:
        f = (k - 1) / max(n_trials - 1, 1)
        f = min(max(f, 0.0), 1.0)
        return "#%02x%02x%02x" % tuple(int(round(a + (b - a) * f)) for a, b in zip(*RAMP))
    return TRIAL_COLORS[(k - 1) % len(TRIAL_COLORS)]


def _trial_label(r):
    if r["kind"] == "chow":
        return "Chow"
    mark = {"retrieved": "✓", "not_retrieved": "✕", "partial": "~"}.get(r["outcome"], "?")
    return f"{r['trial']} {mark}"


def _signals(result, roi):
    df = result["df"]
    t = df["time_sec"].to_numpy(float)
    if f"{roi}_dFF" in df.columns:
        dff = df[f"{roi}_dFF"].to_numpy(float)
    elif f"{roi}_dFF_percent" in df.columns:
        dff = df[f"{roi}_dFF_percent"].to_numpy(float) / 100.0
    else:
        return None
    if f"{roi}_z_dFF" in df.columns:
        z = df[f"{roi}_z_dFF"].to_numpy(float)
    else:
        sd = np.nanstd(dff, ddof=1)
        z = (dff - np.nanmean(dff)) / sd if sd > 0 else np.full(len(dff), np.nan)
    return t, dff, z


def table_mapping(name, df):
    """(mapping, time unit) for an event table with its own column names: what the person chose in
    the column-mapping step, otherwise the guess from the column names."""
    saved = (st.session_state.get("mz_maps") or {}).get(name)
    guess = lm.guess_mapping(df.columns, df)
    if not saved:
        return guess, lm.TIME_UNITS[0]
    mp = {r: (c if c in df.columns else None) for r, c in saved["mapping"].items()}
    return {r: mp.get(r) for r in lm.ROLES}, saved.get("unit", lm.TIME_UNITS[0])


def _mapping_step(files):
    """One expander per event table whose columns are not the app's own: pick which column is what."""
    ss = st.session_state
    for f in files:
        p = Path(f)
        if not p.exists() or p.suffix.lower() != ".csv":
            continue
        kind, df, _ = _load(str(p), p.stat().st_mtime, p.stat().st_size)
        if kind != "table":
            continue
        mp, unit = table_mapping(p.name, df)
        miss = lm.mapping_problems(mp)
        fk = hashlib.md5(p.name.encode()).hexdigest()[:8]
        with st.expander(f"Columns of this file: {p.name}" + (" (needs a choice)" if miss else " (matched "
                         "automatically, change if wrong)"), expanded=bool(miss)):
            st.caption("This table does not use the app's own column names. Say which column holds what; "
                       "everything else follows. One row per trial; any number of trials per mouse.")
            opts = ["(none)"] + [str(c) for c in df.columns]
            new = {}
            cols = st.columns(5)
            for i, role in enumerate(lm.ROLES):
                cur = mp.get(role)
                pick = cols[i % 5].selectbox(lm.ROLE_LABEL[role], opts, index=opts.index(cur) if cur in opts else 0,
                                             key=f"mz_map_{fk}_{role}")
                new[role] = None if pick == "(none)" else pick
            u = st.selectbox("Times are written as", lm.TIME_UNITS, index=lm.TIME_UNITS.index(unit),
                             key=f"mz_map_{fk}_unit",
                             help="Auto: minutes:seconds when a time contains ':', otherwise seconds from "
                                  "the start of the recording.")
            if new != mp or u != unit:
                ss.setdefault("mz_maps", {})[p.name] = {"mapping": new, "unit": u}
                st.rerun()
            st.dataframe(df.head(5), hide_index=True, width="stretch")


def events_for(results, files, extra=()):
    """(events, messages) for the loaded recordings from the staged event files."""
    names = [r["name"] for r in results]
    csvs, books, msgs = [], [], []
    for f in list(files) + list(extra):
        p = Path(f)
        if not p.exists():
            continue
        kind, df, m = _load(str(p), p.stat().st_mtime, p.stat().st_size)
        msgs += m
        if kind == "csv":
            csvs.append(df)
        elif kind == "book":
            books.append(df)
        elif kind == "table":
            mp, unit = table_mapping(p.name, df)
            miss = lm.mapping_problems(mp)
            if miss:
                msgs.append(f"{p.name}: choose the column for " + " and ".join(miss)
                            + " under 'Columns of this file' below.")
                continue
            rows, m = lm.apply_mapping(df, mp, unit, source=p.name)
            msgs += m
            named = rows[rows["recording"] != ""]
            if len(named):
                csvs.append(named.drop(columns=["sheet", "sheet_date", "mouse_label"]))
            books.append(rows.drop(columns=["recording"]))
    ev, m = lm.assign(csvs, books, names)
    msgs += m
    if len(ev):
        order = {n: i for i, n in enumerate(sorted(
            set(ev["recording"]), key=lambda n: (lm.recording_date(n), lm.mouse_key(n)[0] or "",
                                                 lm.mouse_key(n)[1] or 0, n)))}
        ev = ev.assign(_o=ev["recording"].map(order)).sort_values("_o", kind="stable").drop(columns="_o")
        ev = ev.reset_index(drop=True)
    durations = {r["name"]: float(r["df"]["time_sec"].max()) for r in results}
    return lm.validate(ev, durations), msgs


def as_file_events(ev):
    """Maze trials as the app's shaded event spans: {recording: [{'label','start','end'}]}."""
    out = {}
    for r in ev.itertuples():
        if not np.isfinite(r.start_s):
            continue
        if r.kind == "chow":
            lab, end = "Chow drop", None
        else:
            lab = f"Pup trial: {lm.OUTCOME_LABEL.get(r.outcome, 'trial').lower()}"
            end = float(r.end_s) if np.isfinite(r.end_s) and r.end_s > r.start_s else None
        out.setdefault(r.recording, []).append({"label": lab, "start": float(r.start_s), "end": end})
    return out


def _upload_extra():
    ss = st.session_state
    ss.setdefault("mz_up_gen", 0)
    up = st.file_uploader("Add an event file", type=["csv", "xlsx", "xlsm"], accept_multiple_files=True,
                          key=f"mz_up_{ss['mz_up_gen']}",
                          help=f"The lab workbook (.xlsm/.xlsx) or a {lm.CSV_NAME}. It is matched to the "
                               "recordings already loaded. You can also put it in the ZIP with the .ppd files.")
    if up:
        d = ss.get("mz_dir")
        if not d or not Path(d).exists():
            d = ss["mz_dir"] = tempfile.mkdtemp(prefix="maze_")
        for f in up:
            dst = Path(d) / Path(f.name).name
            dst.write_bytes(f.getbuffer())
            ss.setdefault("mz_extra", {})[f.name] = str(dst)
        ss["mz_up_gen"] += 1
        st.rerun()
    extra = {k: v for k, v in ss.get("mz_extra", {}).items() if Path(v).exists()}
    if extra and st.button(f"Remove {len(extra)} added event file(s)", key="mz_rm"):
        ss["mz_extra"] = {}
        st.rerun()
    return list(extra.values())


def _editor(ev):
    """The trial table, editable. -> the table to analyse."""
    sig = hashlib.md5(pd.util.hash_pandas_object(ev[lm.EVENT_COLS], index=False).values.tobytes()).hexdigest()[:10]
    n_check = int((ev["check"] != "").sum())
    with st.expander(f"Event times: {ev['recording'].nunique()} recording(s), "
                     f"{int((ev['kind'] == 'pup').sum())} pup trials"
                     + (f", {n_check} to check" if n_check else ""), expanded=bool(n_check)):
        st.caption("Seconds from the start of each recording. Edit a time or an outcome here to correct it; the "
                   "graphs follow. *as entered* shows the sheet's own cells (door | reach | retrieved).")
        show = ev[lm.EVENT_COLS].copy()
        for c, lab in (("start_s", "start"), ("reach_s", "reach"), ("end_s", "end")):
            show.insert(show.columns.get_loc(c) + 1, lab, [lm.mmss(v) for v in show[c]])
        edited = st.data_editor(
            show, key=f"mz_ed_{sig}", hide_index=True, width="stretch", num_rows="fixed",
            disabled=["recording", "trial", "kind", "check", "as_entered", "start", "reach", "end"],
            column_config={
                "start_s": st.column_config.NumberColumn("door / chow (s)", min_value=0.0, step=1.0),
                "reach_s": st.column_config.NumberColumn("reach (s)", min_value=0.0, step=1.0),
                "end_s": st.column_config.NumberColumn("retrieved / end (s)", min_value=0.0, step=1.0),
                "start": st.column_config.TextColumn("m:ss", width="small"),
                "reach": st.column_config.TextColumn("m:ss", width="small"),
                "end": st.column_config.TextColumn("m:ss", width="small"),
                "outcome": st.column_config.SelectboxColumn("outcome", options=lm.OUTCOMES),
            })
        out = ev.copy()
        for c in ("mouse", "condition", "start_s", "reach_s", "end_s", "outcome", "note"):
            out[c] = edited[c].to_numpy()
        for c in ("start_s", "reach_s", "end_s"):
            out[c] = pd.to_numeric(out[c], errors="coerce")
        for c in ("mouse", "condition", "outcome", "note"):
            out[c] = out[c].fillna("").astype(str)
        gt.download_button("Download these events as CSV", lambda: gt.csv_bytes(lm.to_csv_table(out)),
                           file_name=lm.CSV_NAME, mime="text/csv", key="mz_dl_events",
                           help="Put this file in the folder with the .ppd files; zipping that folder then "
                                "loads recordings and trials together.")
    return out


def _passes(row, show):
    if row["kind"] == "chow":
        return False
    if show == SHOW[1]:
        return row["outcome"] == "retrieved"
    if show == SHOW[2]:
        return row["outcome"] == "not_retrieved"
    return True


def _figure(grid, rows, title, ylab, xlab, yr, h, n_smooth, show_mean, marks, align_col,
            scheme=None, dashed=False, n_trials=4):
    fig = go.Figure()
    for r in rows:
        y = lm.smooth(r["y"], n_smooth)
        col = _color(r["trial"], r["outcome"], scheme, n_trials)
        name = ("Chow" if r["kind"] == "chow" else f"Trial {r['trial']}") + (
            f" · {lm.OUTCOME_LABEL.get(r['outcome'], '').lower()}" if r["kind"] != "chow" else "")
        fig.add_trace(go.Scatter(x=grid, y=y, mode="lines", name=name, legendgroup=name,
                                 line=dict(color=col, width=1.5,
                                           dash=DASH.get(r["outcome"], "solid") if dashed else "solid"),
                                 hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + name + "</extra>"))
        if marks:
            for k, (sym, what) in MARK.items():
                x = r["rel"].get(k)
                if k == align_col or x is None or not np.isfinite(x) or x < grid[0] or x > grid[-1]:
                    continue
                if k == "end_s" and r["kind"] == "chow":
                    continue
                if k == "end_s" and r["outcome"] != "retrieved":
                    sym, what = "x", "trial ends, " + lm.OUTCOME_LABEL.get(r["outcome"], "").lower()
                yy = np.interp(x, grid, np.where(np.isfinite(y), y, np.nan))
                fig.add_trace(go.Scatter(x=[x], y=[yy], mode="markers", legendgroup=name, showlegend=False,
                                         marker=dict(symbol=sym, size=10, color=col,
                                                     line=dict(color="#ffffff", width=1.2)),
                                         hovertemplate=f"{name}: {what} at %{{x:.0f}} s<extra></extra>"))
    if show_mean and len(rows) > 1:
        m = lm.smooth(np.nanmean(np.vstack([r["y"] for r in rows]), axis=0), n_smooth)
        fig.add_trace(go.Scatter(x=grid, y=m, mode="lines", name=f"Mean of {len(rows)}",
                                 line=dict(color="#111827", width=2),
                                 hovertemplate="%{x:.1f} s: %{y:.2f}<extra>mean</extra>"))
    fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
    th.style_figure(fig, height=h)
    fig.update_layout(title=dict(text=title, font=dict(size=14)), hovermode="closest",
                      legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.0, x=0, font=dict(size=11)),
                      margin=dict(l=58, r=14, t=44, b=128))
    fig.update_xaxes(title_text=xlab, range=[grid[0], grid[-1]])
    fig.update_yaxes(title_text=ylab, range=yr)
    return fig


def _split_figure(grid, rows, title, ylab, xlab, yr, h, n_smooth, show_mean, marks, align_col, fit_x):
    """One mouse, two panels on one y-axis: retrieved trials left, not retrieved right."""
    groups = [("retrieved", "Retrieved", [r for r in rows if r["kind"] != "chow" and r["outcome"] == "retrieved"]),
              ("not_retrieved", "Not retrieved",
               [r for r in rows if r["kind"] != "chow" and r["outcome"] != "retrieved"])]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.035,
                        subplot_titles=[f"{lab} ({len(g)} trial{'s' if len(g) != 1 else ''})"
                                        for _, lab, g in groups])
    for ci, (key, lab, g) in enumerate(groups, start=1):
        xmax = grid[-1]
        if fit_x and g:
            last = [max([v for v in r["rel"].values() if np.isfinite(v)] or [0.0]) for r in g]
            xmax = float(min(grid[-1], max(max(last) + 15.0, 20.0)))
        for r in g:
            y = lm.smooth(r["y"], n_smooth)
            col = OUTCOME_COLORS.get(r["outcome"], OUTCOME_COLORS[""]) if r["outcome"] != "not_retrieved" \
                else OUTCOME_COLORS["not_retrieved"]
            name = f"Trial {r['trial']} · {lm.OUTCOME_LABEL.get(r['outcome'], '').lower()}"
            fig.add_trace(go.Scatter(x=grid, y=y, mode="lines", name=name, showlegend=False, opacity=0.9,
                                     line=dict(color=col, width=1.4),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + name + "</extra>"),
                          row=1, col=ci)
            if marks:
                for k, (sym, what) in MARK.items():
                    x = r["rel"].get(k)
                    if k == align_col or x is None or not np.isfinite(x) or x < grid[0] or x > xmax:
                        continue
                    if k == "end_s" and r["outcome"] != "retrieved":
                        sym, what = "x", "trial ends, " + lm.OUTCOME_LABEL.get(r["outcome"], "").lower()
                    yy = np.interp(x, grid, np.where(np.isfinite(y), y, np.nan))
                    fig.add_trace(go.Scatter(x=[x], y=[yy], mode="markers", showlegend=False,
                                             marker=dict(symbol=sym, size=9, color=col,
                                                         line=dict(color="#ffffff", width=1.2)),
                                             hovertemplate=f"{name}: {what} at %{{x:.0f}} s<extra></extra>"),
                                  row=1, col=ci)
        if show_mean and len(g) > 1:
            m = lm.smooth(np.nanmean(np.vstack([r["y"] for r in g]), axis=0), n_smooth)
            fig.add_trace(go.Scatter(x=grid, y=m, mode="lines", name=f"Mean, {lab.lower()}", showlegend=False,
                                     line=dict(color=MEAN_COLORS[key], width=2.2),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>mean of " + str(len(g))
                                                   + "</extra>"), row=1, col=ci)
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"), row=1, col=ci)
        if not g:
            fig.add_annotation(text="no trials", showarrow=False, font=dict(color="#94a3b8", size=13),
                               xref=f"x{ci if ci > 1 else ''} domain", yref=f"y{ci if ci > 1 else ''} domain",
                               x=0.5, y=0.5)
    th.style_figure(fig, height=h, showlegend=False)
    for ci, (key, lab, g) in enumerate(groups, start=1):
        xmax = grid[-1]
        if fit_x and g:
            last = [max([v for v in r["rel"].values() if np.isfinite(v)] or [0.0]) for r in g]
            xmax = float(min(grid[-1], max(max(last) + 15.0, 20.0)))
        fig.update_xaxes(title_text=xlab if ci == 1 else "", range=[grid[0], xmax], row=1, col=ci)
    fig.update_yaxes(range=yr)
    fig.update_yaxes(title_text=ylab, row=1, col=1)
    fig.update_layout(title=dict(text=title, font=dict(size=14)), hovermode="closest",
                      margin=dict(l=58, r=14, t=70, b=54))
    for k, a in enumerate(fig.layout.annotations[:2]):
        a.update(font=dict(size=12, color=OUTCOME_COLORS[groups[k][0]]))
    return fig


def render(results, roi, files, config=None, height_mult=1.0):
    ss = st.session_state
    st.subheader("Linear maze analysis")
    th.explain("About this view",
               "Each mouse gets one graph. Every pup trial is cut out of the recording, lined up on the moment "
               "you choose (door opening, reaching the pup, or retrieval) and drawn on the same time and "
               "signal axes, so the trials lie over each other.\n\n"
               "**Event times** come from the lab's event workbook or from a `linear_maze_events.csv` "
               "uploaded with the recordings (inside the same ZIP is easiest). They are minutes:seconds from "
               "the start of the recording.\n\n"
               "**Signal units**: the whole-recording z-score the rest of the app uses; a z-score against the "
               "quiet pre-test period at the start; a z-score against the seconds just before each door "
               "opening; or plain dF/F. The last three are computed from dF/F, so the trials stay comparable "
               "between mice.\n\nSmoothing only changes the lines drawn. The numbers in the table come from "
               "the unsmoothed signal.")
    if not results:
        st.info("Load the linear maze recordings first (sidebar → Inputs).")
        return
    extra = _upload_extra() if ss.get("mz_show_up") or not files else []
    if files and not ss.get("mz_show_up"):
        if st.button("Add another event file", key="mz_show_up_btn"):
            ss["mz_show_up"] = True
            st.rerun()
    _mapping_step(list(files) + list(extra))
    ev, msgs = events_for(results, files, extra)
    for m in msgs:
        st.warning(m)
    if ev.empty:
        th.note("No trial times are matched to the loaded recordings yet. Add the lab's event workbook "
                "(<i>Linear maze event time points … .xlsm</i>), a <code>linear_maze_events.csv</code> or any "
                "CSV with one row per trial above, or put it in the ZIP with the .ppd files. Rows are matched "
                "to recordings by recording name, otherwise by mouse number "
                "(P7, D12, M16 …).", kind="warn")
        return
    ev = _editor(ev)
    durations = {r["name"]: float(r["df"]["time_sec"].max()) for r in results}
    ev = lm.validate(ev, durations)
    missing = [r["name"] for r in results if r["name"] not in set(ev["recording"])]
    if missing:
        st.caption("No trial times for: " + ", ".join(missing))
    by_name = {r["name"]: r for r in results}
    recs = sorted((n for n in by_name if n in set(ev["recording"])),
                  key=lambda n: (lm.recording_date(n), lm.mouse_key(n)[0] or "", lm.mouse_key(n)[1] or 0, n))
    mouse_of = {n: (ev.loc[ev["recording"] == n, "mouse"].iloc[0] or lm.mouse_name(n)) for n in recs}
    cond_of = {n: ev.loc[ev["recording"] == n, "condition"].iloc[0] for n in recs}
    dup = {m for m in mouse_of.values() if list(mouse_of.values()).count(m) > 1}
    label_of = {n: (f"{mouse_of[n]} ({lm.recording_date(n) or n})" if mouse_of[n] in dup else mouse_of[n])
                for n in recs}

    ss["maze_conditions"] = {n: cond_of[n] for n in recs if cond_of[n]}
    ss["maze_mice"] = dict(mouse_of)
    section = st.segmented_control("Analysis", SECTIONS, default=SECTIONS[0], key="mz_section",
                                   help="Trials overlaid: free comparison of any trials. Door to trial end: "
                                        "every trial from its door opening to its end. First success vs "
                                        "failures: each mouse's first retrieval against its failed trials. "
                                        "Retrieval: retrieved trials lined up on the retrieval. Slopes: "
                                        "best-fit lines and slopes in z per minute.") or SECTIONS[0]
    if section != SECTIONS[0]:
        import maze_analysis
        maze_analysis.render(section, dict(ev=ev, recs=recs, by_name=by_name, roi=roi, label_of=label_of,
                                           cond_of=cond_of, config=config, height_mult=height_mult))
        return

    c = st.columns([1.3, 1, 1, 1.9])
    align_lab = c[0].selectbox("Line trials up on", list(lm.ALIGN), key="mz_align",
                               help="Time 0 of every trace. Trials without that event (for example no "
                                    "retrieval time) are left out.")
    align_col = lm.ALIGN[align_lab]
    pre = c[1].number_input("Seconds before", 0.0, 600.0, 30.0, 5.0, key="mz_pre")
    post = c[2].number_input("Seconds after", 5.0, 1800.0, 180.0, 10.0, key="mz_post")
    mode = c[3].selectbox("Signal", lm.NORMS, key="mz_norm",
                          help="Whole-recording z: the app's standard z-score (mean and SD of the entire "
                               "recording). Pre-test: mean and SD of the quiet period before the first door "
                               "opening. Before each door: mean and SD of the seconds just before that "
                               "trial's door opens, so every trial starts near 0.")
    pre_a, pre_b, door_base, door_gap = 0.0, 300.0, 30.0, 0.0
    c = st.columns([1, 1, 1, 1.3, 1.6])
    if mode == lm.NORMS[1]:
        pre_a = c[0].number_input("Baseline from (s)", 0.0, 3600.0, 0.0, 10.0, key="mz_pa",
                                  help="Start of the pre-test baseline, in seconds from the recording start. "
                                       "Raise it to skip the first seconds after plugging in.")
        pre_b = c[1].number_input("Baseline to (s)", 10.0, 3600.0, 300.0, 10.0, key="mz_pb",
                                  help="End of the baseline. It never runs past the first door opening of "
                                       "that recording.")
    elif mode == lm.NORMS[2]:
        door_base = c[0].number_input("Baseline from (s before door)", 2.0, 300.0, 30.0, 5.0, key="mz_db",
                                      help="Each trial is z-scored to the mean and SD of a window just "
                                           "before its own door opening. The window starts this many "
                                           "seconds before the door.")
        door_gap = c[1].number_input("to (s before door)", 0.0, 290.0, 0.0, 5.0, key="mz_dg",
                                     help="...and ends this many seconds before the door (0 = at the door). "
                                          "20 and 10 gives the window from 20 s to 10 s before the door.")
        door_gap = min(door_gap, door_base - 1.0)
    smooth_s = c[2].number_input("Smooth lines (s)", 0.0, 30.0, 1.0, 0.5, key="mz_smooth",
                                 help="Moving average applied to the drawn lines only. 0 = raw 20 Hz signal.")
    show = c[3].selectbox("Show", SHOW, key="mz_show",
                          help="A quick filter by outcome. The trial buttons above each graph let you pick "
                               "any set of trials for that mouse.")
    all_trials = sorted({t for t in ev.loc[ev["kind"] == "pup", "trial"]}, key=lambda x: (_trial_rank(x), x))
    has_chow = bool((ev["kind"] == "chow").any()) and align_col == "start_s"
    opts = all_trials + (["chow"] if has_chow else [])
    trial_pick = c[4].multiselect("Trials", opts, default=all_trials, key="mz_trials",
                                  format_func=lambda x: "Chow drop" if x == "chow" else f"Trial {x}",
                                  help="Trial numbers to include for every mouse. Chow drop can be added when "
                                       "trials are lined up on the door opening.")
    c = st.columns([2.2, 0.9, 1.9, 1.9])
    mice = c[0].multiselect("Mice", recs, default=recs, key="mz_mice", format_func=lambda n: label_of[n])
    per_row = int(c[1].number_input("Graphs per row", 1, 4, 2, 1, key="mz_cols"))
    layout = c[3].selectbox("Layout", LAYOUT, key="mz_layout",
                            help="Side by side: each mouse gets two panels on one y-axis, retrieved trials "
                                 "(blue) on the left and not-retrieved trials (orange) on the right. Each "
                                 "panel's time axis can fit its own trials.")
    split = layout == LAYOUT[1]
    scheme = c[2].selectbox("Colour lines by", COLOUR_BY, key="mz_scheme", disabled=split,
                            help="Outcome: retrieved trials blue, not retrieved grey, partial orange. Trial "
                                 "order: one blue that darkens from the first trial to the last. Separate "
                                 "colours: a different colour for each trial number.")
    c = st.columns(5)
    same_y = c[0].checkbox("Same y-axis", True, key="mz_samey",
                           help="All mice share one y-axis range so sizes can be compared directly.")
    show_mean = c[1].checkbox("Mean line", False, key="mz_mean",
                              help="Adds the mean of the trials drawn for each mouse as a black line.")
    marks = c[2].checkbox("Mark events", True, key="mz_marks",
                          help="◆ door opens, ▲ reaches the pup, ● retrieved, ✕ trial ended without retrieval.")
    fit_x = c[4].checkbox("Fit time axis to each group", True, key="mz_fitx",
                          help="Each panel ends shortly after its last trial event, so quick retrievals are "
                               "not squeezed into a 3-minute axis. Untick to give both panels the same time "
                               "axis.") if split else False
    dashed = c[3].checkbox("Dash not retrieved", False, key="mz_dash", disabled=split,
                           help="Draws not-retrieved trials as dashed lines (partial as dotted). Useful when "
                                "lines are coloured by trial.")
    n_trials = max([_trial_rank(t) for t in all_trials if _trial_rank(t) < 10_000] or [4])
    if not mice:
        st.info("Pick at least one mouse.")
        return

    fsig = hashlib.md5(repr((show, tuple(trial_pick), align_col)).encode()).hexdigest()[:8]
    data = {}
    ylab = lm.NORM_SHORT[mode]
    xlab = f"Seconds from: {align_lab.lower()}"
    for n in mice:
        sig = _signals(by_name[n], roi)
        if sig is None:
            st.warning(f"{n}: no dF/F column found for ROI '{roi}'.")
            continue
        t, dff, z = sig
        tr = lm.trials_for(ev, n, include_chow=True)
        first_door = tr.loc[tr["kind"] == "pup", "start_s"].min()
        pb = min(pre_b, first_door) if np.isfinite(first_door) else pre_b
        grid, rows = lm.trial_traces(t, dff, z, tr, mode, align_col, pre, post, pre_a, pb, door_base,
                                     door_gap=door_gap)
        for r in rows:
            r["label"] = _trial_label(r)
        avail = [r for r in rows if r["kind"] == "pup" or has_chow]
        default = [r["label"] for r in avail if (r["trial"] in trial_pick) and
                   (_passes(r, show) or (r["kind"] == "chow" and "chow" in trial_pick))]
        key = f"mz_pick_{fsig}_{hashlib.md5(n.encode()).hexdigest()[:8]}"
        picked = ss.get(key, default)
        picked = [p for p in (picked or []) if p in {r["label"] for r in avail}]
        data[n] = {"grid": grid, "avail": avail, "default": default, "key": key,
                   "rows": [r for r in avail if r["label"] in picked], "pb": pb}
    if not data:
        return
    n_smooth = int(round(smooth_s / max(float(np.median(np.diff(next(iter(data.values()))["grid"]))), 1e-6)))
    yr = None
    if same_y:
        vals = [lm.smooth(r["y"], n_smooth) for d in data.values() for r in d["rows"]]
        vals = np.concatenate(vals) if vals else np.array([])
        vals = vals[np.isfinite(vals)]
        if len(vals):
            lo, hi = float(vals.min()), float(vals.max())
            pad = 0.06 * (hi - lo or 1.0)
            yr = [lo - pad, hi + pad]
    if mode == lm.NORMS[1]:
        st.caption("Pre-test baseline: " + "; ".join(
            f"{label_of[n]} {lm.mmss(pre_a)}–{lm.mmss(d['pb'])}" for n, d in data.items()) + ".")
    h = int(400 * height_mult)
    names = list(data)
    for i in range(0, len(names), per_row):
        cols = st.columns(per_row)
        for col, n in zip(cols, names[i:i + per_row]):
            d = data[n]
            with col:
                st.pills(f"{label_of[n]}" + (f" · {cond_of[n]}" if cond_of[n] else ""),
                         [r["label"] for r in d["avail"]], selection_mode="multi", default=d["default"],
                         key=d["key"], help="Trials drawn for this mouse (✓ retrieved, ✕ not retrieved, "
                                            "~ partial). Click to add or remove one.")
                if not d["rows"]:
                    st.caption("No trials selected for this mouse.")
                    continue
                _title = label_of[n] + (f" · {cond_of[n]}" if cond_of[n] else "")
                if split:
                    fig = _split_figure(d["grid"], d["rows"], _title, ylab, xlab, yr, h, n_smooth, show_mean,
                                        marks, align_col, fit_x)
                else:
                    fig = _figure(d["grid"], d["rows"], _title, ylab, xlab, yr, h, n_smooth, show_mean, marks,
                                  align_col, scheme, dashed, n_trials)
                st.plotly_chart(fig, width="stretch", config=config,
                                key=f"mz_fig_{hashlib.md5(n.encode()).hexdigest()[:8]}")

    with_rows = [n for n in names if data[n]["rows"]]
    if len(with_rows) > 1:
        st.markdown("##### All mice together")
        c = st.columns([1.4, 1, 3])
        _n_cond = len({cond_of[n] for n in with_rows})
        colour_by = c[0].selectbox("Colour by", ["Condition", "Mouse"] if _n_cond > 1 else ["Mouse", "Condition"],
                                   key=f"mz_cby_{int(_n_cond > 1)}")
        band = c[1].checkbox("Mean ± SEM", True, key="mz_band",
                             help="The thick line is the mean of the mouse means; the band is ± SEM across mice.")
        fig = go.Figure()
        pal = TRIAL_COLORS
        conds = sorted({cond_of[n] or "not given" for n in with_rows})
        means = []
        for k, n in enumerate(with_rows):
            m = np.nanmean(np.vstack([r["y"] for r in data[n]["rows"]]), axis=0)
            means.append(m)
            cname = cond_of[n] or "not given"
            col = pal[k % len(pal)] if colour_by == "Mouse" else COND_COLORS[conds.index(cname) % len(COND_COLORS)]
            fig.add_trace(go.Scatter(
                x=data[n]["grid"], y=lm.smooth(m, n_smooth), mode="lines",
                name=f"{label_of[n]} ({len(data[n]['rows'])} trial{'s' if len(data[n]['rows']) != 1 else ''})"
                     + (f" · {cname}" if colour_by == "Condition" else ""),
                line=dict(color=col, width=1.3), opacity=0.85,
                hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + label_of[n] + "</extra>"))
        if band:
            # mean and SEM of the lines as drawn (each mouse smoothed first), so the band is the
            # SEM across the mouse lines on screen; the SEM needs at least two mice at a time point
            M = np.vstack([lm.smooth(m, n_smooth) for m in means])
            cnt = np.sum(np.isfinite(M), axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                g = np.where(cnt > 0, np.nansum(M, axis=0) / np.maximum(cnt, 1), np.nan)
                sem = np.where(cnt > 1, np.sqrt(np.nansum((M - g) ** 2, axis=0) / np.maximum(cnt - 1, 1))
                               / np.sqrt(np.maximum(cnt, 1)), 0.0)
            x = data[with_rows[0]]["grid"]
            fig.add_trace(go.Scatter(x=np.concatenate([x, x[::-1]]),
                                     y=np.concatenate([g + sem, (g - sem)[::-1]]), fill="toself",
                                     fillcolor="rgba(17,24,39,0.12)", line=dict(width=0), hoverinfo="skip",
                                     name="± SEM across mice"))
            fig.add_trace(go.Scatter(x=x, y=g, mode="lines", name=f"Mean of {len(with_rows)} mice",
                                     line=dict(color="#111827", width=2.2),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>mean of mice</extra>"))
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
        th.style_figure(fig, height=int(440 * height_mult))
        fig.update_xaxes(title_text=xlab)
        fig.update_yaxes(title_text=ylab)
        fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch", config=config, key="mz_fig_all")
        st.caption("Each thin line is one mouse: the mean of the trials selected for it above.")

    st.markdown("##### Trial numbers")
    c = st.columns([1, 1, 1.2, 2.8])
    with c[3]:
        order_by = st.segmented_control("Order the table by", ORDER, default=ORDER[0], key="mz_order",
                                        help="Mouse: each mouse's trials together, in trial order. Trial: all "
                                             "first trials, then all second trials, and so on. Outcome: "
                                             "retrieved trials first, then partial, then not retrieved.") or ORDER[0]
    ra = c[0].number_input("Response window from (s)", -float(pre), float(post), 0.0, 5.0, key="mz_ra")
    rb = c[1].number_input("to (s)", -float(pre), float(post), float(post), 5.0, key="mz_rb",
                           help="Mean, peak and trough are measured inside this window, on the unsmoothed "
                                "signal. 'before' is the mean of everything left of time 0.")
    out = []
    for n in with_rows:
        d = data[n]
        g = d["grid"]
        for r in d["rows"]:
            win = (g >= ra) & (g <= rb) & np.isfinite(r["y"])
            y = r["y"]
            row = {
                "_m": names.index(n), "_t": _trial_rank(r["trial"]),
                "_o": OUTCOME_RANK.get(r["outcome"], 3) if r["kind"] != "chow" else 4,
                "mouse": label_of[n], "condition": cond_of[n],
                "trial": r["trial"], "outcome": lm.OUTCOME_LABEL.get(r["outcome"], "") if r["kind"] != "chow" else "chow",
                "door opens": lm.mmss(r["start_s"]),
                "to reach (s)": r["latency_reach_s"], "to retrieve / end (s)": r["latency_end_s"],
                "mean before": r["mean_before"],
                "mean in window": float(np.mean(y[win])) if win.any() else np.nan,
                "peak": float(np.max(y[win])) if win.any() else np.nan,
                "peak at (s)": float(g[win][np.argmax(y[win])]) if win.any() else np.nan,
                "trough": float(np.min(y[win])) if win.any() else np.nan,
                "trough at (s)": float(g[win][np.argmin(y[win])]) if win.any() else np.nan,
            }
            row["change"] = row["mean in window"] - row["mean before"]
            if mode in (lm.NORMS[1], lm.NORMS[2]):
                row["baseline mean dF/F (%)"] = 100 * r.get("baseline_mean", np.nan)
                row["baseline SD dF/F (%)"] = 100 * r.get("baseline_sd", np.nan)
            row["note"] = r["note"]
            row["check"] = r["check"]
            row["recording"] = n
            out.append(row)
    if not out:
        return
    keys = {ORDER[0]: ["_m", "_t"], ORDER[1]: ["_t", "_m"], ORDER[2]: ["_o", "_m", "_t"]}[order_by]
    tab = pd.DataFrame(out).sort_values(keys, kind="stable").drop(columns=["_m", "_t", "_o"]).reset_index(drop=True)
    num = [c_ for c_ in tab.columns if tab[c_].dtype.kind == "f"]
    st.dataframe(tab.style.format({c_: "{:.2f}" for c_ in num}, na_rep=""), hide_index=True, width="stretch")
    st.caption(f"Signal: {ylab}. Window {ra:g} to {rb:g} s from: {align_lab.lower()}.")
    c = st.columns(3)
    with c[0]:
        gt.download_button("Download trial numbers (CSV)", lambda: gt.csv_bytes(tab),
                           file_name="linear_maze_trial_numbers.csv", mime="text/csv", key="mz_dl_tab")

    def _traces():
        g = data[with_rows[0]]["grid"]
        w = {"time_from_event_s": np.round(g, 4)}
        for n in with_rows:
            for r in data[n]["rows"]:
                w[f"{label_of[n]}_trial{r['trial']}_{r['outcome'] or r['kind']}"] = r["y"]
        return pd.DataFrame(w).to_csv(index=False, float_format="%.6g").encode("utf-8")

    with c[1]:
        gt.download_button("Download the traces (CSV)", _traces, file_name="linear_maze_trial_traces.csv",
                           mime="text/csv", key="mz_dl_tr",
                           help="One column per trial shown, unsmoothed, on the common time axis.")
