"""Linear maze (pup retrieval) events: read the lab's event sheets, line them up with the recordings,
and cut the photometry signal into trials.

Two kinds of event file are understood:

* The lab workbook ("Linear maze event time points ... .xlsm/.xlsx"): one sheet per session, one row
  per mouse, columns repeating `Pup in/Door open | time to reach pup | pupN retrieved` and a final
  `chow drop`. Times are minutes:seconds from the start of the recording, typed in several ways
  (Excel h:mm cells, 5.11 decimals, text such as "8:10 (no retrieval)"). All of these are read.
* The clean CSV written by this module (`linear_maze_events.csv`): one row per trial, times in
  seconds from the start of the recording, keyed by the recording's file name.

Nothing here imports Streamlit, so it can also be run from the command line:

    python lib/linear_maze.py <folder with .ppd files and the workbook>

which writes `linear_maze_events.csv` into that folder.
"""
from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CSV_NAME = "linear_maze_events.csv"
EVENT_COLS = ["recording", "mouse", "condition", "trial", "kind", "start_s", "reach_s", "end_s",
              "outcome", "note", "check", "as_entered"]
OUTCOMES = ["retrieved", "not_retrieved", "partial", ""]
OUTCOME_LABEL = {"retrieved": "Retrieved", "not_retrieved": "Not retrieved", "partial": "Partial",
                 "": "Not recorded"}
TIMEOUT_S = 175.0

_GROUP_TOKEN = re.compile(r"(?i)(?<![a-z])(?:group|grp|gp|g)[\s_-]*\d+")
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}-\d{6}")
_MOUSE = re.compile(r"(?i)(?<![a-z0-9])([a-z])?[\s_]*m?[\s_]*(\d{1,3})(?![0-9])")
_TIME_TXT = re.compile(r"^\s*(\d{1,3})\s*[:.]\s*(\d{1,2})(?::\d{1,2})?")
_TIME_ANY = re.compile(r"(\d{1,3})\s*[:.]\s*(\d{2})")
_SHEET_DATE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})")
_NOT_RETR = re.compile(r"(?i)\b(?:no|not)\s*retr")


def mmss(seconds):
    """300.0 -> '5:00' (blank for missing)."""
    if seconds is None or not np.isfinite(seconds):
        return ""
    s = int(round(float(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def mouse_key(text):
    """('p', 7) from 'gp6_P7_Linearmaze', 'P7 (NL)', 'P_m7_lac' ... (letter may be None)."""
    s = _STAMP.sub(" ", str(text))
    s = _GROUP_TOKEN.sub(" ", s)
    for m in _MOUSE.finditer(s):
        letter = (m.group(1) or "").lower() or None
        if letter == "m":
            letter = None
        return letter, int(m.group(2))
    return None, None


def mouse_name(text):
    letter, num = mouse_key(text)
    if num is None:
        return str(text).strip()
    return f"{(letter or 'M').upper()}{num}"


def condition_of(*texts):
    """'lactating', 'non-lactating', with ', pregnant' added when the label says so."""
    s = " ".join(str(t) for t in texts if t).lower()
    s = _STAMP.sub(" ", s)
    out = []
    if re.search(r"non[\s_-]*lac|(?<![a-z])nl(?![a-z])", s):
        out.append("non-lactating")
    elif re.search(r"(?<![a-z])lac|(?<![a-z0-9])l(?![a-z0-9])", s):
        out.append("lactating")
    if "preg" in s:
        out.append("pregnant")
    return ", ".join(out)


def parse_time_cell(value, number_format=""):
    """One sheet cell -> {'sec', 'note', 'raw', 'flag'}; 'sec' is None when the cell holds no time.

    The sheets mean minutes:seconds, but Excel stores what was typed as hours:minutes, so an h:mm
    cell of 5:11 is 5 min 11 s. 5.11 typed as a number means the same. Text keeps its comment.
    """
    out = {"sec": None, "note": "", "raw": "", "flag": ""}
    if value is None or (isinstance(value, str) and not value.strip()):
        return out
    fmt = str(number_format or "").lower()
    if isinstance(value, _dt.datetime):
        value = _dt.timedelta(days=(value.date() - _dt.date(1899, 12, 30)).days, hours=value.hour,
                              minutes=value.minute, seconds=value.second)
    if isinstance(value, _dt.time):
        out["sec"] = value.hour * 60.0 + value.minute
        out["raw"] = f"{value.hour}:{value.minute:02d}"
        if value.second:
            out["flag"] = "cell also holds seconds that were ignored"
        return out
    if isinstance(value, _dt.timedelta):
        tot = value.total_seconds()
        out["sec"] = float(tot) if ("[m]" in fmt or "[mm]" in fmt) else tot / 60.0
        out["raw"] = mmss(out["sec"])
        return out
    if isinstance(value, bool):
        return out
    if isinstance(value, (int, float)):
        if not np.isfinite(value) or value < 0:
            return out
        mins = int(np.floor(value + 1e-9))
        secs = int(round((float(value) - mins) * 100))
        out["raw"] = f"{value:g}"
        if secs >= 60:
            out["flag"] = f"'{value:g}' has more than 59 seconds"
        out["sec"] = mins * 60.0 + secs
        return out
    text = str(value).strip()
    out["raw"] = text
    text = text.lstrip("( ")
    m = _TIME_TXT.match(text)
    if m:
        secs = int(m.group(2))
        if len(m.group(2)) == 1 and "." in text[: m.end()]:
            secs *= 10
        out["sec"] = int(m.group(1)) * 60.0 + secs
        if secs >= 60:
            out["flag"] = f"'{text}' has more than 59 seconds"
        out["note"] = text[m.end():].strip(" \t,;()").strip()
        return out
    m = re.match(r"^\s*(\d{1,3})\s*[:.]\s*-", text)
    if m:
        out["sec"] = int(m.group(1)) * 60.0
        out["flag"] = f"seconds not written ('{text}'); :00 assumed"
        return out
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*$", text)
    if m:
        return {**parse_time_cell(float(m.group(1))), "raw": text}
    out["note"] = text
    return out


def _outcome(note, has_time):
    if _NOT_RETR.search(note or ""):
        return "not_retrieved"
    if re.search(r"(?i)partial", note or ""):
        return "partial"
    return "retrieved" if has_time else ""


def _clean_note(note):
    n = re.sub(r"(?i)\(?\b(?:no|not)\s*retr[a-z]*\)?", "", note or "").strip(" ,;()")
    return n


def _header_roles(headers, trial=0):
    """Column index -> ('start'|'reach'|'end'|'got'|'notes'|'chow'|'skip', trial number).

    `trial` is the last trial already numbered (for a second header row that carries on to the right).
    The easy template's visible 'Trial ended at' / 'Got the pup?' columns are read directly; its hidden
    'Pup N retrieved' column is then skipped, so a trial block copied without it still works.
    """
    roles = {}
    has_end = set()
    first = trial
    for j, h in enumerate(headers):
        s = str(h or "").strip().lower()
        if not s:
            continue
        if "latenc" in s:
            roles[j] = ("skip", trial)
        elif "chow" in s:
            roles[j] = ("chow", 0)
        elif "door" in s or "pup in" in s or re.fullmatch(r"pup\s*\d+", s):
            trial += 1
            roles[j] = ("start", trial)
        elif "reach" in s:
            if trial == first or any(r == ("reach", trial) or (r[0] in ("end", "got") and r[1] == trial)
                                 for r in roles.values()):
                trial += 1  # a reach with no door column before it starts the next trial
            roles[j] = ("reach", trial)
        elif "ended" in s or "trial end" in s:
            roles[j] = ("end", max(trial, 1))
            has_end.add(max(trial, 1))
        elif "got the pup" in s:
            roles[j] = ("got", max(trial, 1))
        elif "retr" in s:
            k = max(trial, 1)
            roles[j] = ("skip", k) if k in has_end else ("end", k)
        elif s in ("notes", "note", "comments", "comment"):
            roles[j] = ("notes", 0)
        elif s in ("mouse id", "mouse"):
            roles[j] = ("mouse", 0)
        elif s == "condition":
            roles[j] = ("cond", 0)
    return roles


_GOT = {"yes": "retrieved", "y": "retrieved", "no": "not_retrieved", "n": "not_retrieved",
        "partial": "partial"}


def _col_letter(j):
    s = ""
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def looks_like_sheet(headers):
    roles = [r for r, _ in _header_roles(headers).values()]
    return "start" in roles and "end" in roles


def read_workbook(path):
    """Every maze sheet of a workbook -> (rows DataFrame, list of messages).

    Rows carry `source`, `sheet`, `sheet_date`, `mouse_label` instead of `recording`; `assign` gives
    each row its recording.
    """
    import openpyxl
    wb = openpyxl.load_workbook(str(path), data_only=True, read_only=False, keep_vba=False)
    sheets = [(ws.title, [[c for c in r] for r in ws.iter_rows()]) for ws in wb.worksheets]
    return _parse_sheets(sheets, Path(path).name)


class _Cell:
    """A CSV cell that looks like an openpyxl cell to the sheet parser."""
    __slots__ = ("value", "number_format")

    def __init__(self, value):
        v = None if value is None or not str(value).strip() else str(value).strip()
        self.value, self.number_format = v, ""


def read_wide_csv(path):
    """The lab sheet saved as CSV (one row per mouse, door / reach / retrieved repeated per trial)."""
    import csv
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        grid = [[_Cell(v) for v in row] for row in csv.reader(fh)]
    return _parse_sheets([(Path(path).stem, grid)], Path(path).name)


def _sub_header(row, roles):
    """A row with no mouse label that names columns to the right of the header (trials 5, 6 ...)."""
    if not row or (row[0].value is not None and str(row[0].value).strip()):
        return {}
    last = max(roles) if roles else 0
    heads = [c.value if j > last else None for j, c in enumerate(row)]
    if any(parse_time_cell(c.value, c.number_format)["sec"] is not None for c in row):
        return {}
    first = max([k for r, k in roles.values() if r in ("start", "reach", "end")], default=0)
    ext = _header_roles(heads, trial=first)
    return ext if len(ext) >= 2 else {}


def _parse_sheets(sheets, source):
    msgs = []
    rows = []
    for title, grid in sheets:
        if not grid:
            continue
        hdr_i = next((i for i, r in enumerate(grid[:10]) if looks_like_sheet([c.value for c in r])), None)
        if hdr_i is None:
            continue
        roles = _header_roles([c.value for c in grid[hdr_i]])
        ext = {}
        sub_rows = set()
        for i, r in enumerate(grid[hdr_i + 1:], hdr_i + 1):
            e = _sub_header(r, roles)
            if e:
                ext.update(e)
                sub_rows.add(i)
        last_main = max([k for r, k in roles.values() if r in ("start", "reach", "end")], default=0)
        lead = min([k for r, k in ext.values() if r in ("reach", "end")] or [0])
        lead = lead if lead > last_main and ("start", lead) not in ext.values() else 0
        main_chow = [j for j, (r, _) in roles.items() if r == "chow"]
        all_roles = {**roles, **ext}
        m = _SHEET_DATE.search(title)
        sheet_date = ""
        if m:
            y = int(m.group(3))
            y += 2000 if y < 100 else 0
            try:
                sheet_date = _dt.date(y, int(m.group(1)), int(m.group(2))).isoformat()
            except ValueError:
                sheet_date = ""
        loose = []
        sheet_rows = []
        for i, r in enumerate(grid[hdr_i + 1:], hdr_i + 1):
            if i in sub_rows:
                continue
            label = r[0].value if r else None
            if label is None or not str(label).strip():
                # the template's label column is a formula; a file saved without Excel has no value there
                parts = [str(r[j].value).strip() for j, (role, _) in sorted(all_roles.items())
                         if role in ("mouse", "cond") and j < len(r) and r[j].value is not None]
                label = " ".join(p for p in parts if p) or None
            cells = {j: parse_time_cell(c.value, c.number_format) for j, c in enumerate(r)
                     if j in all_roles and all_roles[j][0] not in ("got", "notes", "mouse", "cond")}
            if label is None or not any(v["sec"] is not None for v in cells.values()):
                loose += [str(c.value).strip() for c in r if isinstance(c.value, str) and c.value.strip()
                          and not (label is not None and c is r[0])]
                continue
            label = str(label).strip()
            row_roles = dict(all_roles)
            uses_ext = any(cells.get(j, {}).get("sec") is not None for j in ext)
            # A chow cell that holds a pup's door time ("29.48(pup)"), or the old chow column when the
            # row carries on to the right under a second header: that cell opens the next trial.
            n_last = max([k for (rr, k) in row_roles.values() if rr in ("start", "reach", "end")], default=0)
            for j in main_chow:
                c = cells.get(j)
                if not c or c["sec"] is None:
                    continue
                if (uses_ext and lead) or re.search(r"(?i)\bpup", c["note"]):
                    k = lead if (uses_ext and lead) else n_last + 1
                    row_roles[j] = ("start", k)
                    c["note"] = re.sub(r"(?i)\(?\s*pup\s*\)?", "", c["note"]).strip(" ,;()")
            unread = [_col_letter(j) for j, c in enumerate(r) if j > 0 and j not in row_roles
                      and parse_time_cell(c.value, c.number_format)["sec"] is not None]
            if unread:
                msgs.append(f"{source} / {title}: {label} has times in column{'s' if len(unread) > 1 else ''} "
                            f"{', '.join(unread)} with no heading; they were not read. Add a heading "
                            f"(Door open / Reached pup / Trial ended at) or use a {CSV_NAME}.")
            base = {"source": source, "sheet": title, "sheet_date": sheet_date,
                    "mouse_label": label, "mouse": mouse_name(label), "condition": condition_of(label)}
            trials = {}
            got = {}
            notes = []
            for j, (role, k) in sorted(row_roles.items()):
                if role == "skip":
                    continue
                if role in ("mouse", "cond"):
                    continue
                if role in ("got", "notes"):
                    v = r[j].value if j < len(r) else None
                    v = "" if v is None else str(v).strip()
                    if role == "got" and v:
                        got[k] = _GOT.get(v.lower(), "")
                    elif v:
                        notes.append(v)
                    continue
                cell = cells.get(j, parse_time_cell(None))
                slot = trials.setdefault(0 if role == "chow" else k, {})
                if role == "chow" and slot.get("chow", {}).get("sec") is not None and cell["sec"] is None:
                    continue
                slot[role] = cell
            for k in sorted(t for t in trials if t):
                tr = trials[k]
                st_, re_, en = (tr.get(x, parse_time_cell(None)) for x in ("start", "reach", "end"))
                if st_["sec"] is None and re_["sec"] is None and en["sec"] is None:
                    continue
                note_k = [n for n in (_clean_note(en["note"]), st_["note"], re_["note"]) if n]
                if k == 1:
                    note_k += [n for n in notes if n not in note_k]
                outcome = got.get(k) or _outcome(en["note"], en["sec"] is not None)
                sheet_rows.append({**base, "trial": str(k), "kind": "pup",
                                   "start_s": st_["sec"], "reach_s": re_["sec"], "end_s": en["sec"],
                                   "outcome": outcome,
                                   "note": "; ".join(note_k),
                                   "check": "; ".join(f for f in (st_["flag"], re_["flag"], en["flag"]) if f),
                                   "as_entered": " | ".join(x["raw"] or "-" for x in (st_, re_, en))})
            ch = trials.get(0, {}).get("chow")
            if ch and ch["sec"] is not None:
                reach = None
                note = ch["note"]
                m2 = _TIME_ANY.search(note)
                if m2 and re.search(r"(?i)reach", note):
                    reach = int(m2.group(1)) * 60.0 + int(m2.group(2))
                    note = (note[:m2.start()] + note[m2.end():]).strip(" ,;")
                    note = re.sub(r"(?i)^reach(ed)?$", "", note).strip()
                sheet_rows.append({**base, "trial": "chow", "kind": "chow", "start_s": ch["sec"],
                                   "reach_s": reach, "end_s": None, "outcome": "", "note": note,
                                   "check": ch["flag"], "as_entered": ch["raw"]})
        for text in loose:
            hit = False
            ids = {mouse_key(x)[1] for x in re.findall(r"(?i)[a-z]?_?m?\d{1,3}", text)}
            for row in sheet_rows:
                if mouse_key(row["mouse_label"])[1] in ids:
                    row["note"] = "; ".join(x for x in (row["note"], f"sheet note: {text}") if x) \
                        if row["trial"] == "1" else row["note"]
                    hit = True
            if not hit and not looks_like_sheet([text]):
                msgs.append(f"{source} / {title}: note not tied to a mouse: '{text}'")
        rows += sheet_rows
    cols = ["source", "sheet", "sheet_date", "mouse_label"] + EVENT_COLS[1:]
    df = pd.DataFrame(rows, columns=cols)
    for c in ("start_s", "reach_s", "end_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, msgs


def sniff_workbook(path):
    """True / False for 'is this a maze event workbook'; None when Excel files cannot be read here."""
    try:
        import openpyxl
    except ImportError:
        return None
    try:
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        try:
            for ws in wb.worksheets:
                for row in ws.iter_rows(min_row=1, max_row=10, values_only=True):
                    if looks_like_sheet(row):
                        return True
        finally:
            wb.close()
    except Exception:
        return False
    return False


def looks_like_events(columns):
    low = {str(c).strip().lower() for c in columns}
    return {"recording", "trial", "start_s"} <= low and ("outcome" in low or "end_s" in low)


def read_events_csv(path):
    """The clean per-trial CSV -> DataFrame with EVENT_COLS (missing columns are added empty)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = df.rename(columns=lambda c: str(c).strip().lower())
    for c in EVENT_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[EVENT_COLS].copy()
    for c in ("start_s", "reach_s", "end_s"):
        df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    for c in ("recording", "mouse", "condition", "trial", "kind", "outcome", "note", "check", "as_entered"):
        df[c] = df[c].astype(str).str.strip()
    df["trial"] = df["trial"].str.replace(r"\.0$", "", regex=True)
    df["kind"] = np.where(df["kind"].str.lower().isin(["chow"]) | df["trial"].str.lower().eq("chow"),
                          "chow", "pup")
    df["outcome"] = df["outcome"].str.lower().str.replace(" ", "_").where(lambda s: s.isin(OUTCOMES), "")
    df["source"] = Path(path).name
    return df[df["recording"] != ""].reset_index(drop=True)


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", Path(str(name)).stem.lower() if str(name).lower().endswith(
        (".ppd", ".csv")) else str(name).lower())


def recording_date(name):
    m = re.search(r"(\d{4}-\d{2}-\d{2})-\d{6}", str(name))
    return m.group(1) if m else ""


def _signature(g):
    return tuple((r.trial, r.kind, _r(r.start_s), _r(r.reach_s), _r(r.end_s), r.outcome)
                 for r in g.sort_values("trial").itertuples())


def _r(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 1)


def _covers(a, b):
    """True when every time in sheet rows `b` is also in `a` (a may hold more trials or more times)."""
    have = {(r.trial, r.kind): r for r in a.itertuples()}
    for r in b.itertuples():
        x = have.get((r.trial, r.kind))
        if x is None:
            return False
        for c in ("start_s", "reach_s", "end_s"):
            v = _r(getattr(r, c))
            if v is not None and v != _r(getattr(x, c)):
                return False
        if r.outcome and r.outcome != x.outcome:
            return False
    return True


def _pick_sheet(cands):
    """Of several sheets for one mouse, the one that holds all the others, else the most complete."""
    for g in cands:
        if all(_covers(g, h) for h in cands):
            return g
    return max(cands, key=lambda g: (int(g[["start_s", "reach_s", "end_s"]].notna().to_numpy().sum()),
                                     len(g)))


def assign(csv_tables, book_tables, recordings):
    """Give every recording its trials.

    csv_tables: DataFrames from `read_events_csv` (rows already name a recording).
    book_tables: DataFrames from `read_workbook` (rows name a mouse; matched by mouse ID, and by the
        sheet's date when a mouse ID appears in more than one sheet; if several still fit, the sheet
        that holds the others' times is used, else the most complete one, with a message).
    recordings: list of recording names.
    -> (events DataFrame with EVENT_COLS + 'source', list of messages)
    """
    msgs = []
    out = []
    by_norm = {_norm(r): r for r in recordings}
    done = set()
    for t in csv_tables:
        for rec, g in t.groupby("recording", sort=False):
            target = by_norm.get(_norm(rec))
            if target is None:
                near = [r for k, r in by_norm.items() if k.startswith(_norm(rec)) or _norm(rec).startswith(k)]
                target = near[0] if len(near) == 1 else None
            if target is None:
                continue
            if target in done:
                continue
            done.add(target)
            g = g.copy()
            g["recording"] = target
            out.append(g)
    books = [b for b in book_tables if len(b)]
    if books:
        allb = pd.concat(books, ignore_index=True)
        groups = [(k, g) for k, g in allb.groupby(["source", "sheet", "mouse_label"], sort=False)]
        for rec in recordings:
            if rec in done:
                continue
            letter, num = mouse_key(rec)
            if num is None:
                continue
            cands = []
            for (src, sheet, label), g in groups:
                l2, n2 = mouse_key(label)
                if n2 == num and (letter is None or l2 is None or l2 == letter):
                    cands.append(g)
            uniq = {}
            for g in cands:
                uniq.setdefault(_signature(g), g)
            cands = list(uniq.values())
            if len(cands) > 1:
                dated = [g for g in cands if g["sheet_date"].iloc[0] and g["sheet_date"].iloc[0] ==
                         recording_date(rec)]
                undated = [g for g in cands if not g["sheet_date"].iloc[0]]
                cands = dated if dated else (undated if len(undated) == 1 else cands)
            if len(cands) > 1:
                best = _pick_sheet(cands)
                where = lambda g: f"{g['source'].iloc[0]} / {g['sheet'].iloc[0]}"
                if not all(_covers(best, g) for g in cands):
                    msgs.append(f"{mouse_name(rec)} ({rec}): the times differ between "
                                f"{' and '.join(sorted({where(g) for g in cands}))}. Used {where(best)} "
                                f"({(best['kind'] == 'pup').sum()} trials). Check the event table below, or "
                                f"upload only one sheet for this mouse.")
                cands = [best]
            if not cands:
                continue
            g = cands[0].copy()
            g["recording"] = rec
            if not g["condition"].iloc[0]:
                g["condition"] = condition_of(rec)
            done.add(rec)
            out.append(g)
    if not out:
        return pd.DataFrame(columns=EVENT_COLS + ["source"]), msgs
    ev = pd.concat(out, ignore_index=True)
    for c in EVENT_COLS + ["source"]:
        if c not in ev.columns:
            ev[c] = ""
    ev = ev[EVENT_COLS + ["source"]].copy()
    for c in ("mouse", "condition", "note", "check", "as_entered", "outcome", "trial", "kind", "source"):
        ev[c] = ev[c].fillna("").astype(str)
    ev.loc[ev["mouse"] == "", "mouse"] = ev.loc[ev["mouse"] == "", "recording"].map(mouse_name)
    return ev.reset_index(drop=True), msgs


def validate(ev, durations=None):
    """Fill `check` with anything a person should look at. `durations`: {recording: seconds}."""
    ev = ev.copy()
    durations = durations or {}
    checks = []
    prev_end = {}
    for r in ev.itertuples():
        c = [x for x in str(r.check).split("; ") if x and not x.startswith(("after the end", "times out",
             "door opens before", "no door", "no retrieval", "marked retrieved"))]
        s, a, e = (v if v is not None and np.isfinite(v) else None for v in (r.start_s, r.reach_s, r.end_s))
        if s is None:
            c.append("no door-open time" if r.kind == "pup" else "no chow time")
        if r.kind == "pup" and e is None:
            c.append("no retrieval / end time")
        if (s is not None and a is not None and a < s) or (a is not None and e is not None and e < a) or \
                (s is not None and e is not None and e < s):
            c.append("times out of order")
        dur = durations.get(r.recording)
        last = max([v for v in (s, a, e) if v is not None], default=None)
        if dur and last is not None and last > dur + 1:
            c.append(f"after the end of the recording ({mmss(dur)})")
        if r.kind == "pup" and r.outcome == "retrieved" and s is not None and e is not None \
                and e - s >= TIMEOUT_S and not str(r.note).strip():
            c.append("marked retrieved about 3 min after the door opened (same as a time-out); confirm")
        if s is not None and prev_end.get(r.recording) is not None and s < prev_end[r.recording] - 1:
            c.append("door opens before the previous trial ended")
        if e is not None or s is not None:
            prev_end[r.recording] = e if e is not None else s
        checks.append("; ".join(dict.fromkeys(c)))
    ev["check"] = checks
    return ev


def to_csv_table(ev):
    """Events as written to `linear_maze_events.csv`."""
    d = ev.copy()
    for c in EVENT_COLS:
        if c not in d.columns:
            d[c] = ""
    d = d[EVENT_COLS]
    for c in ("start_s", "reach_s", "end_s"):
        d[c] = [("" if v is None or not np.isfinite(v) else f"{float(v):g}") for v in
                pd.to_numeric(d[c], errors="coerce")]
    return d


def ppd_info(path):
    """(duration in seconds or None, header) straight from a .ppd header."""
    try:
        with open(path, "rb") as fh:
            n = int.from_bytes(fh.read(2), "little")
            hdr = json.loads(fh.read(n))
        a, b = hdr.get("date_time"), hdr.get("end_time")
        if a and b:
            return (_dt.datetime.fromisoformat(b) - _dt.datetime.fromisoformat(a)).total_seconds(), hdr
        size = Path(path).stat().st_size - 2 - n
        bps = float(hdr.get("bytes_per_sample") or 0)
        if bps:
            return size / bps / float(hdr["sampling_rate"]), hdr
        return None, hdr
    except Exception:
        return None, {}


def baseline_stats(t, y, a, b):
    """(mean, sd, n) of y where a <= t < b; sd uses n-1 like the app's other z-scores."""
    m = (t >= a) & (t < b) & np.isfinite(y)
    n = int(m.sum())
    if n < 3:
        return np.nan, np.nan, n
    v = y[m]
    return float(np.mean(v)), float(np.std(v, ddof=1)), n


NORMS = ["Whole-recording z-score", "z-score to the pre-test period", "z-score to the seconds before each door opening",
         "dF/F (%)"]
NORM_SHORT = {NORMS[0]: "z (whole recording)", NORMS[1]: "z (pre-test baseline)",
              NORMS[2]: "z (pre-door baseline)", NORMS[3]: "dF/F (%)"}
ALIGN = {"Door opens": "start_s", "Reaches the pup": "reach_s", "Retrieval / trial end": "end_s"}


def normalise(t, dff, z_whole, mode, pre_a=0.0, pre_b=300.0):
    """The whole trace in the chosen unit (the per-door z is finished per trial in `cut`)."""
    if mode == NORMS[0]:
        return np.asarray(z_whole, float), {}
    if mode == NORMS[1]:
        mu, sd, n = baseline_stats(t, dff, pre_a, pre_b)
        if not np.isfinite(sd) or sd <= 0:
            return np.full(len(t), np.nan), {"baseline_mean": mu, "baseline_sd": sd, "baseline_n": n}
        return (dff - mu) / sd, {"baseline_mean": mu, "baseline_sd": sd, "baseline_n": n}
    if mode == NORMS[3]:
        return np.asarray(dff, float) * 100.0, {}
    return np.asarray(dff, float), {}


def cut(t, y, t0, pre, post, dt):
    """y on a regular grid from -pre to +post around t0 (NaN where the recording has no data)."""
    grid = np.arange(-int(round(pre / dt)), int(round(post / dt)) + 1) * dt
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return grid, np.full(len(grid), np.nan)
    v = np.interp(t0 + grid, t[ok], y[ok], left=np.nan, right=np.nan)
    return grid, v


def smooth(v, n):
    """Centred moving average over n samples that ignores NaN."""
    if n <= 1:
        return v
    k = np.ones(int(n))
    ok = np.isfinite(v)
    num = np.convolve(np.where(ok, v, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    out = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    out[~ok] = np.nan
    return out


def trials_for(ev, recording, include_chow=False):
    g = ev[ev["recording"] == recording]
    if not include_chow:
        g = g[g["kind"] != "chow"]
    return g


def trial_traces(t, dff, z_whole, trials, mode, align_col="start_s", pre=30.0, post=180.0,
                 pre_a=0.0, pre_b=300.0, door_base=30.0, resp_a=0.0, resp_b=None, door_gap=0.0, clip=None):
    """Cut one recording into trials.

    -> (grid, list of dicts): each dict has the trial's row fields plus 'y' (trace on the grid, in the
    chosen unit), 'rel' (event times relative to the alignment), and the numbers for the table.

    door_base / door_gap: the per-door baseline runs from `door_base` to `door_gap` seconds before the door.
    clip: (lead, tail) keeps each trace only from `lead` s before its door to `tail` s after its end.
    Every row also carries the straight-line fit of its trace between door and trial end
    ('slope_per_min', 'fit_intercept', 'fit_r2', 'fit_n', 'fit_from', 'fit_to').
    """
    t = np.asarray(t, float)
    dff = np.asarray(dff, float)
    dt = float(np.nanmedian(np.diff(t))) if len(t) > 2 else 0.05
    dt = dt if np.isfinite(dt) and dt > 0 else 0.05
    if abs(round(dt, 4) - dt) < 1e-3 * dt and round(dt, 4) > 0:
        dt = round(dt, 4)          # 0.0500005 s -> 0.05 s, so a 30 s window is exactly 30 s
    whole, info = normalise(t, dff, z_whole, mode, pre_a, pre_b)

    def snap(x):
        """The sample nearest to an event time (so traces are real samples, not interpolations)."""
        if x is None or not np.isfinite(x) or not len(t):
            return x
        i = int(np.argmin(np.abs(t - x)))
        return float(t[i]) if abs(t[i] - x) <= dt else x

    resp_b = post if resp_b is None else resp_b
    out = []
    grid = np.arange(-int(round(pre / dt)), int(round(post / dt)) + 1) * dt
    for r in trials.itertuples():
        t0 = getattr(r, align_col)
        if t0 is None or not np.isfinite(t0):
            continue
        t0 = snap(t0)
        base = dict(info)
        if mode == NORMS[2]:
            door = snap(r.start_s) if np.isfinite(r.start_s) else t0
            mu, sd, n = baseline_stats(t, dff, door - door_base, door - door_gap)
            base = {"baseline_mean": mu, "baseline_sd": sd, "baseline_n": n}
            src = (dff - mu) / sd if np.isfinite(sd) and sd > 0 else np.full(len(t), np.nan)
        else:
            src = whole
        grid, y = cut(t, src, t0, pre, post, dt)
        rel = {k: (getattr(r, k) - t0 if np.isfinite(getattr(r, k)) else np.nan)
               for k in ("start_s", "reach_s", "end_s")}
        if clip is not None:
            lo = rel["start_s"] - clip[0] if np.isfinite(rel["start_s"]) else -np.inf
            hi = rel["end_s"] + clip[1] if np.isfinite(rel["end_s"]) else np.inf
            y = np.where((grid >= lo - 1e-9) & (grid <= hi + 1e-9), y, np.nan)
        fa, fb = rel["start_s"], rel["end_s"]
        # the sample nearest the door to the sample nearest the trial end, both included
        _fw = (grid >= (snap(r.start_s) - t0) - dt / 2) & (grid <= (snap(r.end_s) - t0) + dt / 2) \
            if np.isfinite(fa) and np.isfinite(fb) else np.zeros(len(grid), bool)
        fit = linfit(grid[_fw] / 60.0, y[_fw]) \
            if np.isfinite(fa) and np.isfinite(fb) and fb > fa else linfit([], [])
        win = (grid >= resp_a) & (grid <= resp_b) & np.isfinite(y)
        pre_m = (grid < 0) & np.isfinite(y)
        row = {
            "trial": r.trial, "kind": r.kind, "outcome": r.outcome, "note": r.note, "check": r.check,
            "start_s": r.start_s, "reach_s": r.reach_s, "end_s": r.end_s,
            "latency_reach_s": r.reach_s - r.start_s if np.isfinite(r.reach_s) and np.isfinite(r.start_s) else np.nan,
            "latency_end_s": r.end_s - r.start_s if np.isfinite(r.end_s) and np.isfinite(r.start_s) else np.nan,
            "y": y, "rel": rel,
            "mean_before": float(np.mean(y[pre_m])) if pre_m.any() else np.nan,
            "mean_response": float(np.mean(y[win])) if win.any() else np.nan,
            "peak": float(np.max(y[win])) if win.any() else np.nan,
            "peak_time_s": float(grid[win][np.argmax(y[win])]) if win.any() else np.nan,
            "trough": float(np.min(y[win])) if win.any() else np.nan,
            "trough_time_s": float(grid[win][np.argmin(y[win])]) if win.any() else np.nan,
            "slope_per_min": fit["slope"], "fit_intercept": fit["intercept"], "fit_r2": fit["r2"],
            "fit_n": fit["n"], "fit_from": fa, "fit_to": fb,
            **base,
        }
        row["change"] = row["mean_response"] - row["mean_before"]
        out.append(row)
    return grid, out


# ---------------------------------------------------------------------------------------------
# Straight-line fits
# ---------------------------------------------------------------------------------------------

def linfit(x, y):
    """Least-squares line through (x, y). -> {'slope', 'intercept', 'r2', 'n'} (NaN when under 3 points)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < 3 or np.ptp(x[ok]) <= 0:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan, "n": n}
    x, y = x[ok], y[ok]
    xm, ym = x.mean(), y.mean()
    sxx = float(np.sum((x - xm) ** 2))
    slope = float(np.sum((x - xm) * (y - ym)) / sxx)
    icpt = float(ym - slope * xm)
    ss_tot = float(np.sum((y - ym) ** 2))
    ss_res = float(np.sum((y - (icpt + slope * x)) ** 2))
    return {"slope": slope, "intercept": icpt, "r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan, "n": n}


def period_slopes(t, y, period_s=1200.0, own_z=True, min_fraction=0.5):
    """Slope (per minute) of y over back-to-back periods of `period_s` seconds.

    own_z: z-score each period by its own mean and SD first (so the slope is in z per minute of
    that period). A last period shorter than `min_fraction` of a full one is left out.
    -> list of {'period', 'from_s', 'to_s', 'slope_per_min', 'intercept', 'r2', 'n', 'mean', 'sd'};
       the fitted line is intercept + slope_per_min * (t - from_s) / 60 in the unit that was fitted.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    out = []
    if len(t) < 3:
        return out
    t0, t1 = float(np.nanmin(t)), float(np.nanmax(t))
    k = 0
    while t0 + k * period_s < t1:
        a, b = t0 + k * period_s, min(t0 + (k + 1) * period_s, t1 + 1e-9)
        k += 1
        if (b - a) < min_fraction * period_s:
            continue
        m = (t >= a) & (t < b) & np.isfinite(y)
        if m.sum() < 3:
            continue
        v = y[m]
        mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
        if own_z:
            if not sd > 0:
                continue
            v = (v - mu) / sd
        f = linfit((t[m] - a) / 60.0, v)
        out.append({"period": k, "from_s": a, "to_s": b, "slope_per_min": f["slope"], "intercept": f["intercept"],
                    "r2": f["r2"], "n": f["n"], "mean": mu, "sd": sd})
    return out


def first_success_split(trials):
    """One mouse's pup trials -> (first retrieved trial row or None, list of not-retrieved rows, reason).

    `reason` is '' when both kinds exist, otherwise why the mouse is skipped.
    """
    g = trials[trials["kind"] == "pup"].copy()
    g["_k"] = pd.to_numeric(g["trial"], errors="coerce")
    g = g.sort_values(["_k", "start_s"], kind="stable")
    ok = g[(g["outcome"] == "retrieved") & np.isfinite(g["start_s"])]
    bad = g[(g["outcome"] == "not_retrieved") & np.isfinite(g["start_s"])]
    first = ok.iloc[0] if len(ok) else None
    reason = ""
    if first is None and not len(bad):
        reason = "no retrieved and no not-retrieved trial"
    elif first is None:
        reason = "no retrieved trial"
    elif not len(bad):
        reason = "no not-retrieved trial"
    return first, [r for _, r in bad.iterrows()], reason


# ---------------------------------------------------------------------------------------------
# Event tables with other column names
# ---------------------------------------------------------------------------------------------

ROLES = ["recording", "mouse", "condition", "trial", "kind", "start", "reach", "end", "outcome", "note"]
ROLE_LABEL = {"recording": "Recording (file name)", "mouse": "Mouse", "condition": "Condition / group",
              "trial": "Trial number", "kind": "Kind (pup / chow)", "start": "Door opens (time)",
              "reach": "Reaches the pup (time)", "end": "Retrieved / trial end (time)",
              "outcome": "Outcome", "note": "Note"}
ROLE_ALIASES = {
    "recording": ["recording", "recording name", "file", "filename", "file name", "ppd", "session"],
    "mouse": ["mouse", "mouse id", "animal", "animal id", "subject", "subject id", "id", "mouse label"],
    "condition": ["condition", "group", "state", "cohort", "treatment"],
    "trial": ["trial", "trial number", "trial no", "trial num", "trial id", "pup", "pup number"],
    "kind": ["kind", "type", "event type", "stimulus"],
    "start": ["start s", "door", "door open", "door opens", "door opening", "pup in", "start", "trial start",
              "onset", "t door"],
    "reach": ["reach s", "reach", "reached", "reaches pup", "time to reach pup", "contact", "approach", "t reach"],
    "end": ["end s", "retrieved", "retrieval", "retreived", "retrieve", "end", "trial end", "stop", "t end",
            "t retrieved"],
    "outcome": ["outcome", "result", "success", "successful", "status", "retrieved?"],
    "note": ["note", "notes", "comment", "comments", "remarks"],
}
TIME_UNITS = ["Auto", "Seconds", "Minutes:seconds (5:11 or 5.11)", "Minutes (decimal)"]
_KEYWORDS = re.compile(r"(?i)door|pup|retr|maze")


def _key(text):
    return re.sub(r"[^a-z0-9?]+", " ", str(text).lower()).strip()


def _time_like(values):
    """Share of the non-empty values that read as a time or a number."""
    v = [str(x).strip() for x in values if str(x).strip() not in ("", "nan", "None")]
    if not v:
        return 0.0
    hit = sum(1 for x in v if re.match(r"^\d+(?:[.:]\d+){0,2}\b", x))
    return hit / len(v)


def guess_mapping(columns, df=None):
    """{role: column name or None} for a one-row-per-trial table with any column names."""
    cols = [str(c) for c in columns]
    keys = {c: _key(c) for c in cols}
    used, out = set(), {}

    def score(role, c):
        k = keys[c]
        best = 0
        for a in ROLE_ALIASES[role]:
            if k == a:
                best = max(best, 4)
            elif k.startswith(a + " ") or k.endswith(" " + a):
                best = max(best, 3)
            elif a in k and len(a) >= 4:
                best = max(best, 2)
        if best and df is not None and c in df.columns:
            tl = _time_like(df[c])
            if role in ("start", "reach", "end") and tl < 0.5:
                best = 0
            if role == "outcome" and tl > 0.8 and df[c].astype(str).str.contains(r"[:.]").mean() > 0.5:
                best = 0
        return best

    for role in ("start", "reach", "end", "outcome", "recording", "mouse", "trial", "condition", "kind", "note"):
        cand = sorted(((score(role, c), -i, c) for i, c in enumerate(cols) if c not in used), reverse=True)
        if cand and cand[0][0] > 0:
            out[role] = cand[0][2]
            used.add(cand[0][2])
        else:
            out[role] = None
    return {r: out.get(r) for r in ROLES}


def mapping_problems(mapping):
    """What is still missing before a mapped table can be used ([] when it is ready)."""
    miss = []
    if not mapping.get("start"):
        miss.append("the door-opening time")
    if not (mapping.get("recording") or mapping.get("mouse")):
        miss.append("the recording or the mouse")
    if not (mapping.get("end") or mapping.get("outcome")):
        miss.append("the retrieval time or the outcome")
    return miss


def table_shape(path):
    """'events' (the clean CSV), 'wide' (the lab sheet as CSV), 'long' (one row per trial, other
    column names) or '' when the CSV is not a maze table."""
    import csv
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            head = [row for _, row in zip(range(10), csv.reader(fh))]
    except Exception:
        return ""
    if not head:
        return ""
    if looks_like_events(head[0]):
        return "events"
    for row in head:
        roles = [r for r, _ in _header_roles(row).values()]
        if "start" in roles and "end" in roles and (roles.count("start") > 1 or not any(
                _key(c) in ROLE_ALIASES["trial"] for c in row)):
            return "wide"
    m = guess_mapping(head[0])
    named = _KEYWORDS.search(" ".join(head[0])) or "maze" in Path(path).name.lower()
    return "long" if not mapping_problems(m) and named else ""


def read_table_csv(path):
    """Any CSV as text cells (for the column-mapping step)."""
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", encoding_errors="replace")


def _text_outcome(text):
    s = str(text).strip().lower()
    if not s:
        return None
    if re.search(r"partial", s):
        return "partial"
    if re.search(r"\b(no|not|non|fail\w*|unsuccess\w*|false|0|n|time\s*out|timeout)\b", s):
        return "not_retrieved"
    if re.search(r"\b(yes|y|true|1|success\w*|retr\w*|done)\b", s):
        return "retrieved"
    return None


def _time_value(raw, unit):
    """One cell of a mapped time column -> parse_time_cell-style dict."""
    txt = str(raw).strip()
    if unit == TIME_UNITS[2]:
        return parse_time_cell(txt)
    out = {"sec": None, "note": "", "raw": txt, "flag": ""}
    if not txt or txt.lower() in ("nan", "none"):
        out["raw"] = ""
        return out
    m = re.match(r"^\s*(\d+(?:\.\d+)?)(?![:\d])\s*(.*)$", txt)
    if not m:
        return parse_time_cell(txt) if ":" in txt else {**out, "note": txt}
    out["sec"] = float(m.group(1)) * (60.0 if unit == TIME_UNITS[3] else 1.0)
    out["note"] = m.group(2).strip(" ,;()")
    return out


def apply_mapping(df, mapping, unit="Auto", source=""):
    """A one-row-per-trial table with any column names -> rows like `read_workbook` gives
    (plus `recording` when the table names one). -> (rows DataFrame, messages)"""
    msgs = []
    get = lambda role: (df[mapping[role]].astype(str).str.strip() if mapping.get(role) in df.columns
                        else pd.Series([""] * len(df), index=df.index))
    tcols = [mapping[r] for r in ("start", "reach", "end") if mapping.get(r) in df.columns]
    if unit == TIME_UNITS[0]:
        colon = any(df[c].astype(str).str.contains(":").any() for c in tcols)
        unit = TIME_UNITS[2] if colon else TIME_UNITS[1]
    rec, mouse, cond, trial, kind = (get(r) for r in ("recording", "mouse", "condition", "trial", "kind"))
    out_txt, note = get("outcome"), get("note")
    st_, re_, en_ = ([_time_value(v, unit) for v in get(r)] for r in ("start", "reach", "end"))
    rows = []
    counter = {}
    for i in range(len(df)):
        s, a, e = st_[i], re_[i], en_[i]
        if s["sec"] is None and a["sec"] is None and e["sec"] is None:
            continue
        who = rec.iloc[i] or mouse.iloc[i]
        if not who:
            continue
        is_chow = "chow" in (kind.iloc[i] + " " + trial.iloc[i]).lower()
        tr = re.sub(r"\.0$", "", trial.iloc[i])
        m = re.search(r"\d+", tr)
        if is_chow:
            tr = "chow"
        elif m:
            tr = str(int(m.group(0)))
        else:
            counter[who] = counter.get(who, 0) + 1
            tr = str(counter[who])
        oc = _text_outcome(out_txt.iloc[i]) if mapping.get("outcome") else None
        if oc is None:
            oc = _outcome(" ".join((e["note"], note.iloc[i], out_txt.iloc[i])), e["sec"] is not None)
        label = mouse.iloc[i] or rec.iloc[i]
        notes = [x for x in (note.iloc[i], _clean_note(e["note"]), s["note"], a["note"]) if x]
        rows.append({"source": source, "sheet": rec.iloc[i], "sheet_date": recording_date(rec.iloc[i]),
                     "mouse_label": label, "recording": rec.iloc[i],
                     "mouse": mouse_name(label), "condition": cond.iloc[i] or condition_of(label, rec.iloc[i]),
                     "trial": tr, "kind": "chow" if is_chow else "pup",
                     "start_s": s["sec"], "reach_s": a["sec"], "end_s": None if is_chow else e["sec"],
                     "outcome": "" if is_chow else oc, "note": "; ".join(dict.fromkeys(notes)),
                     "check": "; ".join(f for f in (s["flag"], a["flag"], e["flag"]) if f),
                     "as_entered": " | ".join(x["raw"] or "-" for x in (s, a, e))})
    cols = ["source", "sheet", "sheet_date", "mouse_label"] + EVENT_COLS
    out = pd.DataFrame(rows, columns=cols)
    for c in ("start_s", "reach_s", "end_s"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    if not len(out):
        msgs.append(f"{source}: no row has a usable time with these columns.")
    return out, msgs


def build_folder(folder, workbooks=None, write=True):
    """Make `linear_maze_events.csv` for one folder of .ppd files. -> (events, messages)."""
    folder = Path(folder)
    ppds = sorted(folder.glob("*.ppd"))
    books = [Path(w) for w in (workbooks or [])] or sorted(
        p for p in folder.iterdir() if p.suffix.lower() in (".xlsm", ".xlsx") and not p.name.startswith("~$"))
    tables, msgs = [], []
    for b in books:
        df, m = read_workbook(b)
        tables.append(df)
        msgs += m
    durations = {p.stem: ppd_info(p)[0] for p in ppds}
    ev, m = assign([], tables, [p.stem for p in ppds])
    msgs += m
    ev = validate(ev, durations)
    for p in ppds:
        if p.stem not in set(ev["recording"]):
            d = durations.get(p.stem)
            msgs.append(f"{p.name}: no event times found" + (f" (recording is only {mmss(d)} long)"
                                                             if d and d < 240 else ""))
    if write and len(ev):
        to_csv_table(ev).to_csv(folder / CSV_NAME, index=False)
    return ev, msgs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Write linear_maze_events.csv next to the .ppd files of a folder.")
    ap.add_argument("folder")
    ap.add_argument("--workbook", action="append", help="event workbook(s); default: those in the folder")
    a = ap.parse_args()
    events, messages = build_folder(a.folder, a.workbook)
    print(f"{len(events)} rows for {events['recording'].nunique() if len(events) else 0} recording(s)"
          + (f" -> {Path(a.folder) / CSV_NAME}" if len(events) else ""))
    for line in messages:
        print("  note:", line)
    for r in events[events["check"] != ""].itertuples():
        print(f"  check: {r.recording} trial {r.trial}: {r.check}")
