"""Save a whole analysis to one .pyphot file and open it again."""

from __future__ import annotations

import datetime as _dt
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FORMAT = "pyphot-analysis"
VERSION = 1
EXT = ".pyphot"

VALUE_WIDGETS = ("checkbox", "toggle", "radio", "selectbox", "multiselect", "select_slider", "slider", "text_input",
                 "text_area", "number_input", "color_picker", "segmented_control", "pills")
OTHER_WIDGETS = ("button", "download_button", "file_uploader", "data_editor", "plotly_chart", "dataframe",
                 "form_submit_button", "chat_input", "camera_input", "audio_input", "link_button", "date_input",
                 "time_input")
SKIP_KEYS = {"results", "derived_results", "staged", "stage_dir", "fed_staged", "fed_dir", "fed_sig", "fed_data",
             "upload_gen", "fed_gen", "auto_run", "file_events", "init"}


def _registry():
    return sys.__dict__.setdefault("_pp_widget_kinds", {})


def _pending():
    import streamlit as st
    return st.session_state.setdefault("_pp_restore_widgets", {})


def _ok_for(kind, value, args, kwargs):
    opts = kwargs.get("options", args[1] if len(args) > 1 else None)
    if kind in ("checkbox", "toggle"):
        return isinstance(value, bool)
    if kind == "number_input":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind in ("text_input", "text_area", "color_picker"):
        return isinstance(value, str)
    if kind == "slider":
        nums = value if isinstance(value, (list, tuple)) else [value]
        return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums)
    try:
        opts = list(opts) if opts is not None else None
    except TypeError:
        return False
    if opts is None:
        return False
    if kind in ("multiselect", "pills", "segmented_control") and isinstance(value, list):
        return all(v in opts for v in value)
    return value in opts


def install():
    """Record which key belongs to which kind of widget, and put back saved values when a widget is drawn."""
    import functools

    import streamlit as st
    from streamlit.delta_generator import DeltaGenerator

    reg = _registry()

    def wrap(name, orig):
        @functools.wraps(orig)
        def w(self, *args, **kwargs):
            key = kwargs.get("key")
            if key is not None:
                reg[str(key)] = name
                if name in VALUE_WIDGETS:
                    pend = _pending()
                    if key in pend:
                        val = pend.pop(key)
                        if _ok_for(name, val, args, kwargs):
                            st.session_state[key] = tuple(val) if name == "slider" and isinstance(val, list) \
                                else val
            return orig(self, *args, **kwargs)
        w._pp_wrapped = True
        return w

    for name in VALUE_WIDGETS + OTHER_WIDGETS:
        orig = getattr(DeltaGenerator, name, None)
        if orig is None:
            continue
        base = getattr(orig, "__wrapped__", orig) if getattr(orig, "_pp_wrapped", False) else orig
        wrapped = wrap(name, base)
        setattr(DeltaGenerator, name, wrapped)
        main = getattr(st, "_main", None)
        if main is not None and hasattr(st, name):
            setattr(st, name, functools.partial(wrapped, main))


def _enc(v):
    if isinstance(v, (str, bool, type(None))):
        return v
    if isinstance(v, (int, float)):
        return v if not (isinstance(v, float) and not np.isfinite(v)) else {"__float__": str(v)}
    if isinstance(v, np.generic):
        return _enc(v.item())
    if isinstance(v, tuple):
        return {"__tuple__": [_enc(x) for x in v]}
    if isinstance(v, list):
        return [_enc(x) for x in v]
    if isinstance(v, np.ndarray):
        return {"__nd__": [_enc(x) for x in v.tolist()]}
    if isinstance(v, pd.DataFrame):
        return {"__df__": json.loads(v.to_json(orient="split", date_format="iso"))}
    if isinstance(v, (pd.Timestamp, _dt.datetime, _dt.date)):
        return {"__ts__": pd.Timestamp(v).isoformat()}
    if isinstance(v, dict):
        if set(v) & {"edited_rows", "added_rows", "deleted_rows"}:
            raise TypeError("editor state")
        return {"__dict__": [[_enc(k), _enc(x)] for k, x in v.items()]}
    raise TypeError(type(v).__name__)


def _dec(v):
    if isinstance(v, list):
        return [_dec(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "__float__" in v:
        return float(v["__float__"])
    if "__tuple__" in v:
        return tuple(_dec(x) for x in v["__tuple__"])
    if "__nd__" in v:
        return np.asarray(_dec(v["__nd__"]))
    if "__df__" in v:
        return pd.read_json(io.StringIO(json.dumps(v["__df__"])), orient="split", dtype=False, convert_dates=False)
    if "__ts__" in v:
        return pd.Timestamp(v["__ts__"])
    if "__dict__" in v:
        return {_dec(k) if not isinstance(k, list) else tuple(k): _dec(x) for k, x in v["__dict__"]}
    return v


def snapshot_state(state):
    reg = _registry()
    out = {}
    for key in list(state.keys()):
        k = str(key)
        if k in SKIP_KEYS or k.startswith("_") or k.startswith("FormSubmitter"):
            continue
        kind = reg.get(k)
        if kind is not None and kind not in VALUE_WIDGETS:
            continue
        try:
            out[k] = {"kind": kind, "value": _enc(state[key])}
        except (TypeError, ValueError):
            continue
    return out


def _write_df(zf, path, df):
    buf = io.BytesIO()
    try:
        df.to_parquet(buf, compression="zstd", index=False)
        zf.writestr(path + ".parquet", buf.getvalue(), compress_type=zipfile.ZIP_STORED)
        return path + ".parquet"
    except Exception:
        zf.writestr(path + ".csv", df.to_csv(index=False), compress_type=zipfile.ZIP_DEFLATED)
        return path + ".csv"


def _read_df(zf, path):
    with zf.open(path) as fh:
        data = io.BytesIO(fh.read())
    return pd.read_parquet(data) if path.endswith(".parquet") else pd.read_csv(data)


def _pack_result(zf, r, prefix):
    entry = {}
    for k, v in r.items():
        if isinstance(v, pd.DataFrame):
            entry[k] = {"__file__": _write_df(zf, f"{prefix}_{k}", v)}
        else:
            try:
                entry[k] = _enc(v)
            except TypeError:
                entry[k] = _enc(json.loads(json.dumps(v, default=str)))
    return entry


def _unpack_result(zf, entry):
    out = {}
    for k, v in entry.items():
        if isinstance(v, dict) and "__file__" in v:
            out[k] = _read_df(zf, v["__file__"])
        else:
            out[k] = _dec(v)
    return out


def save(target, *, name, results, derived, state, inputs=None, fed_files=None, include_inputs=True,
         app_version=""):
    """target: a path or a binary file object. inputs / fed_files: {name inside the analysis: path on disk}."""
    derived_names = {d["name"] for d in derived}
    plain = [r for r in results if r["name"] not in derived_names]
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        manifest = {"format": FORMAT, "version": VERSION, "name": name, "app_version": app_version,
                    "saved_at": _dt.datetime.now().isoformat(timespec="seconds"),
                    "results": [_pack_result(zf, r, f"results/{i:03d}") for i, r in enumerate(plain)],
                    "derived": [_pack_result(zf, r, f"derived/{i:03d}") for i, r in enumerate(derived)],
                    "state": state, "inputs": [], "fed": []}
        for group, files, flag in (("inputs", inputs or {}, include_inputs), ("fed", fed_files or {}, True)):
            if not flag:
                continue
            for i, (label, path) in enumerate(files.items()):
                p = Path(path)
                if not p.is_file():
                    continue
                arc = f"{group}/{i:03d}_{p.name}"
                zf.write(p, arc)
                manifest[group].append({"label": label, "file": arc})
        zf.writestr("manifest.json", json.dumps(manifest))


def read_info(source):
    with zipfile.ZipFile(source) as zf:
        m = json.loads(zf.read("manifest.json"))
    if m.get("format") != FORMAT:
        raise ValueError("This is not a saved pyPhotometry analysis.")
    return m


def load(source, work_dir=None):
    """-> dict(name, results, derived, state, inputs {label: path}, fed {label: path}, saved_at)."""
    work = Path(work_dir or tempfile.mkdtemp(prefix="pyphot_open_"))
    with zipfile.ZipFile(source) as zf:
        m = json.loads(zf.read("manifest.json"))
        if m.get("format") != FORMAT:
            raise ValueError("This is not a saved pyPhotometry analysis.")
        if int(m.get("version", 0)) > VERSION:
            raise ValueError("This analysis was saved by a newer version of the app. Update the app first.")
        results = [_unpack_result(zf, e) for e in m.get("results", [])]
        derived = [_unpack_result(zf, e) for e in m.get("derived", [])]
        files = {}
        for group in ("inputs", "fed"):
            files[group] = {}
            for e in m.get(group, []):
                arc = e["file"]
                if ".." in Path(arc).parts or Path(arc).is_absolute():
                    continue
                dest = work / group / Path(arc).name[4:]
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(arc) as src, open(dest, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
                files[group][e["label"]] = str(dest)
    state = {}
    for k, v in (m.get("state") or {}).items():
        try:
            state[k] = {"kind": v.get("kind"), "value": _dec(v.get("value"))}
        except Exception:
            continue
    return {"name": m.get("name", ""), "saved_at": m.get("saved_at", ""), "results": results, "derived": derived,
            "state": state, "inputs": files["inputs"], "fed": files["fed"], "work_dir": str(work)}


def apply(state_obj, loaded):
    """Put a loaded analysis into st.session_state. Widget values are applied when each widget is drawn."""
    pend = {}
    for k, item in loaded["state"].items():
        if k in SKIP_KEYS:
            continue
        val = item["value"]
        if item.get("kind") in VALUE_WIDGETS:
            pend[k] = list(val) if isinstance(val, tuple) else val
            continue
        if (k.endswith("_ver") or k.endswith("_gen")) and isinstance(val, int):
            val = int(state_obj.get(k, 0) or 0) + int(val) + 1
        state_obj[k] = val
    state_obj["_pp_restore_widgets"] = pend
    state_obj["staged"] = dict(loaded["inputs"])
    state_obj["stage_dir"] = str(Path(loaded["work_dir"]) / "inputs")
    state_obj["fed_staged"] = dict(loaded["fed"])
    state_obj["fed_dir"] = str(Path(loaded["work_dir"]) / "fed")
    for k in ("fed_data", "fed_sig", "auto_run"):
        state_obj.pop(k, None)
    state_obj["derived_results"] = list(loaded["derived"])
    names = {r["name"] for r in loaded["results"]}
    state_obj["results"] = list(loaded["results"]) + [d for d in loaded["derived"] if d["name"] not in names]
    state_obj["grp_editor_ver"] = int(state_obj.get("grp_editor_ver", 0) or 0) + 1
    state_obj["upload_gen"] = int(state_obj.get("upload_gen", 0) or 0) + 1
    state_obj["fed_gen"] = int(state_obj.get("fed_gen", 0) or 0) + 1


def find_saved(limit=40):
    """Saved analyses in the usual places on this computer (newest first)."""
    home = Path.home()
    seen, out = set(), []
    for d in (home / "Desktop", home / "Documents", home / "Downloads", home / "Documents" / "PyPhotometry"):
        if not d.is_dir():
            continue
        try:
            for p in d.glob(f"*{EXT}"):
                if p.is_file() and p.resolve() not in seen:
                    seen.add(p.resolve())
                    out.append(p)
        except OSError:
            continue
    out.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return out[:limit]


def desktop():
    d = Path.home() / "Desktop"
    return d if d.is_dir() else None


def safe_filename(name):
    keep = "".join(c if c.isalnum() or c in " -_.()" else "_" for c in str(name)).strip(" .")
    return keep or "analysis"


def unique_path(folder, name):
    base = safe_filename(name)
    p = Path(folder) / f"{base}{EXT}"
    i = 2
    while p.exists():
        p = Path(folder) / f"{base} ({i}){EXT}"
        i += 1
    return p
