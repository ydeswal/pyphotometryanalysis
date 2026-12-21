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
VERSION = 2
EXT = ".pyphot"

VALUE_WIDGETS = ("checkbox", "toggle", "radio", "selectbox", "multiselect", "select_slider", "slider", "text_input",
                 "text_area", "number_input", "color_picker", "segmented_control", "pills")
OTHER_WIDGETS = ("button", "download_button", "file_uploader", "data_editor", "plotly_chart", "dataframe",
                 "form_submit_button", "chat_input", "camera_input", "audio_input", "link_button", "date_input",
                 "time_input")
SKIP_KEYS = {"results", "_tp_spans", "_tp_anchors", "derived_results", "staged", "stage_dir", "fed_staged", "fed_dir", "fed_sig", "fed_data",
             "upload_gen", "fed_gen", "auto_run", "file_events", "init", "ai_keys", "chat_password", "_proc_prev"}
PRIVATE = ("ai_key", "password", "secret", "token", "api_key")
TIME_COLS = ("time_sec", "clock_unix", "elapsed_sec")
DT_FMT = "%Y-%m-%d %H:%M:%S.%f"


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
        if k in SKIP_KEYS or k.startswith("_") or k.startswith("FormSubmitter") or \
                any(w in k.lower() for w in PRIVATE):
            continue
        kind = reg.get(k)
        if kind is not None and kind not in VALUE_WIDGETS:
            continue
        try:
            out[k] = {"kind": kind, "value": _enc(state[key])}
        except (TypeError, ValueError):
            continue
    return out


def _hms(t):
    out = []
    for x in t:
        sec = int(round(float(x)))
        out.append(f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}")
    return out


def _same_nan(a, b):
    return np.array_equal(np.isfinite(a), np.isfinite(b))


def compact(df):
    """Shrink a results table for saving. Returns (table, recipe); expand(table, recipe) gives it back.

    Exact duplicates and exact linear copies (dF/F in %, z-scores, hours, clock seconds) are rebuilt from the
    column they copy; text clocks are stored as numbers; signals as 32-bit floats (7 significant digits);
    regular time stamps as whole microseconds."""
    recipe = {"order": [str(c) for c in df.columns], "derive": {}, "dtypes": {}, "us": [], "f32": [], "ms": {}}
    keep = {}
    restored = {}
    n = len(df)
    sub = np.unique(np.linspace(0, max(n - 1, 0), min(n, 4000)).astype(int)) if n else np.array([], int)
    for c in df.columns:
        c = str(c)
        col = df[c]
        recipe["dtypes"][c] = str(col.dtype)
        if col.dtype.kind in "OSU" or str(col.dtype) in ("string", "str"):
            v = col.astype(str).to_numpy()
            if "time_sec" in restored and n and (v == np.asarray(_hms(restored["time_sec"]), dtype=object)).all():
                recipe["derive"][c] = {"hms": "time_sec"}
                continue
            try:
                ts = pd.to_datetime(pd.Series(v), format=DT_FMT)
                back = ts.dt.strftime(DT_FMT).str[:-3].to_numpy()
                if n and (back == v).all():
                    ms = ts.astype("datetime64[ms]").astype("int64").to_numpy()
                    keep[f"__ms__{c}"] = ms
                    recipe["ms"][c] = f"__ms__{c}"
                    continue
            except (ValueError, TypeError):
                pass
            keep[c] = col
            continue
        if col.dtype.kind in "iub":
            keep[c] = pd.to_numeric(col, downcast="integer") if col.dtype.kind in "iu" else col
            restored[c] = col.to_numpy()
            continue
        if col.dtype.kind != "f":
            keep[c] = col
            continue
        y = col.to_numpy(dtype=float)
        fin = np.isfinite(y)
        done = False
        is_time = c in TIME_COLS or c.endswith(("_unix", "_hours"))
        if fin.sum() >= 3:
            tol = 1e-6 if is_time else max(1e-6 * np.nanstd(y[fin]), 4e-7 * np.nanmax(np.abs(y[fin])))
            ys = y[sub]
            for src, r in restored.items():
                if r.dtype.kind != "f" or not _same_nan(r, y):
                    continue
                rs = r[sub]
                ok = np.isfinite(rs) & np.isfinite(ys)
                if ok.sum() < 3 or np.ptp(rs[ok]) == 0:
                    continue
                a, b = np.polyfit(rs[ok], ys[ok], 1)
                if not (np.isfinite(a) and np.isfinite(b)) or a == 0:
                    continue
                if np.nanmax(np.abs(a * rs[ok] + b - ys[ok])) > tol:
                    continue
                err = np.abs(a * r[fin] + b - y[fin])
                if err.max() <= tol:
                    recipe["derive"][c] = {"lin": [src, float(a), float(b)]}
                    restored[c] = a * r + b
                    done = True
                    break
        if done:
            continue
        if c in TIME_COLS and fin.all() and n:
            us = np.round(y * 1e6)
            if np.abs(us).max() < 2 ** 62 and np.abs(us / 1e6 - y).max() <= 1e-6:
                keep[c] = us.astype(np.int64)
                recipe["us"].append(c)
                restored[c] = us.astype(np.int64) / 1e6
                continue
        if c in TIME_COLS or c.endswith("_unix"):
            keep[c] = y
            restored[c] = y
            continue
        y32 = y.astype(np.float32)
        keep[c] = y32
        recipe["f32"].append(c)
        restored[c] = y32.astype(float)
    return pd.DataFrame(keep, index=range(n)) if keep else pd.DataFrame(index=range(n)), recipe


def expand(df, recipe):
    if not recipe:
        return df
    out = {}
    for c in recipe.get("us", []):
        if c in df.columns:
            df[c] = df[c].to_numpy(dtype=np.int64) / 1e6
    for c in recipe.get("f32", []):
        if c in df.columns:
            df[c] = df[c].to_numpy(dtype=float)
    for c, src in recipe.get("ms", {}).items():
        ts = pd.to_datetime(df[src].to_numpy(dtype=np.int64), unit="ms")
        out[c] = pd.Series(ts.strftime(DT_FMT), index=df.index).str[:-3]
    have = {c: df[c] for c in df.columns if not str(c).startswith("__ms__")}
    have.update(out)
    for c in recipe["order"]:
        spec = recipe.get("derive", {}).get(c)
        if spec is None:
            continue
        if "lin" in spec:
            src, a, b = spec["lin"]
            have[c] = a * np.asarray(have[src], dtype=float) + b
        elif "hms" in spec:
            have[c] = _hms(np.asarray(have[spec["hms"]], dtype=float))
    res = pd.DataFrame({c: have[c] for c in recipe["order"] if c in have}, index=df.index)
    for c, dt in recipe.get("dtypes", {}).items():
        if c in res.columns and dt.startswith(("int", "uint")) and str(res[c].dtype) != dt:
            try:
                res[c] = res[c].astype(dt)
            except (TypeError, ValueError):
                pass
    return res


def _write_df(zf, path, df):
    buf = io.BytesIO()
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        small, recipe = compact(df)
        tab = pa.Table.from_pandas(small, preserve_index=False)
        floats = [f.name for f in tab.schema if pa.types.is_floating(f.type)]
        us = [c for c in recipe["us"] + list(recipe["ms"].values()) if c in small.columns]
        enc = {c: "DELTA_BINARY_PACKED" for c in us}
        dict_cols = [f.name for f in tab.schema if f.name not in us and f.name not in floats]
        pq.write_table(tab, buf, compression="zstd", compression_level=6, use_dictionary=dict_cols or False,
                       use_byte_stream_split=floats or False, column_encoding=enc or None)
        zf.writestr(path + ".parquet", buf.getvalue(), compress_type=zipfile.ZIP_STORED)
        return path + ".parquet", recipe
    except Exception:
        zf.writestr(path + ".csv", df.to_csv(index=False), compress_type=zipfile.ZIP_DEFLATED)
        return path + ".csv", None


def _read_df(zf, path, recipe=None):
    with zf.open(path) as fh:
        data = io.BytesIO(fh.read())
    df = pd.read_parquet(data) if path.endswith(".parquet") else pd.read_csv(data)
    return expand(df, recipe)


def _pack_result(zf, r, prefix):
    entry = {}
    for k, v in r.items():
        if isinstance(v, pd.DataFrame):
            f, recipe = _write_df(zf, f"{prefix}_{k}", v)
            entry[k] = {"__file__": f, "__recipe__": recipe}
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
            out[k] = _read_df(zf, v["__file__"], v.get("__recipe__"))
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
                parts = [x for x in str(e.get("label", "")).replace("\\", "/").split("/") if x not in ("", ".", "..")]
                folder = "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in parts[-2])[:120] \
                    if len(parts) > 1 else "files"
                dest = work / group / (folder or "files") / Path(arc).name[4:]
                k = 2
                while dest.exists():
                    dest = dest.with_name(f"{Path(arc).name[4:].rsplit('.', 1)[0]}_{k}.{Path(arc).suffix.lstrip('.')}")
                    k += 1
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
    Path(state_obj["stage_dir"]).mkdir(parents=True, exist_ok=True)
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
