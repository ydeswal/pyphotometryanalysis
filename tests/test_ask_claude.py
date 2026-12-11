"""Checks of the Ask Claude summary and link (no network, no Streamlit page).
Run:  python tests/test_ask_claude.py"""
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import ask_claude as ac  # noqa: E402


def recording(name="M1_refeed", n=600):
    t = np.arange(n, dtype=float)
    z = np.zeros(n)
    z[300] = 5.0
    df = pd.DataFrame({"time_sec": t, "G_dFF_percent": z * 2.0, "G_z_dFF": z,
                       "clock_time": pd.Timestamp("2026-11-04 14:00:00") + pd.to_timedelta(t, unit="s")})
    return {"name": name, "df": df, "settings": {"fit_R2": 0.8123, "pipeline": "Douglass 2025", "warnings": []}}


def test_context_has_the_numbers():
    c = ac.build_context([recording()], None, "G", view={"display mode": "One recording at a time", "x": None},
                         groups={"M1_refeed": "Fasted"}, events={"M1_refeed": [(120.0, "food in")]})
    assert "M1_refeed" in c and "group Fasted" in c and "405 fit R² 0.812" in c
    assert "max 5 at" in c and "2:05:00 PM" in c and "rec 00:05:00" in c      # the peak, at its clock and rec time
    assert "food in at 00:02:00.0" in c
    assert "display mode = One recording at a time" in c and "x =" not in c
    assert "No FED3 data loaded." in c


def test_empty():
    assert "No photometry recording loaded." in ac.build_context([], None, "G")


def test_link_round_trips():
    p = ac.build_prompt("Is the peak real? 50% & more", ac.build_context([recording()], None, "G"))
    url, short = ac.claude_url(p)
    assert not short and url.startswith("https://claude.ai/new?q=")
    assert urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["q"][0] == p


def test_long_prompt_is_cut_but_keeps_the_question():
    ctx = ac.build_context([recording(f"M{i}") for i in range(40)], None, "G")
    assert "and 16 more recordings" in ctx
    url, short = ac.claude_url(ac.build_prompt("What changed?", ctx))
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["q"][0]
    assert short and len(q) <= ac.URL_TEXT_LIMIT and q.endswith("MY QUESTION: What changed?")


def test_no_key_code_left():
    root = Path(__file__).resolve().parents[1]
    assert not (root / "lib" / "ai_chat.py").exists()
    for f in [root / "app.py", *sorted((root / "lib").glob("*.py"))]:
        s = f.read_text(encoding="utf-8")
        assert "ai_chat" not in s and "API_KEY" not in s and "st.secrets" not in s, f.name


if __name__ == "__main__":
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
