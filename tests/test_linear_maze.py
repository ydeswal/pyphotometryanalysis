"""Checks of reading linear maze sheets typed in the ways the lab types them.
Run:  python tests/test_linear_maze.py   (or pytest tests/test_linear_maze.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import linear_maze as lm  # noqa: E402

LAB_HEAD = ["Mouse no:", "Pup in/Door open", "time to reach pup", "pup1 retreived",
            "Pup in/Door open", "time to reach pup", "pup2 retreived", "chow drop"]


def sheet(rows, title="12.20.26 Group 7 Linear"):
    return (title, [[lm._Cell(v) for v in r] for r in rows])


def parse(*sheets):
    return lm._parse_sheets(list(sheets), "book.xlsx")


def test_lactating_written_as_L():
    assert lm.condition_of("P11 (L)") == "lactating"
    assert lm.condition_of("P13(L)") == "lactating"
    assert lm.condition_of("P12 (NL)") == "non-lactating"
    assert lm.condition_of("gp7_P11_linearmaze-2026-12-20-110631") == ""


def test_trials_typed_past_chow_under_a_second_header():
    # trial 3's door went in the chow column; trial 3 reach/end and trial 4 sit under a sub-header
    df, msgs = parse(sheet([
        LAB_HEAD,
        ["P11 (L)", "5.00", "5.09", "5.19", "8.37", "8.44", "8.49", "23.48"],
        [None] * 8 + ["reach", "retreived", "pup 4", "reach", "retreived", "chow"],
        ["P13(L)", "5.00", "5.11", "8.13(not retreived)", "11.13", "11.23", "14.23(not retreived)",
         "17.23(pup)", "17.31", "20.36(not retreived)", "23.36", "23.48", "(26.48 (not retreived)", "40"],
    ]))
    p13 = df[df.mouse == "P13"].set_index("trial")
    assert list(p13.index) == ["1", "2", "3", "4", "chow"]
    assert (p13.loc["3", "start_s"], p13.loc["3", "reach_s"], p13.loc["3", "end_s"]) == (1043, 1051, 1236)
    assert (p13.loc["4", "start_s"], p13.loc["4", "end_s"]) == (1416, 1608)
    assert p13.loc["4", "outcome"] == "not_retrieved"
    assert p13.loc["chow", "start_s"] == 2400
    p11 = df[df.mouse == "P11"].set_index("trial")
    assert p11.loc["chow", "start_s"] == 1428 and "3" not in p11.index
    assert not msgs


def test_chow_cell_marked_pup_is_a_trial():
    df, _ = parse(sheet([LAB_HEAD, ["P14 (L)", "5.00", "5.14", "8.24", "11.24", "11.32", "14.24", "17.24 (pup)"]]))
    t = df[df.trial == "3"].iloc[0]
    assert t.kind == "pup" and t.start_s == 1044 and not (df.kind == "chow").any()


def test_times_in_columns_with_no_heading_are_reported():
    _, msgs = parse(sheet([LAB_HEAD, ["P11", "5.00", "5.09", "5.19", "8.37", "8.44", "8.49", "23.48", "", "30.00"]]))
    assert any("column J" in m for m in msgs)


def test_template_read_from_visible_columns_without_hidden_one():
    head = ["label (automatic)", "Mouse ID", "Condition"]
    for k in (1, 2):
        head += ["Door open", "Reached pup", "Trial ended at", "Got the pup?"] + ([f"Pup {k} retrieved"] if k == 1 else [])
    head += ["Chow drop", "Notes"]
    df, msgs = parse(sheet([head, [None, "P12", "non-lactating", "5:00", "5:14", "8:07", "No", None,
                                   "11:17", "11:25", "11:30", "Yes", "24:13", "door stuck"]], "Day 1"))
    t = df.set_index("trial")
    assert t.loc["1", "outcome"] == "not_retrieved" and t.loc["1", "end_s"] == 487
    assert t.loc["2", "outcome"] == "retrieved" and t.loc["2", "end_s"] == 690
    assert t.loc["1", "condition"] == "non-lactating" and "door stuck" in t.loc["1", "note"]
    assert t.loc["chow", "start_s"] == 1453 and not msgs


def test_same_mouse_in_two_sheets_uses_the_fuller_one():
    rec = ["gp7_P13_linearmaze-2026-12-20-121758"]
    four, _ = parse(sheet([LAB_HEAD, ["P13", "5.00", "5.11", "8.13", "11.13", "11.23", "14.23", "29.48"]]))
    six, _ = parse(sheet([LAB_HEAD, ["P13", "5.00", "5.11", "8.13", "11.13", "11.23", "14.23", "29.48(pup)",
                                     "", "", "", "", "", "", "", "", "", "", "", ""]], "12.20.26 Group 7 b"))
    six = six[six.trial != "chow"]
    ev, msgs = lm.assign([], [four, six], rec)
    assert len(ev) and (ev.kind == "pup").sum() >= 2          # a mouse is never dropped
    assert msgs                                              # and the clash is reported
    same, _ = parse(sheet([LAB_HEAD, ["P13", "5.00", "5.11", "8.13", "11.13", "11.23", "14.23"]], "12.20.26 x"))
    ev, msgs = lm.assign([], [four, same], rec)
    assert len(ev) == 3 and not msgs                         # one sheet holds the other: no message


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
