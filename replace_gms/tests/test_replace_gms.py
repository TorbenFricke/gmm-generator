"""Tests for the GM replacement script; run with ``pytest replace_gms/tests``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / "subnetwork_power"))

import replace_gms as rg  # noqa: E402
import simultaneous_power as sp  # noqa: E402

GNF = ROOT / "subnetwork_power" / "examples" / "example_network.gnf"
JSON = HERE.parent / "examples" / "example_replacements.json"
XLSX = [ROOT / "subnetwork_power" / "examples" / f"example_gms_{n}.xlsx" for n in ("household", "ev_solar")]


def gms_by_name(path: Path) -> dict[str, list[tuple[int, float | None, str]]]:
    homes = sp.read_gnf(path)["HOME"]
    return {
        h.general["Name"]: [(int(g["GMTypeNumber"]), sp.to_float(g.get("P")), g["Cos"]) for g in h.all("GM")]
        for h in homes
    }


def run(tmp_path: Path, replacements: object, gnf: Path = GNF, name: str = "out") -> tuple[int, Path]:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(replacements), encoding="utf-8")
    out = tmp_path / f"{name}.gnf"
    return rg.main([str(gnf), str(path), "--output", str(out)]), out


def test_example_replacements(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "new.gnf"
    assert rg.main([str(GNF), str(JSON), "--output", str(out)]) == 0
    before, after = gms_by_name(GNF), gms_by_name(out)
    assert after["Example home 1"] == [(1, None, "1"), (4, 0.0035, "1")]
    assert after["Example home 4"] == [(1, None, "1"), (2, 0.011, "1"), (3, 0.0042, "1")]
    assert after["Example home 12"] == []
    changed = {"Example home 1", "Example home 4", "Example home 12"}
    assert {name: gms for name, gms in after.items() if name not in changed} == {
        name: gms for name, gms in before.items() if name not in changed
    }
    assert "Example home 99" in capsys.readouterr().out


def test_other_lines_are_kept_byte_for_byte(tmp_path: Path) -> None:
    code, out = run(tmp_path, {"Example home 2": [["Example household"], ["Example EV charger", 7.4]]})
    assert code == 0
    old, new = GNF.read_bytes(), out.read_bytes()
    assert b"\r\n" in new and new.count(b"\r\n") == old.count(b"\r\n") - 1  # the solar line is gone
    removed = [line for line in old.split(b"\r\n") if line not in new.split(b"\r\n")]
    assert removed == []  # the remaining lines are identical, also of home 2
    assert sp.read_gnf(out).keys() == sp.read_gnf(GNF).keys()


def test_no_change_gives_an_identical_file(tmp_path: Path) -> None:
    same = {"Example home 1": [["Example household"], ["Example solar panels", 5], ["Example EV charger", 7.4]]}
    code, out = run(tmp_path, same)
    assert code == 0 and out.read_bytes() == GNF.read_bytes()


def test_a_connection_without_gms_gets_them_after_its_general_line(tmp_path: Path) -> None:
    code, empty = run(tmp_path, {"Example home 3": []}, name="empty")
    assert code == 0
    code, out = run(tmp_path, {"Example home 3": [["Example heat pump", 2]]}, empty)
    assert code == 0
    assert gms_by_name(out)["Example home 3"] == [(4, 0.002, "1")]
    lines = out.read_bytes().decode("utf-8").split("\r\n")
    i = next(i for i, line in enumerate(lines) if "Name:'Example home 3'" in line)
    assert lines[i + 1] == "#GM GMTypeNumber:4 P:0,002 Cos:1 "


def test_duplicate_connection_names_are_all_replaced(tmp_path: Path) -> None:
    twice = tmp_path / "twice.gnf"
    twice.write_bytes(GNF.read_bytes().replace(b"Name:'Example home 2'", b"Name:'Example home 1'"))
    code, out = run(tmp_path, {"Example home 1": [["Example household"]]}, twice)
    assert code == 0
    homes = [h for h in sp.read_gnf(out)["HOME"] if h.general["Name"] == "Example home 1"]
    assert len(homes) == 2 and all(len(h.all("GM")) == 1 for h in homes)


@pytest.mark.parametrize(
    ("gms", "message"),
    [
        ([["Unknown GM"]], "not in the [GM TYPE] section"),
        ([["Example heat pump"]], "is a device"),
        ([{"name": "Example heat pump", "pmax": -1}], "positive number"),
        ([{"name": "Example heat pump", "kw": 2}], "unknown key"),
        ([42], "a GM is"),
    ],
)
def test_wrong_gms_write_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str], gms: list, message: str) -> None:
    code, out = run(tmp_path, {"Example home 1": gms})
    assert code == 1 and not out.exists()
    assert message in capsys.readouterr().err


def test_base_load_with_pmax_is_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the example household is only named in the network file; give it a definition with two distributions
    lines = []
    for s, average in ((1, "0,2"), (2, "2")):
        lines += [f"#GM{s} Average:{average} StandardDeviation:0,1 ", f"#WorkDays{s} f1:0,5 "]
        lines += [f"#WeekendDays{s} f1:0,5 ", f"#Months{s} f1:1 "]
    marker = b"Indicator:'household' CosPhi:1 \r\n"
    gnf = tmp_path / "base.gnf"
    gnf.write_bytes(GNF.read_bytes().replace(marker, marker + "".join(f"{x}\r\n" for x in lines).encode()))
    assert sp.gm_types_from_gnf(sp.read_gnf(gnf))[1][0].is_base_load
    code, _out = run(tmp_path, {"Example home 1": [["Example household", 11]]}, gnf)
    assert code == 1 and "is a base load" in capsys.readouterr().err
    assert run(tmp_path, {"Example home 1": [["Example household"]]}, gnf)[0] == 0


def test_names_given_twice_and_overwriting_the_input_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text('{"Example home 1": [], "Example home 1": []}', encoding="utf-8")
    assert rg.main([str(GNF), str(path), "--output", str(tmp_path / "x.gnf")]) == 1
    copy = tmp_path / "copy.gnf"
    copy.write_bytes(GNF.read_bytes())
    assert rg.main([str(copy), str(JSON), "--output", str(copy)]) == 1
    assert copy.read_bytes() == GNF.read_bytes()


def test_new_network_works_in_the_subnetwork_calculation(tmp_path: Path) -> None:
    out = tmp_path / "new.gnf"
    assert rg.main([str(GNF), str(JSON), "--output", str(out)]) == 0
    subs = sp.find_subnetworks(sp.read_gnf(out))
    assert subs[0].gm_counts == {(1, None): 10, (3, 5.0): 8, (3, 4.2): 1, (2, 7.4): 2, (2, 11.0): 1, (4, 3.5): 1}
    assert sp.main([str(out), "--gm-xlsx", *map(str, XLSX), "--runs", "500", "--output", str(tmp_path / "p")]) == 0
