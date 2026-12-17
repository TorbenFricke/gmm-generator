"""Tests for the GM replacement script; run with ``pytest subnetwork_power/tests``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"
sys.path.insert(0, str(HERE.parent))

import make_examples  # noqa: E402
import replace_gms as rg  # noqa: E402
import simultaneous_power as sp  # noqa: E402

GNF = EXAMPLES / "example_network.gnf"
JSON = EXAMPLES / "example_replacements.json"
XLSX = [EXAMPLES / f"example_gms_{n}.xlsx" for n in ("household", "ev_solar")]
NEW_XLSX = EXAMPLES / "example_gms_new.xlsx"


def gms_by_name(path: Path) -> dict[str, list[tuple[int, float | None, str]]]:
    homes = sp.read_gnf(path)["HOME"]
    return {
        h.general["Name"]: [(int(g["GMTypeNumber"]), sp.to_float(g.get("P")), g["Cos"]) for g in h.all("GM")]
        for h in homes
    }


def run(
    tmp_path: Path, replacements: object, gnf: Path = GNF, name: str = "out", xlsx: tuple[Path, ...] = ()
) -> tuple[int, Path]:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(replacements), encoding="utf-8")
    out = tmp_path / f"{name}.gnf"
    extra = ["--gm-xlsx", *map(str, xlsx)] if xlsx else []
    return rg.main([str(gnf), str(path), *extra, "--output", str(out)]), out


def test_example_replacements(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "new.gnf"
    assert rg.main([str(GNF), str(JSON), "--gm-xlsx", str(NEW_XLSX), "--output", str(out)]) == 0
    before, after = gms_by_name(GNF), gms_by_name(out)
    assert after["Example home 1"] == [(1, None, "1"), (4, 0.0035, "1")]
    assert after["Example home 2"] == [(1, None, "1"), (5, 0.0075, "0,95")]  # cooker added as type 5
    assert after["Example home 4"] == [(1, None, "1"), (2, 0.011, "1"), (3, 0.0042, "1")]
    assert after["Example home 12"] == []
    assert after["Example home 13"] == [(6, None, "1")]  # office added as type 6
    changed = {"Example home 1", "Example home 2", "Example home 4", "Example home 12", "Example home 13"}
    assert {name: gms for name, gms in after.items() if name not in changed} == {
        name: gms for name, gms in before.items() if name not in changed
    }
    console = capsys.readouterr().out
    assert "Example home 99" in console
    assert "5  Example cooker  (device;" in console and "6  Example office  (base load, 3 distributions;" in console


def test_added_gm_types_match_the_xlsx_definitions(tmp_path: Path) -> None:
    code, out = run(tmp_path, {"Example home 2": [["Example cooker", 7.5]], "Example home 3": [["Example office"]]},
                    xlsx=(NEW_XLSX, *XLSX))  # fmt: skip
    assert code == 0
    names, defined = sp.gm_types_from_gnf(sp.read_gnf(out))
    assert names == {**sp.gm_types_from_gnf(sp.read_gnf(GNF))[0], 5: "Example cooker", 6: "Example office"}
    written = {gm.name: gm for gm in defined}
    for original in sp.gm_types_from_xlsx(NEW_XLSX):
        gm = written[original.name]
        assert gm.cos == original.cos and gm.indicator == rg.network_indicator(original.indicator, original.name)
        assert gm.correlation == original.correlation and len(gm.components) == len(original.components)
        for ours, theirs in zip(gm.components, original.components):
            assert (ours.average, ours.deviation) == pytest.approx((theirs.average, theirs.deviation))
            for a, b in ((ours.workday, theirs.workday), (ours.weekend, theirs.weekend), (ours.month, theirs.month)):
                np.testing.assert_allclose(a, b, atol=1e-9)
    # the household and EV charger are in the network already: not added again, no new numbers
    assert "Example household" not in [gm.name for gm in defined]


def test_new_types_go_to_the_end_of_the_gm_type_section(tmp_path: Path) -> None:
    code, out = run(tmp_path, {"Example home 2": [["Example cooker", 7.5]]}, xlsx=(NEW_XLSX,))
    assert code == 0
    old, new = GNF.read_bytes().split(b"\r\n"), out.read_bytes().split(b"\r\n")
    start = old.index(b"[GM TYPE]")
    end = old.index(b"[]", start)
    assert new[:end] == old[:end]  # the existing types are unchanged
    assert new[end].startswith(b"#General Number:5 GMtype:'Example cooker' Indicator:'Device' CosPhi:0,95 ")
    assert new[end + 1].startswith(b"#GM1 Average:60 StandardDeviation:20 ")
    assert [line[:12] for line in new[end + 2 : end + 5]] == [b"#WorkDays1 f", b"#WeekendDays", b"#Months1 f1:"]
    assert new[end + 5] == b"[]"


@pytest.mark.parametrize(
    ("xlsx", "gnf"),
    [("Koken", "Device"), ("Apparaat", "Device"), ("EV", "EV"), ("HP", "HP"), ("WP", "HP"),
     ("Belasting", "Load"), ("koken", "Device"), (" wp ", "HP"), ("ev", "EV"),
     ("Device", "Device"), ("Load", "Load"), ("PV", "PV"), ("", "")],
)  # fmt: skip
def test_indicators_are_translated(xlsx: str, gnf: str) -> None:
    assert rg.network_indicator(xlsx, "x") == gnf


def test_unknown_indicator_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    row = {**make_examples.gm_xlsx_row("Example cooker"), "Indicator": "Fornuis"}
    columns = make_examples.xlsx_columns()
    xlsx = make_examples.write_xlsx(tmp_path / "f.xlsx", [columns, [row.get(c) for c in columns]])
    code, out = run(tmp_path, {"Example home 2": [["Example cooker", 7.5]]}, xlsx=(xlsx,))
    assert code == 1 and not out.exists()
    assert "indicator 'Fornuis'" in capsys.readouterr().err
    # an unknown indicator of a GM that is not added does not matter
    code, out = run(tmp_path, {"Example home 2": [["Example household"]]}, xlsx=(xlsx,), name="ok")
    assert code == 0


def test_unused_xlsx_gms_are_not_added(tmp_path: Path) -> None:
    code, out = run(tmp_path, {"Example home 1": [["Example household"]]}, xlsx=(NEW_XLSX, *XLSX))
    assert code == 0
    assert sp.gm_types_from_gnf(sp.read_gnf(out))[0] == sp.gm_types_from_gnf(sp.read_gnf(GNF))[0]


def test_kind_of_gm_also_comes_from_the_xlsx(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # the household is only named in the network; its xlsx definition has two distributions
    code, _out = run(tmp_path, {"Example home 1": [["Example household", 11]]}, xlsx=tuple(XLSX))
    assert code == 1 and "is a base load" in capsys.readouterr().err
    code, _out = run(tmp_path, {"Example home 1": [["Example office", 11]]}, xlsx=(NEW_XLSX,))
    assert code == 1 and "is a base load" in capsys.readouterr().err
    code, _out = run(tmp_path, {"Example home 1": [["Example cooker"]]}, xlsx=(NEW_XLSX,))
    assert code == 1 and "is a device" in capsys.readouterr().err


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


@pytest.mark.parametrize(
    ("text", "encoding"), [("Kas \u00e9\u20ac", "utf-16-le"), ("Kas \u00e9\u20ac", "utf-8"), ("Kas \u00e9", "cp1252")]
)
def test_hex_names_are_decoded(text: str, encoding: str) -> None:
    assert rg.decode_name("$" + text.encode(encoding).hex().upper()) == text
    assert rg.decode_name("$" + text.encode(encoding).hex()) == text  # lower case digits


@pytest.mark.parametrize("name", ["$", "$4B6", "$ZZ", "$5 off", "Example home 1", "4B61", "$00D8"])
def test_names_that_are_not_hex_stay_as_they_are(name: str) -> None:
    assert rg.decode_name(name) == name


def test_connections_with_hex_names_are_matched(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hex_name = "$" + "Example home 2".encode("utf-16-le").hex().upper()
    gnf = tmp_path / "hex.gnf"
    gnf.write_bytes(GNF.read_bytes().replace(b"Name:'Example home 2'", f"Name:'{hex_name}'".encode()))
    code, out = run(tmp_path, {"Example home 2": [["Example household"]], hex_name: []}, gnf)
    assert code == 1  # the decoded and the hex name are the same connection, so it is given twice
    assert "given for the same connection" in capsys.readouterr().err
    code, out = run(tmp_path, {"Example home 2": [["Example household"]]}, gnf)
    assert code == 0
    assert gms_by_name(out)[hex_name] == [(1, None, "1")]
    assert f"Name:'{hex_name}'".encode() in out.read_bytes()  # the name itself is kept
    code, out = run(tmp_path, {hex_name: [["Example household"]]}, gnf, name="raw")
    assert code == 0 and gms_by_name(out)[hex_name] == [(1, None, "1")]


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
        ([["Unknown GM"]], "nor in the xlsx files (--gm-xlsx)"),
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
    assert rg.main([str(GNF), str(JSON), "--gm-xlsx", str(NEW_XLSX), "--output", str(out)]) == 0
    subs = sp.find_subnetworks(sp.read_gnf(out))
    assert subs[0].gm_counts == {
        (1, None): 10, (3, 5.0): 7, (3, 4.2): 1, (2, 7.4): 1, (2, 11.0): 1, (4, 3.5): 1, (5, 7.5): 1
    }  # fmt: skip
    assert subs[1].gm_counts == {(1, None): 3, (4, 2.2): 3, (6, None): 1}
    # the added types are defined in the new network file, so the calculation needs no extra xlsx for them
    assert sp.main([str(out), "--gm-xlsx", *map(str, XLSX), "--runs", "500", "--output", str(tmp_path / "p")]) == 0
