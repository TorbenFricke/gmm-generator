#!/usr/bin/env python3
"""Write the synthetic example network and GM files in ``examples/`` (used by the tests).

- ``example_network.gnf``: two feeders and one island:
  * feeder A: source, 2 nodes, 10 homes with a household GM and solar panels, 3 of them with an EV charger,
  * feeder B: source, 2 nodes, 5 homes with a household GM and a heat pump; the link to a third
    node is open, so that node with 3 homes (household only) is a separate island without a source,
  * a transformer between both sources, which does not join them into one subnetwork.
  Names: the source of feeder A has a name, the source of feeder B has none but its node has one,
  and the island is named after its (only) node, so all three ways of naming a subnetwork are used.
  The ``[GM TYPE]`` section names all four GM types, but only defines the heat pump; the other three
  must come from the xlsx files.
- ``example_gms_household.xlsx``: the household GM.
- ``example_gms_ev_solar.xlsx``: the EV charger and solar GMs.
- ``example_gms_new.xlsx``: two GMs that are not in the network, for ``replace_gms.py``: a cooker
  (device, indicator ``Koken``) and an office (base load with three distributions, indicator
  ``Belasting``).

All names and numbers are made up.

Usage:
    python subnetwork_power/make_examples.py [--out DIR]
"""

from __future__ import annotations

import argparse
import uuid
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union
from xml.sax.saxutils import escape

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES_DIR = HERE / "examples"
NUM_SETS = 4

HOUR = np.arange(96) / 4.0  # start of each quarter hour, in hours


def _bump(center: float, width: float) -> np.ndarray:
    """Smooth daily bump (circular in time) with height 1."""
    distance = np.minimum(np.abs(HOUR - center), 24 - np.abs(HOUR - center))
    return np.exp(-0.5 * (distance / width) ** 2)


WINTER_PEAK = np.array([1.15, 1.1, 1.0, 0.95, 0.9, 0.85, 0.85, 0.85, 0.9, 1.0, 1.1, 1.15])
SUN = np.clip(np.sin(np.pi * (HOUR - 6.0) / 14.0), 0.0, None)  # daylight 06:00 - 20:00

#: name -> dict(correlation, components [(average, deviation, workday, weekend, month)], trend)
EXAMPLE_GMS: dict[str, dict] = {
    "Example household": {
        "correlation": 0.0,
        "components": [
            (0.25, 0.08, 0.45 + 0.2 * _bump(19, 2.5), 0.5 + 0.2 * _bump(12, 4), WINTER_PEAK),
            (2.5, 1.2, 0.01 + 0.08 * _bump(18.5, 1.5), 0.01 + 0.08 * _bump(13, 3), np.ones(12)),
        ],
        "trend": None,
    },
    "Example EV charger": {
        "correlation": 0.0,
        "components": [(80.0, 15.0, 0.03 + 0.22 * _bump(19, 2.5), 0.03 + 0.12 * _bump(15, 4), np.ones(12))],
        "trend": None,
    },
    "Example solar panels": {
        "correlation": 1.0,
        "components": [(-8.0, 15.0, (SUN > 0).astype(float), (SUN > 0).astype(float), np.ones(12))],
        "trend": (
            -60.0 * SUN,
            -60.0 * SUN,
            np.array([0.25, 0.4, 0.6, 0.8, 0.95, 1.0, 1.0, 0.9, 0.7, 0.5, 0.3, 0.2]),
        ),
    },
    "Example heat pump": {
        "correlation": 0.0,
        "components": [
            (55.0, 12.0, 0.55 + 0.15 * _bump(7, 2), 0.55 + 0.15 * _bump(8, 2),
             np.array([1.0, 1.0, 0.85, 0.6, 0.35, 0.15, 0.1, 0.1, 0.3, 0.55, 0.8, 0.95])),
        ],
        "trend": None,
    },
    "Example cooker": {
        "correlation": 0.0,
        "cos": 0.95,
        "indicator": "Koken",
        "components": [(60.0, 20.0, 0.02 + 0.3 * _bump(18, 1), 0.02 + 0.25 * _bump(12.5, 1.5), np.ones(12))],
        "trend": None,
    },
    "Example office": {
        "correlation": 0.0,
        "indicator": "Belasting",
        "components": [
            (0.4, 0.1, 0.9 - 0.6 * _bump(12, 3), 0.95 - 0.1 * _bump(12, 3), np.ones(12)),
            (1.8, 0.5, 0.1 + 0.5 * _bump(12, 3), 0.05 + 0.1 * _bump(12, 3), WINTER_PEAK),
            (5.0, 2.0, 0.01 + 0.1 * _bump(10, 2), 0.01 * np.ones(96), WINTER_PEAK),
        ],
        "trend": None,
    },
}  # fmt: skip

#: GM type numbers in the example network.
GM_NUMBERS = {"Example household": 1, "Example EV charger": 2, "Example solar panels": 3, "Example heat pump": 4}
#: Names of sources and nodes in the example network, by node label.
SOURCE_NAMES = {"A0": "Example station A"}
NODE_NAMES = {"B0": "Example node B", "B2": "Example island node"}
#: GM types defined in the example network's [GM TYPE] section (the others only have a name there).
GNF_DEFINED = ("Example heat pump",)


# --- xlsx --------------------------------------------------------------------------------------

Cell = Optional[Union[str, float]]


def xlsx_columns() -> list[str]:
    cols = ["Name", "Cos", "Indicator", "Correlation"]
    cols += [f"Average[{s}]" for s in range(1, NUM_SETS + 1)]
    cols += [f"Deviation[{s}]" for s in range(1, NUM_SETS + 1)]
    for prefix, length in (("Workday", 96), ("Weekend", 96), ("Month", 12)):
        cols += [f"{prefix}[{s},{i}]" for s in range(1, NUM_SETS + 1) for i in range(1, length + 1)]
    cols += [f"TrendWorkday[{i}]" for i in range(1, 97)]
    cols += [f"TrendWeekend[{i}]" for i in range(1, 97)]
    cols += [f"TrendMonth[{i}]" for i in range(1, 13)]
    return cols


def gm_xlsx_row(name: str) -> dict[str, Cell]:
    gm = EXAMPLE_GMS[name]
    row: dict[str, Cell] = {
        "Name": name,
        "Cos": gm.get("cos", 1.0),
        "Indicator": gm.get("indicator", name.split()[1]),
        "Correlation": gm["correlation"],
    }
    for s, (average, deviation, workday, weekend, month) in enumerate(gm["components"], start=1):
        row[f"Average[{s}]"] = average
        row[f"Deviation[{s}]"] = deviation
        for prefix, values in (("Workday", workday), ("Weekend", weekend), ("Month", month)):
            for i, value in enumerate(values, start=1):
                row[f"{prefix}[{s},{i}]"] = round(float(value), 6)
    if gm["trend"] is not None:
        for prefix, values in zip(("TrendWorkday", "TrendWeekend", "TrendMonth"), gm["trend"]):
            for i, value in enumerate(values, start=1):
                row[f"{prefix}[{i}]"] = round(float(value), 6)
    return row


def _column_letter(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def write_xlsx(path: str | Path, rows: Sequence[Sequence[Cell]]) -> Path:
    """Minimal single-sheet xlsx with shared strings, like files saved by Excel."""
    strings: dict[str, int] = {}
    sheet_rows = []
    for r, values in enumerate(rows, start=1):
        cells = []
        for c, value in enumerate(values):
            ref = f"{_column_letter(c)}{r}"
            if value is None:
                continue
            if isinstance(value, str):
                index = strings.setdefault(value, len(strings))
                cells.append(f'<c r="{ref}" t="s"><v>{index}</v></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{float(value)!r}</v></c>')
        sheet_rows.append(f'<row r="{r}">{"".join(cells)}</row>')

    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    head = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    shared = "".join(f'<si><t xml:space="preserve">{escape(s)}</t></si>' for s in strings)
    parts = {
        "[Content_Types].xml": (
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/xl/workbook.xml" ContentType="{ct}.sheet.main+xml"/>'
            f'<Override PartName="/xl/worksheets/sheet1.xml" ContentType="{ct}.worksheet+xml"/>'
            f'<Override PartName="/xl/sharedStrings.xml" ContentType="{ct}.sharedStrings+xml"/>'
            "</Types>"
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rel}/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>'
        ),
        "xl/workbook.xml": (
            f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="GM" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>"
        ),
        "xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{pkg}">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{rel}/sharedStrings" Target="sharedStrings.xml"/>'
            "</Relationships>"
        ),
        "xl/sharedStrings.xml": f'<sst xmlns="{ns}" count="{len(strings)}" uniqueCount="{len(strings)}">{shared}</sst>',
        "xl/worksheets/sheet1.xml": f'<worksheet xmlns="{ns}"><sheetData>{"".join(sheet_rows)}</sheetData></worksheet>',
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, xml in parts.items():
            zf.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), head + xml)
    return out


def write_gm_xlsx(path: str | Path, names: Sequence[str]) -> Path:
    columns = xlsx_columns()
    rows: list[list[Cell]] = [list(columns)]
    for name in names:
        values = gm_xlsx_row(name)
        rows.append([values.get(col) for col in columns])
    return write_xlsx(path, rows)


# --- .gnf --------------------------------------------------------------------------------------


def _guid(label: str) -> str:
    return "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, f"example-network/{label}")).upper() + "}"


def _num(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text.replace(".", ",") if text not in ("", "-0") else "0"


def _factor_line(tag: str, values: np.ndarray) -> str:
    return f"#{tag} " + " ".join(f"f{i}:{_num(v)}" for i, v in enumerate(values, start=1)) + " "


SWITCHES_CLOSED = " ".join(f"SwitchState{s}_{p}:1" for s in (1, 2) for p in ("L1", "L2", "L3", "N", "PE"))
SWITCHES_OPEN_SIDE_2 = " ".join(
    f"SwitchState{s}_{p}:{1 if s == 1 else 0}" for s in (1, 2) for p in ("L1", "L2", "L3", "N", "PE")
)


def example_gnf_text() -> str:
    sheet = _guid("sheet")
    lines = ["G8.9", "NETWORK", "", "[PROPERTIES]", "#System Currency:'EUR' ", "[]", "", "[GM TYPE]"]
    for name, number in GM_NUMBERS.items():
        gm = EXAMPLE_GMS[name]
        corr = f"Correlation:{_num(gm['correlation'])} " if gm["correlation"] else ""
        lines.append(f"#General Number:{number} GMtype:'{name}' Indicator:'{name.split()[1]}' CosPhi:1 {corr}")
        if name not in GNF_DEFINED:
            continue
        for s, (average, deviation, workday, weekend, month) in enumerate(gm["components"], start=1):
            lines.append(f"#GM{s} Average:{_num(average)} StandardDeviation:{_num(deviation)} ")
            lines.append(_factor_line(f"WorkDays{s}", workday))
            lines.append(_factor_line(f"WeekendDays{s}", weekend))
            lines.append(_factor_line(f"Months{s}", month))
    lines += ["[]", "", "[SHEET]", f"#General GUID:'{sheet}' Name:'Example sheet' Color:16777215 ", "[]", ""]

    # (label, x, y) of every node
    nodes = [("A0", 100, 100), ("A1", 220, 100), ("A2", 340, 100),
             ("B0", 100, 300), ("B1", 220, 300), ("B2", 340, 300)]  # fmt: skip
    lines.append("[NODE]")
    for label, x, y in nodes:
        name = f"Name:'{NODE_NAMES[label]}' " if label in NODE_NAMES else ""
        lines.append(f"#General GUID:'{_guid(label)}' {name}Unom:0,4 ")
        lines.append(f"#Presentation Sheet:'{sheet}' X:{x} Y:{y} Symbol:1 ")
    lines += ["[]", ""]

    links = [("A0", "A1", SWITCHES_CLOSED), ("A1", "A2", SWITCHES_CLOSED),
             ("B0", "B1", SWITCHES_CLOSED), ("B1", "B2", SWITCHES_OPEN_SIDE_2)]  # fmt: skip
    lines.append("[LINK]")
    for n1, n2, switches in links:
        lines.append(f"#General GUID:'{_guid(n1 + n2)}' Node1:'{_guid(n1)}' Node2:'{_guid(n2)}' {switches} ")
        lines.append(f"#Presentation Sheet:'{sheet}' ")
    lines += ["[]", "", "[TRANSFORMER]"]
    lines.append(f"#General GUID:'{_guid('T1')}' Node1:'{_guid('A0')}' Node2:'{_guid('B0')}' {SWITCHES_CLOSED} ")
    lines += ["[]", "", "[SOURCE]"]
    for label, y in (("A0", 100), ("B0", 300)):
        name = f"Name:'{SOURCE_NAMES[label]}' " if label in SOURCE_NAMES else ""
        lines.append(f"#General Node:'{_guid(label)}' GUID:'{_guid('source' + label)}' {name}Uref:0,4 ")
        lines.append(f"#Presentation Sheet:'{sheet}' X:80 Y:{y} ")
    lines += ["[]", "", "[HOME]"]

    homes = []  # (node, [(gm number, P in MW or None)])
    for i in range(10):
        gms = [(1, None), (3, 0.005)] + ([(2, 0.0074)] if i < 3 else [])
        homes.append(("A1" if i < 4 else "A2", gms))
    homes += [("B1", [(1, None), (4, 0.0022)]) for _ in range(5)]
    homes += [("B2", [(1, None)]) for _ in range(3)]
    for i, (node, gms) in enumerate(homes, start=1):
        lines.append(f"#General Node:'{_guid(node)}' GUID:'{_guid(f'home{i}')}' Name:'Example home {i}' ")
        for number, p_mw in gms:
            p = f"P:{_num(p_mw)} " if p_mw is not None else ""
            lines.append(f"#GM GMTypeNumber:{number} {p}Cos:1 ")
        lines.append(f"#Presentation Sheet:'{sheet}' ")
        lines.append("")
    lines += ["[]", ""]
    return "\r\n".join(lines)


def write_examples(out_dir: str | Path = EXAMPLES_DIR) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gnf = out / "example_network.gnf"
    gnf.write_bytes(example_gnf_text().encode("utf-8"))
    return [
        gnf,
        write_gm_xlsx(out / "example_gms_household.xlsx", ["Example household"]),
        write_gm_xlsx(out / "example_gms_ev_solar.xlsx", ["Example EV charger", "Example solar panels"]),
        write_gm_xlsx(out / "example_gms_new.xlsx", ["Example cooker", "Example office"]),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=EXAMPLES_DIR, help="Output directory.")
    args = parser.parse_args(argv)
    for path in write_examples(args.out):
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
