#!/usr/bin/env python3
"""Replace the GMs of connections in a ``.gnf`` network file, matched by connection name.

The replacements come from a JSON file. Its keys are connection names (the ``Name:'...'`` of a
connection in the ``[HOME]`` section) and every value is the complete new list of GMs of that
connection::

    {
        "Example home 1": [{"name": "Example household"}, {"name": "Example EV charger", "pmax": 11}],
        "Example home 2": [["Example household"], ["Example heat pump", 2.2]],
        "Example home 3": []
    }

- ``name`` is the name of a GM type in the ``[GM TYPE]`` section of the network file (case and
  surrounding spaces ignored); it gives the GM type number and the ``Cos`` of the connection.
- ``pmax`` is the peak power of a device in kW. It is written as ``P`` in MW. A base load has its
  power in the GM itself and gets no ``pmax``. A GM type with one distribution in the network file
  is a device and needs ``pmax``; one with several distributions is a base load and may not have one.
  A type that is only named in the file (its definition comes from elsewhere) is not checked.
- An empty list removes all GMs of the connection.

Every connection with a matching name gets exactly the listed GMs, in that order, in place of its
old ``#GM`` lines. All other lines of the file are kept byte for byte. Names in the JSON file that
match no connection are listed. Nothing is written if a GM is unknown or a ``pmax`` is wrong.

Usage:
    python replace_gms/replace_gms.py NETWORK.gnf REPLACEMENTS.json [--output NEW.gnf]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "subnetwork_power"))

from simultaneous_power import gm_types_from_gnf, name_key, parse_fields, parse_gnf, to_float  # noqa: E402

#: Sections whose objects are connections that carry GMs.
CONNECTION_SECTIONS = ("HOME",)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"
KW_PER_MW = 1000.0

_SECTION_RE = re.compile(r"^\[(.*)\]$")


@dataclass(frozen=True)
class NewGm:
    """One GM of a connection as given in the JSON file."""

    name: str
    pmax_kw: float | None = None


@dataclass(frozen=True)
class GmTypeInfo:
    number: int
    name: str
    cos: str
    #: True for one distribution, False for several, None if the file has no definition.
    device: bool | None


def _new_gm(item: object, where: str) -> NewGm:
    if isinstance(item, Mapping):
        name, pmax, extra = item.get("name"), item.get("pmax"), set(item) - {"name", "pmax"}
        if extra:
            raise ValueError(f"{where}: unknown key(s) {sorted(extra)}; use 'name' and 'pmax'")
    elif isinstance(item, (list, tuple)) and 1 <= len(item) <= 2:
        name, pmax = item[0], item[1] if len(item) == 2 else None
    elif isinstance(item, str):
        name, pmax = item, None
    else:
        raise ValueError(f"{where}: a GM is {{'name': ..., 'pmax': ...}}, [name, pmax] or a name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where}: the GM has no name")
    if pmax is not None and (isinstance(pmax, bool) or not isinstance(pmax, (int, float)) or pmax <= 0):
        raise ValueError(f"{where}: pmax of {name!r} must be a positive number (kW)")
    return NewGm(name.strip(), float(pmax) if pmax is not None else None)


def read_replacements(path: str | Path) -> dict[str, list[NewGm]]:
    """Connection name -> new GMs. Raises ``ValueError`` for a malformed file or a name given twice."""

    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        counts = Counter(key for key, _ in pairs)
        twice = sorted(key for key, n in counts.items() if n > 1)
        if twice:
            raise ValueError(f"{path}: name(s) given more than once: {', '.join(twice)}")
        return dict(pairs)

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected an object with connection names as keys")
    replacements = {}
    for connection, gms in data.items():
        if not isinstance(gms, list):
            raise ValueError(f"{path}, {connection!r}: expected a list of GMs")
        replacements[connection.strip()] = [_new_gm(gm, f"{path}, {connection!r}") for gm in gms]
    return replacements


def gm_type_info(text: str) -> dict[str, GmTypeInfo]:
    """Name key -> GM type in the ``[GM TYPE]`` section, with its ``CosPhi`` and whether it is a device."""
    sections = parse_gnf(text)
    names, defined = gm_types_from_gnf(sections)
    kinds = {name_key(gm.name): not gm.is_base_load for gm in defined}
    cos = {}
    for obj in sections.get("GM TYPE", []):
        number = to_float(obj.general.get("Number"))
        if number is not None:
            cos[int(number)] = obj.general.get("CosPhi", "").strip() or "1"
    return {
        name_key(name): GmTypeInfo(number, name, cos.get(number, "1"), kinds.get(name_key(name)))
        for number, name in names.items()
    }


def _format_number(value: float) -> str:
    """Number as in the file: decimal comma, no trailing zeros."""
    text = f"{value:.9f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def gm_lines(gms: Sequence[NewGm], types: Mapping[str, GmTypeInfo], connection: str) -> list[str]:
    """The ``#GM`` lines (without line ending) of one connection. Raises ``ValueError`` for a wrong GM."""
    lines = []
    for gm in gms:
        info = types.get(name_key(gm.name))
        if info is None:
            raise ValueError(f"{connection!r}: GM {gm.name!r} is not in the [GM TYPE] section of the network")
        if info.device is True and gm.pmax_kw is None:
            raise ValueError(f"{connection!r}: {info.name!r} is a device (one distribution) and needs a pmax")
        if info.device is False and gm.pmax_kw is not None:
            raise ValueError(f"{connection!r}: {info.name!r} is a base load (several distributions) and has no pmax")
        p = f" P:{_format_number(gm.pmax_kw / KW_PER_MW)}" if gm.pmax_kw is not None else ""
        lines.append(f"#GM GMTypeNumber:{info.number}{p} Cos:{info.cos} ")
    return lines


@dataclass
class Result:
    text: str
    #: connection name -> number of connections with that name that were replaced
    replaced: Counter
    unmatched: list[str]


def replace_gms(text: str, replacements: Mapping[str, Sequence[NewGm]]) -> Result:
    """The network text with the GMs of every matched connection replaced; other lines are unchanged."""
    types = gm_type_info(text)
    new_lines = {name: gm_lines(gms, types, name) for name, gms in replacements.items()}

    lines = text.splitlines(keepends=True)
    out: list[str] = []
    replaced: Counter = Counter()
    section: str | None = None
    current: str | None = None  # name of the connection being replaced
    inserted = False
    pending_after_general: int | None = None  # where to insert if the connection has no #GM lines yet
    eol = "\r\n"

    def finish() -> None:
        nonlocal current, pending_after_general
        if current is not None and not inserted and pending_after_general is not None:
            out[pending_after_general:pending_after_general] = [line + eol for line in new_lines[current]]
        current, pending_after_general = None, None

    for line in lines:
        stripped = line.strip()
        body = line.rstrip("\r\n")
        line_eol = line[len(body) :] or eol
        if _SECTION_RE.match(stripped):
            finish()
            section = _SECTION_RE.match(stripped).group(1).strip() or None  # type: ignore[union-attr]
            out.append(line)
            continue
        if stripped.startswith("#General ") or stripped == "#General":
            finish()
            name = parse_fields(stripped[len("#General") :]).get("Name", "").strip()
            out.append(line)
            if section in CONNECTION_SECTIONS and name in new_lines:
                current, inserted, eol = name, False, line_eol
                pending_after_general = len(out)
                replaced[name] += 1
            continue
        if current is not None and (stripped.startswith("#GM ") or stripped == "#GM"):
            if not inserted:
                out.extend(new + line_eol for new in new_lines[current])
                inserted = True
            continue
        out.append(line)
    finish()
    unmatched = [name for name in replacements if name not in replaced]
    return Result("".join(out), replaced, unmatched)


def _decode(raw: bytes) -> tuple[str, str]:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("unknown text encoding")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replace the GMs of named connections in a .gnf network file.")
    parser.add_argument("gnf", type=Path, help="Network file (.gnf).")
    parser.add_argument("replacements", type=Path, help="JSON file: connection name -> list of new GMs.")
    parser.add_argument(
        "--output", type=Path, default=None, help="New network file (default: replace_gms/output/<name>_replaced.gnf)."
    )
    args = parser.parse_args(argv)
    output = args.output or DEFAULT_OUTPUT_DIR / f"{args.gnf.stem}_replaced.gnf"
    if output.resolve() == args.gnf.resolve():
        print("The output file must differ from the input file.", file=sys.stderr)
        return 1

    raw = args.gnf.read_bytes()
    text, encoding = _decode(raw)
    try:
        replacements = read_replacements(args.replacements)
        result = replace_gms(text, replacements)
    except (ValueError, json.JSONDecodeError) as error:
        print(f"Nothing written: {error}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    output.write_bytes(bom + result.text.encode("utf-8" if encoding == "utf-8-sig" else encoding))

    total = sum(result.replaced.values())
    print(f"Replaced the GMs of {total} connection(s) for {len(result.replaced)} name(s).")
    for name, count in result.replaced.items():
        if count > 1:
            print(f"  {name!r} matched {count} connections; all were replaced.")
    if result.unmatched:
        print(f"No connection found for {len(result.unmatched)} name(s):")
        for name in result.unmatched:
            print(f"  {name}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
