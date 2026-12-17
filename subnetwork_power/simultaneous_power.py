#!/usr/bin/env python3
"""Simultaneous active power per subnetwork of a ``.gnf`` network file.

A subnetwork is a group of nodes connected through closed links and cables. Transformers separate
subnetworks, and so does a link or cable whose switch is open on one side (all of L1, L2 and L3 off).

The GMs of all connections in a subnetwork are added up at every quarter hour of a workday and a
weekend day in every month (2 x 12 x 96 time steps):

- a GM with one distribution (one mu and sigma) is a device, a GM with several (up to four) is a base
  load. A device needs a ``P`` on the connection. The power of a base load is in the GM itself, so a
  ``P`` on its connection is ignored, with a warning.
- base load: a mixture of up to four normal distributions. At every moment a connection is in exactly
  one of them, so it is never "off". The weights are ``day_factor[t] * month_factor[m]``, rescaled so
  that they add up to 1. Each distribution is truncated to ``[0, inf)``. Connections are independent.
- device: as in the engine (``grid_gmm``), a GM component is *on* with probability
  ``p(on) = clip(day_factor[t] * month_factor[m], 0, 1)`` and then draws its load from
  ``N(mu, sigma^2)`` truncated to ``[0, P]``, using the engine's own load model
  (``grid_gmm.model.GaussianComponent``). A component with a negative average is generation (e.g.
  solar panels around their trend); the engine has no generation model, so it is left untruncated.
- the trend of a GM, ``trend_day[t] * trend_month[m]``, is added as a fixed load.
- devices with the same GM type have that type's correlation (0: independent, 1: all on together
  with the same value, e.g. solar panels under the same sky). Different GM types are independent.
- as in the engine's ``MonteCarloEngine``, the percentiles come from a Monte Carlo simulation: per
  device type the number of connections that are on is ``Binomial(count, p(on))``, per base load
  the connections are divided over the distributions (multinomial), and each of them draws its load.
  The simultaneous power is the ``--percentile`` (default 99 %) of the simulated
  total, maximised over the time steps. To keep this fast, only the ``--candidates`` time steps with
  the highest load in a normal approximation are simulated. The largest feed-in is the lowest value
  of the opposite percentile (1 %), found the same way.
- ``--no-generation`` leaves out every GM with a negative load impact (a component with a negative
  average, or a negative trend), i.e. solar panels.

Units: ``P`` of a GM on a connection is given in MW in the ``.gnf`` file. ``Average``, ``Deviation``
and the trend are in % of ``P``. For a base load they are in kW. Results are in
kW. Phases, currents, cos phi and voltage drops are ignored.

GM definitions are read from the ``[GM TYPE]`` section of the ``.gnf`` file and from xlsx files
(``--gm-xlsx``, any number), matched by name (case and surrounding spaces ignored). An xlsx
definition replaces a ``.gnf`` definition with the same name, and a later xlsx file replaces an
earlier one. The xlsx layout is the one of ``grid-gmm --save-xlsx``: a header row with ``Name``,
``Correlation``, ``Average[s]``, ``Deviation[s]``, ``Workday[s,i]``, ``Weekend[s,i]``,
``Month[s,i]``, ``TrendWorkday[i]``, ``TrendWeekend[i]`` and ``TrendMonth[i]`` (``s`` = 1..4), and
one row per GM. The script stops if a column that a GM needs is missing from the xlsx file.

Usage:
    python subnetwork_power/simultaneous_power.py NETWORK.gnf [--gm-xlsx A.xlsx [B.xlsx ...]]
        [--percentile 99] [--runs 20000] [--seed 42] [--candidates 10] [--no-generation]
        [--output STEM] [--no-gnf-gms] [--skip-missing] [--time "2026-01-15 18:00"]
        [--plot-time "2026-01-15 18:00" [--plot-file PNG] [--plot-show]]

``--time`` calculates every subnetwork at that one moment instead of searching for its peak: the
simultaneous power and the feed-in are then the ``--percentile`` and the opposite percentile there.

``--plot-time`` also plots the power distribution of one connection for all GMs (type and P) in the
network at that time stamp, overlaid in one plot: chance per power bin on the y axis, power on the x axis.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Optional, SupportsInt, Union

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import truncnorm

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from grid_gmm.model import GaussianComponent as EngineLoad  # noqa: E402
from grid_gmm.simulation import DEFAULT_SEED  # noqa: E402

INTERVALS_PER_DAY = 96
MONTHS_PER_YEAR = 12
DAY_TYPES = ("workday", "weekend")
#: Shape of all time arrays: (day type, month, quarter hour).
TIME_SHAPE = (len(DAY_TYPES), MONTHS_PER_YEAR, INTERVALS_PER_DAY)
#: Number of GM components (parameter sets) per GM type.
NUM_SETS = 4
MW_TO_KW = 1000.0
PERCENT = 100.0
DEFAULT_PERCENTILE = 99.0
#: Monte Carlo runs per simulated time step.
DEFAULT_RUNS = 20_000
#: Time steps per subnetwork that are simulated (those with the highest normal-approximation load).
DEFAULT_CANDIDATES = 10
#: Sections whose elements connect two nodes without joining them into one subnetwork.
SEPARATING_SECTION_WORDS = ("TRANSFORMER",)

HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = HERE / "output"

CellValue = Union[str, float]
#: A GM on a connection: (GM type number, P in kW or ``None``).
GmKey = tuple[int, Optional[float]]


# --- .gnf file ---------------------------------------------------------------------------------

_SECTION_RE = re.compile(r"^\[(.*)\]$")
_FIELD_RE = re.compile(r"(\w+):('(?:[^']|'')*'|\S*)")
_FACTOR_RE = re.compile(r"f(\d+)")


def parse_fields(text: str) -> dict[str, str]:
    """``Key:value Key:'quoted value'`` -> dict. Quotes are removed and ``''`` becomes ``'``."""
    fields = {}
    for key, value in _FIELD_RE.findall(text):
        if len(value) >= 2 and value[0] == value[-1] == "'":
            value = value[1:-1].replace("''", "'")
        fields[key] = value
    return fields


def to_float(value: object) -> float | None:
    """Number from a file value; accepts a decimal comma. Empty or missing -> ``None``."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    return float(text.replace(",", "."))


@dataclass
class GnfObject:
    """One element of a ``.gnf`` section: its ``#Tag fields`` lines in file order."""

    section: str
    lines: list[tuple[str, dict[str, str]]] = field(default_factory=list)

    @property
    def general(self) -> dict[str, str]:
        return self.first("General") or {}

    def first(self, tag: str) -> dict[str, str] | None:
        return next((fields for t, fields in self.lines if t == tag), None)

    def all(self, tag: str) -> list[dict[str, str]]:
        return [fields for t, fields in self.lines if t == tag]


def read_gnf(path: str | Path) -> dict[str, list[GnfObject]]:
    """Section name (without brackets) -> objects. Every ``#General`` line starts a new object."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return parse_gnf(text)


def parse_gnf(text: str) -> dict[str, list[GnfObject]]:
    """Like :func:`read_gnf`, for the text of a ``.gnf`` file."""
    sections: dict[str, list[GnfObject]] = defaultdict(list)
    section: str | None = None
    current: GnfObject | None = None
    for line in text.splitlines():
        line = line.strip()
        match = _SECTION_RE.match(line)
        if match:
            section = match.group(1).strip() or None
            current = None
            continue
        if section is None or not line.startswith("#"):
            continue
        tag, _, rest = line[1:].partition(" ")
        if tag == "General" or current is None:
            current = GnfObject(section)
            sections[section].append(current)
        current.lines.append((tag, parse_fields(rest)))
    return dict(sections)


# --- GM types ----------------------------------------------------------------------------------


def _day_month(day: np.ndarray, month: np.ndarray) -> np.ndarray:
    """(2, 96) day factors x (12,) month factors -> (2, 12, 96)."""
    return day[:, None, :] * month[None, :, None]


@dataclass(frozen=True, eq=False)
class GmComponent:
    """One parameter set of a GM. ``average``/``deviation`` in % of P, or in kW for a GM without P."""

    average: float
    deviation: float
    workday: np.ndarray
    weekend: np.ndarray
    month: np.ndarray

    def factor(self) -> np.ndarray:
        """Day factor x month factor at every time step, shape ``TIME_SHAPE``."""
        return _day_month(np.stack([self.workday, self.weekend]), self.month)

    def on_probability(self) -> np.ndarray:
        """P(on) of a device component at every time step."""
        return np.clip(self.factor(), 0.0, 1.0)


def _is_unused(comp: GmComponent) -> bool:
    """True for a parameter set that is filled with zeros only, i.e. not a distribution."""
    return comp.average == 0.0 and comp.deviation == 0.0 and not comp.factor().any()


def _used_components(sets: Mapping[int, GmComponent]) -> tuple[GmComponent, ...]:
    """The distributions of a GM by set number, without unused sets 2..4 (these decide the kind of GM)."""
    return tuple(comp for s, comp in sorted(sets.items()) if s == 1 or not _is_unused(comp))


@dataclass(frozen=True, eq=False)
class GmTrend:
    """Deterministic part of a GM, in the same unit as ``Average``."""

    workday: np.ndarray
    weekend: np.ndarray
    month: np.ndarray

    def values(self) -> np.ndarray:
        return _day_month(np.stack([self.workday, self.weekend]), self.month)


@dataclass(frozen=True)
class ActiveLoad:
    """Power (kW) of one GM component while it is on: ``N(mu, sigma^2)`` truncated to ``[lower, upper]``.

    A load is truncated to ``[0, P]``, as the engine's ``GaussianComponent`` does; its mean comes from
    that class. A GM without ``P`` has no known maximum and is truncated to ``[0, inf)``. A component
    with a negative average is generation, which the engine does not model; it is not truncated.
    """

    mu: float
    sigma: float
    lower: float
    upper: float

    @classmethod
    def of(cls, comp: GmComponent, p_kw: float | None) -> ActiveLoad:
        scale = p_kw / PERCENT if p_kw is not None else 1.0
        mu, sigma = comp.average * scale, abs(comp.deviation * scale)
        if comp.average < 0:
            return cls(mu, sigma, -np.inf, np.inf)
        return cls(mu, sigma, 0.0, max(p_kw, 0.0) if p_kw is not None else np.inf)

    def engine_load(self) -> EngineLoad | None:
        """The engine's model of this load, if it can express it (``0 <= mu <= P``, ``P > 0``)."""
        if self.lower == 0.0 and 0.0 < self.upper < np.inf and 0.0 <= self.mu <= self.upper:
            return EngineLoad(p_max=self.upper, mu_ratio=self.mu / self.upper, sigma_ratio=self.sigma / self.upper)
        return None

    def _cdf_bounds(self) -> tuple[float, float]:
        return float(ndtr((self.lower - self.mu) / self.sigma)), float(ndtr((self.upper - self.mu) / self.sigma))

    @property
    def deterministic(self) -> bool:
        if self.sigma == 0.0 or self.upper <= self.lower:
            return True
        lo, hi = self._cdf_bounds()
        return hi - lo < 1e-12

    def mean(self) -> float:
        if self.deterministic:
            return float(np.clip(self.mu, self.lower, self.upper))
        engine = self.engine_load()
        if engine is not None:
            return engine.mean
        a, b = (self.lower - self.mu) / self.sigma, (self.upper - self.mu) / self.sigma
        return float(truncnorm.mean(a, b, loc=self.mu, scale=self.sigma))

    def variance(self) -> float:
        if self.deterministic:
            return 0.0
        a, b = (self.lower - self.mu) / self.sigma, (self.upper - self.mu) / self.sigma
        return float(truncnorm.var(a, b, loc=self.mu, scale=self.sigma))

    def ppf(self, u: np.ndarray) -> np.ndarray:
        """Inverse CDF. ``ppf(uniform)`` draws loads from the same distribution as the engine's sampler."""
        u = np.asarray(u, dtype=float)
        if self.deterministic:
            return np.full(u.shape, self.mean())
        lo, hi = self._cdf_bounds()
        return np.clip(self.mu + self.sigma * ndtri(lo + u * (hi - lo)), self.lower, self.upper)

    def cdf(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.deterministic:
            return (x >= self.mean()).astype(float)
        lo, hi = self._cdf_bounds()
        return np.clip((ndtr((x - self.mu) / self.sigma) - lo) / (hi - lo), 0.0, 1.0)


@dataclass(frozen=True, eq=False)
class GmType:
    name: str
    components: tuple[GmComponent, ...]
    correlation: float = 0.0
    trend: GmTrend | None = None
    source: str = ""
    #: Power factor and indicator from the definition, if given (not used in the calculation).
    cos: float | None = None
    indicator: str = ""

    @property
    def is_base_load(self) -> bool:
        """A device has one distribution; a base load has several, with its power in the GM itself (kW)."""
        return len(self.components) > 1

    def scale_p(self, p_kw: float | None) -> float | None:
        """The ``P`` that scales this GM: ``None`` for a base load (already in kW), required for a device."""
        if self.is_base_load:
            return None
        if p_kw is None:
            raise ValueError(f"GM {self.name!r} is a device (one distribution) and needs a P")
        return p_kw

    @property
    def is_generation(self) -> bool:
        """True if the GM can lower the load: a component with a negative average, or a negative trend."""
        negative_trend = self.trend is not None and bool((self.trend.values() < 0).any())
        return negative_trend or any(c.average < 0 for c in self.components)

    def trend_kw(self, p_kw: float | None) -> np.ndarray:
        """Fixed load (kW) of one connection at every time step, shape ``TIME_SHAPE``."""
        p_kw = self.scale_p(p_kw)
        if self.trend is None:
            return np.zeros(TIME_SHAPE)
        return self.trend.values() * (p_kw / PERCENT if p_kw is not None else 1.0)

    def base_weights(self) -> np.ndarray:
        """Weights of the distributions of a base load, shape ``(components, *TIME_SHAPE)``.

        Day factor x month factor, rescaled so that they add up to 1 at every time step (all 0 where
        every factor is 0: the GM then has no load).
        """
        if not self.components:
            return np.zeros((0, *TIME_SHAPE))
        raw = np.clip(np.stack([c.factor() for c in self.components]), 0.0, None)
        total = raw.sum(axis=0)
        return np.divide(raw, total, out=np.zeros_like(raw), where=total > 0)

    def connection_moments(self, p_kw: float | None) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance (kW, kW^2) of one connection at every time step, shape ``TIME_SHAPE``."""
        mean = np.zeros(TIME_SHAPE)
        var = np.zeros(TIME_SHAPE)
        if self.is_base_load:  # a mixture, so E[X^2] adds up and not the variances
            for comp, w in zip(self.components, self.base_weights()):
                load = ActiveLoad.of(comp, None)
                mean += w * load.mean()
                var += w * (load.variance() + load.mean() ** 2)
            return mean + self.trend_kw(p_kw), np.clip(var - mean**2, 0.0, None)
        mean += self.trend_kw(p_kw)
        for comp in self.components:
            f = comp.on_probability()
            load = ActiveLoad.of(comp, p_kw)
            m, v = load.mean(), load.variance()
            mean += f * m
            var += f * v + f * (1.0 - f) * m**2
        return mean, var


def name_key(name: str) -> str:
    return name.strip().casefold()


def _factors(fields: Mapping[str, object] | None, length: int) -> np.ndarray:
    """``f1 .. fN`` values -> array; missing values are 0."""
    values = np.zeros(length)
    for key, value in (fields or {}).items():
        match = _FACTOR_RE.fullmatch(key)
        number = to_float(value)
        if match and number is not None and 1 <= int(match.group(1)) <= length:
            values[int(match.group(1)) - 1] = number
    return values


def gm_types_from_gnf(
    sections: Mapping[str, list[GnfObject]], source: str = ".gnf"
) -> tuple[dict[int, str], list[GmType]]:
    """GM type number -> name for all types, and the types that are fully defined in the file.

    A type without any ``#GM<s>`` line only names the type; its definition must come from an xlsx file.
    """
    names: dict[int, str] = {}
    types: list[GmType] = []
    for obj in sections.get("GM TYPE", []):
        general = obj.general
        number = to_float(general.get("Number"))
        if number is None:
            continue
        name = general.get("GMtype", "").strip() or f"GM type {int(number)}"
        names[int(number)] = name
        sets = {}
        for s in range(1, NUM_SETS + 1):
            params = obj.first(f"GM{s}")
            average = to_float((params or {}).get("Average"))
            if average is None:
                continue
            sets[s] = GmComponent(
                average=average,
                deviation=to_float(params.get("StandardDeviation")) or 0.0,  # type: ignore[union-attr]
                workday=_factors(obj.first(f"WorkDays{s}"), INTERVALS_PER_DAY),
                weekend=_factors(obj.first(f"WeekendDays{s}"), INTERVALS_PER_DAY),
                month=_factors(obj.first(f"Months{s}"), MONTHS_PER_YEAR),
            )
        components = _used_components(sets)
        trend = None
        if obj.first("TrendWorkDays") is not None or obj.first("TrendWeekendDays") is not None:
            trend = GmTrend(
                workday=_factors(obj.first("TrendWorkDays"), INTERVALS_PER_DAY),
                weekend=_factors(obj.first("TrendWeekendDays"), INTERVALS_PER_DAY),
                month=_factors(obj.first("TrendMonths"), MONTHS_PER_YEAR),
            )
        if components or trend is not None:
            types.append(
                GmType(
                    name,
                    components,
                    _correlation(general.get("Correlation")),
                    trend,
                    source,
                    to_float(general.get("CosPhi")),
                    general.get("Indicator", "").strip(),
                )
            )
    return names, types


def _correlation(value: object) -> float:
    return float(np.clip(to_float(value) or 0.0, 0.0, 1.0))


# --- xlsx files --------------------------------------------------------------------------------

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS = {"m": _MAIN_NS}
_CELL_REF_RE = re.compile(r"([A-Z]+)")


def _column_index(ref: str) -> int:
    """``"C7"`` -> 2."""
    index = 0
    for letter in _CELL_REF_RE.match(ref).group(1):  # type: ignore[union-attr]
        index = index * 26 + ord(letter) - 64
    return index - 1


def read_xlsx_rows(path: str | Path) -> list[tuple[str, list[dict[int, CellValue]]]]:
    """Every sheet as (name, rows); a row maps 0-based column index -> value. Standard library only."""
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            for si in ET.fromstring(zf.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                parts = si.findall("m:t", _NS) + si.findall("m:r/m:t", _NS)
                shared.append("".join(t.text or "" for t in parts))

        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        targets = {rel.get("Id"): rel.get("Target", "") for rel in rels}
        sheets = []
        for sheet in ET.fromstring(zf.read("xl/workbook.xml")).iterfind("m:sheets/m:sheet", _NS):
            target = targets[sheet.get(f"{{{_REL_NS}}}id")]
            member = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            rows = []
            for row in ET.fromstring(zf.read(member)).iter(f"{{{_MAIN_NS}}}row"):
                values: dict[int, CellValue] = {}
                next_col = 0
                for cell in row.findall("m:c", _NS):
                    ref = cell.get("r")
                    col = _column_index(ref) if ref else next_col
                    next_col = col + 1
                    kind = cell.get("t", "n")
                    if kind == "inlineStr":
                        values[col] = "".join(t.text or "" for t in cell.iter(f"{{{_MAIN_NS}}}t"))
                        continue
                    raw = cell.findtext("m:v", None, _NS)
                    if raw is None:
                        continue
                    if kind == "s":
                        values[col] = shared[int(raw)]
                    elif kind in ("str", "e"):
                        values[col] = raw
                    else:
                        values[col] = float(raw)
                rows.append(values)
            sheets.append((sheet.get("name", ""), rows))
    return sheets


def _header_key(text: object) -> str:
    return re.sub(r"\s+", "", str(text)).casefold()


class _XlsxRow:
    """One data row of a GM sheet, read by column name."""

    def __init__(self, header: Mapping[str, int], values: Mapping[int, CellValue]) -> None:
        self.header = header
        self.values = values

    def cell(self, column: str) -> CellValue | None:
        col = self.header.get(_header_key(column))
        value = self.values.get(col) if col is not None else None
        return None if value is None or str(value).strip() == "" else value

    def factors(self, prefix: str, length: int) -> dict[str, CellValue | None]:
        """``f1 .. fN`` from the columns ``<prefix>1] .. <prefix>N]``, e.g. prefix ``"Workday[1,"``."""
        return {f"f{i}": self.cell(f"{prefix}{i}]") for i in range(1, length + 1)}

    def has_any(self, prefix: str, length: int) -> bool:
        return any(v is not None for v in self.factors(prefix, length).values())

    def _check_set(self, s: int, where: str) -> None:
        """Raise ``ValueError`` if a column of parameter set ``s`` is missing, or its factors are all empty."""
        blocks = {"Workday": INTERVALS_PER_DAY, "Weekend": INTERVALS_PER_DAY, "Month": MONTHS_PER_YEAR}
        columns = [f"Deviation[{s}]"] + [f"{p}[{s},{i}]" for p, n in blocks.items() for i in range(1, n + 1)]
        missing = [c for c in columns if _header_key(c) not in self.header]
        if missing:
            shown = ", ".join(missing[:3]) + (", ..." if len(missing) > 3 else "")
            raise ValueError(f"{where}: {len(missing)} column(s) missing for distribution {s}: {shown}")
        filled = {p: self.has_any(f"{p}[{s},", n) for p, n in blocks.items()}
        if self.cell(f"Deviation[{s}]") is None:
            raise ValueError(f"{where}: Deviation[{s}] is empty")
        if not filled["Month"] or not (filled["Workday"] or filled["Weekend"]):
            raise ValueError(f"{where}: the day or month factors of distribution {s} are all empty")

    def gm_type(self, source: str) -> GmType | None:
        """The GM in this row, or ``None`` without a name. Raises ``ValueError`` if its data is incomplete."""
        name = self.cell("Name")
        if name is None:
            return None
        where = f"{source}, GM {str(name).strip()!r}"
        sets = {}
        for s in range(1, NUM_SETS + 1):
            average = to_float(self.cell(f"Average[{s}]"))
            comp = GmComponent(
                average=average or 0.0,
                deviation=to_float(self.cell(f"Deviation[{s}]")) or 0.0,
                workday=_factors(self.factors(f"Workday[{s},", INTERVALS_PER_DAY), INTERVALS_PER_DAY),
                weekend=_factors(self.factors(f"Weekend[{s},", INTERVALS_PER_DAY), INTERVALS_PER_DAY),
                month=_factors(self.factors(f"Month[{s},", MONTHS_PER_YEAR), MONTHS_PER_YEAR),
            )
            if average is None:
                if not _is_unused(comp):
                    raise ValueError(f"{where}: distribution {s} has a deviation or factors, but no Average[{s}]")
                continue
            if s == 1 or not _is_unused(comp):
                self._check_set(s, where)
            sets[s] = comp
        trend = None
        if self.has_any("TrendWorkday[", INTERVALS_PER_DAY) or self.has_any("TrendWeekend[", INTERVALS_PER_DAY):
            trend = GmTrend(
                workday=_factors(self.factors("TrendWorkday[", INTERVALS_PER_DAY), INTERVALS_PER_DAY),
                weekend=_factors(self.factors("TrendWeekend[", INTERVALS_PER_DAY), INTERVALS_PER_DAY),
                month=_factors(self.factors("TrendMonth[", MONTHS_PER_YEAR), MONTHS_PER_YEAR),
            )
        indicator = self.cell("Indicator")
        return GmType(
            str(name).strip(),
            _used_components(sets),
            _correlation(self.cell("Correlation")),
            trend,
            source,
            to_float(self.cell("Cos")),
            str(indicator).strip() if indicator is not None else "",
        )


def gm_types_from_xlsx(path: str | Path) -> list[GmType]:
    """GM types in an xlsx file: one row per GM under a header row that has a ``Name`` column.

    Rows with a name but no GM data are skipped. Raises ``ValueError`` if a GM is incomplete, because a
    distribution that is silently left out gives a wrong load.
    """
    types = []
    for _sheet, rows in read_xlsx_rows(path):
        rows = [r for r in rows if any(str(v).strip() for v in r.values())]
        if not rows:
            continue
        header = {_header_key(v): col for col, v in rows[0].items() if str(v).strip()}
        if "name" not in header:
            continue
        for values in rows[1:]:
            gm = _XlsxRow(header, values).gm_type(str(path))
            if gm is not None and (gm.components or gm.trend is not None):
                types.append(gm)
    return types


def build_gm_library(gnf_types: Iterable[GmType], xlsx_paths: Sequence[str | Path] = ()) -> dict[str, GmType]:
    """Name key -> GM type. xlsx definitions replace ``.gnf`` ones; later xlsx files replace earlier ones."""
    library = {name_key(gm.name): gm for gm in gnf_types}
    for path in xlsx_paths:
        for gm in gm_types_from_xlsx(path):
            library[name_key(gm.name)] = gm
    return library


# --- network topology --------------------------------------------------------------------------


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def _conducts(general: Mapping[str, str]) -> bool:
    """False if one side of the branch has a switch state given and L1, L2 and L3 are all open."""
    for side in (1, 2):
        states = [to_float(general.get(f"SwitchState{side}_{phase}")) for phase in ("L1", "L2", "L3")]
        given = [s for s in states if s is not None]
        if given and all(s == 0 for s in given):
            return False
    return True


@dataclass
class Subnetwork:
    label: str
    sheet: str
    x: float | None
    y: float | None
    nodes: int
    sources: int
    connections: int
    #: (GM type number, P in kW or None) -> number of connections with that GM.
    gm_counts: Counter = field(default_factory=Counter)


def find_subnetworks(sections: Mapping[str, list[GnfObject]]) -> list[Subnetwork]:
    """Subnetworks with at least one source or one GM, sorted by sheet and position.

    A subnetwork is labelled with the ``Name`` of its sources, else the ``Name`` of the nodes its
    sources are on, else the ``Name`` of any node in it (several names joined with " / "). Without
    any name it is labelled S1, S2, ... by its place in the order. Duplicate labels get " (2)", ...
    """
    uf = _UnionFind()
    positions: dict[str, tuple[str, float | None, float | None]] = {}
    node_names: dict[str, str] = {}
    for obj in sections.get("NODE", []):
        guid = obj.general.get("GUID")
        if guid:
            uf.find(guid)
            pres = obj.first("Presentation") or {}
            positions[guid] = (pres.get("Sheet", ""), to_float(pres.get("X")), to_float(pres.get("Y")))
            if obj.general.get("Name", "").strip():
                node_names[guid] = obj.general["Name"].strip()

    for name, objects in sections.items():
        if any(word in name.upper() for word in SEPARATING_SECTION_WORDS):
            continue
        for obj in objects:
            general = obj.general
            node1, node2 = general.get("Node1"), general.get("Node2")
            if node1 and node2 and _conducts(general):
                uf.union(node1, node2)

    sources: Counter = Counter()
    source_positions: dict[str, tuple[str, float | None, float | None]] = {}
    source_names: dict[str, list[str]] = defaultdict(list)
    source_node_names: dict[str, list[str]] = defaultdict(list)
    for obj in sections.get("SOURCE", []):
        node = obj.general.get("Node")
        if not node:
            continue
        root = uf.find(node)
        sources[root] += 1
        if obj.general.get("Name", "").strip():
            source_names[root].append(obj.general["Name"].strip())
        if node in node_names:
            source_node_names[root].append(node_names[node])
        pres = obj.first("Presentation") or {}
        source_positions.setdefault(root, (pres.get("Sheet", ""), to_float(pres.get("X")), to_float(pres.get("Y"))))

    connections: Counter = Counter()
    gm_counts: dict[str, Counter] = defaultdict(Counter)
    for objects in sections.values():
        for obj in objects:
            node = obj.general.get("Node")
            gms = obj.all("GM")
            if not node or not gms:
                continue
            root = uf.find(node)
            connections[root] += 1
            for gm in gms:
                number = to_float(gm.get("GMTypeNumber"))
                if number is None:
                    continue
                p_mw = to_float(gm.get("P"))
                p_kw = round(p_mw * MW_TO_KW, 9) if p_mw is not None else None
                gm_counts[root][(int(number), p_kw)] += 1

    node_counts = Counter(uf.find(guid) for guid in positions)
    sheet_names = {obj.general.get("GUID", ""): obj.general.get("Name", "") for obj in sections.get("SHEET", [])}
    roots = set(sources) | set(gm_counts)

    def position(root: str) -> tuple[str, float | None, float | None]:
        if root in source_positions:
            return source_positions[root]
        return next((positions[g] for g in positions if uf.find(g) == root), ("", None, None))

    def sort_key(root: str) -> tuple:
        sheet, x, y = position(root)
        return (sheet_names.get(sheet, sheet), y if y is not None else np.inf, x if x is not None else np.inf, root)

    other_node_names: dict[str, list[str]] = defaultdict(list)
    for guid, name in node_names.items():
        other_node_names[uf.find(guid)].append(name)

    def label(root: str, index: int) -> str:
        for names in (source_names[root], source_node_names[root], other_node_names[root]):
            unique = list(dict.fromkeys(names))
            if unique:
                return " / ".join(unique)
        return f"S{index}"

    subnetworks = []
    used: Counter = Counter()
    for i, root in enumerate(sorted(roots, key=sort_key), start=1):
        sheet, x, y = position(root)
        name = label(root, i)
        used[name] += 1
        subnetworks.append(
            Subnetwork(
                label=name if used[name] == 1 else f"{name} ({used[name]})",
                sheet=sheet_names.get(sheet, sheet),
                x=x,
                y=y,
                nodes=node_counts[root],
                sources=sources[root],
                connections=connections[root],
                gm_counts=gm_counts[root],
            )
        )
    return subnetworks


# --- simultaneous power ------------------------------------------------------------------------


@dataclass(frozen=True)
class TimeStep:
    day_type: str
    month: int
    interval: int  # 0-based quarter hour

    @property
    def clock(self) -> str:
        minutes = self.interval * 15
        return f"{minutes // 60:02d}:{minutes % 60:02d}"

    @classmethod
    def from_index(cls, index: Sequence[SupportsInt]) -> TimeStep:
        day, month, interval = (int(i) for i in index)
        return cls(DAY_TYPES[day], month + 1, interval)

    @classmethod
    def from_datetime(cls, moment: datetime) -> TimeStep:
        """Saturday and Sunday are weekend days; the time is rounded down to the quarter hour."""
        day_type = DAY_TYPES[1] if moment.weekday() >= 5 else DAY_TYPES[0]
        return cls(day_type, moment.month, (moment.hour * 60 + moment.minute) // 15)

    @property
    def index(self) -> tuple[int, int, int]:
        """Index into arrays of shape ``TIME_SHAPE``."""
        return (DAY_TYPES.index(self.day_type), self.month - 1, self.interval)


@dataclass
class PowerResult:
    peak_kw: float
    peak_time: TimeStep
    peak_mean_kw: float
    feed_in_kw: float
    feed_in_time: TimeStep
    #: (GM type number, P in kW or None) -> mean load of all those connections at the peak time.
    mean_at_peak_kw: dict[GmKey, float]


def _by_number(gm_counts: Mapping[GmKey, int]) -> dict[int, list[tuple[float | None, int]]]:
    grouped: dict[int, list[tuple[float | None, int]]] = defaultdict(list)
    for (number, p_kw), count in gm_counts.items():
        grouped[number].append((p_kw, count))
    return grouped


def normal_approximation(
    gm_counts: Mapping[GmKey, int], gm_types: Mapping[int, GmType], percentile: float = DEFAULT_PERCENTILE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[GmKey, np.ndarray]]:
    """Mean, upper and lower percentile of the total if it were normal, and the mean per GM (kW).

    Used to pick the time steps that are simulated, and for the exact mean at the peak.
    """
    z = NormalDist().inv_cdf(percentile / PERCENT)
    mean_total = np.zeros(TIME_SHAPE)
    var_total = np.zeros(TIME_SHAPE)
    group_means: dict[GmKey, np.ndarray] = {}
    for number, uses in _by_number(gm_counts).items():
        gm = gm_types[number]
        sum_var = np.zeros(TIME_SHAPE)
        sum_sd = np.zeros(TIME_SHAPE)
        for p_kw, count in uses:
            mean, var = gm.connection_moments(p_kw)
            group_means[(number, p_kw)] = count * mean
            mean_total += count * mean
            if gm.is_base_load:  # independent connections
                var_total += count * var
                continue
            sum_var += count * var
            sum_sd += count * np.sqrt(var)
        # Var(sum) = sum_i v_i + rho * sum_{i != j} s_i s_j
        var_total += (1.0 - gm.correlation) * sum_var + gm.correlation * sum_sd**2
    spread = z * np.sqrt(var_total)
    return mean_total, mean_total + spread, mean_total - spread, group_means


def simulate_totals(
    gm_counts: Mapping[GmKey, int],
    gm_types: Mapping[int, GmType],
    index: tuple[int, int, int],
    runs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Monte Carlo total power (kW) of the connections at one time step: ``runs`` values.

    Base loads (GMs with several distributions): every connection is in exactly one of the distributions, so the
    connections are divided over them with a multinomial draw; each draws its load independently.

    Devices, as in the engine's ``MonteCarloEngine.simulate_total_power``: the number
    of connections that are on is ``Binomial(count, p(on))``, and each of them draws its load
    independently. For a GM type with correlation ``rho > 0`` the connections share part of their
    randomness (a Gaussian copula with correlation ``rho`` for on/off and for the load; with
    ``rho = 1`` they are all on together and draw the same quantile of their load). Trends are fixed.
    """
    total = np.zeros(runs)
    run_ids = np.arange(runs)

    def add_draws(load: ActiveLoad, active: np.ndarray) -> None:
        """Add ``active[run]`` independent draws of ``load`` to every run."""
        draws = load.ppf(rng.random(int(active.sum())))
        np.add(total, np.bincount(np.repeat(run_ids, active), weights=draws, minlength=runs), out=total)

    for number, uses in _by_number(gm_counts).items():
        gm = gm_types[number]
        rho = gm.correlation
        for p_kw, count in uses:
            total += count * float(gm.trend_kw(p_kw)[index])
            if gm.is_base_load:
                weights = gm.base_weights()[(slice(None), *index)]
                if weights.sum() > 0:
                    per_component = rng.multinomial(count, weights, size=runs)
                    for k, comp in enumerate(gm.components):
                        add_draws(ActiveLoad.of(comp, None), per_component[:, k])
        if gm.is_base_load:
            continue
        for comp in gm.components:
            f = float(comp.on_probability()[index])
            if f <= 0.0:
                continue
            shared_on = rng.standard_normal(runs) if rho > 0 else None
            shared_load = rng.standard_normal(runs) if rho > 0 else None
            for p_kw, count in uses:
                load = ActiveLoad.of(comp, p_kw)
                if shared_on is None or shared_load is None:
                    add_draws(load, rng.binomial(count, f, size=runs))
                elif rho >= 1.0:
                    total += count * (ndtr(shared_on) < f) * load.ppf(ndtr(shared_load))
                else:
                    a, b = np.sqrt(rho), np.sqrt(1.0 - rho)
                    z_on = a * shared_on[:, None] + b * rng.standard_normal((runs, count))
                    z_load = a * shared_load[:, None] + b * rng.standard_normal((runs, count))
                    total += np.where(ndtr(z_on) < f, load.ppf(ndtr(z_load)), 0.0).sum(axis=1)
    return total


def simultaneous_power(
    gm_counts: Mapping[GmKey, int],
    gm_types: Mapping[int, GmType],
    percentile: float = DEFAULT_PERCENTILE,
    runs: int = DEFAULT_RUNS,
    seed: int | None = DEFAULT_SEED,
    candidates: int = DEFAULT_CANDIDATES,
    at: TimeStep | None = None,
) -> PowerResult:
    """Simultaneous power of a group of connections; ``gm_types`` maps every used type number to a GM.

    The ``candidates`` time steps with the highest (lowest) normal-approximation percentile are
    simulated with ``runs`` Monte Carlo runs each; the highest simulated ``percentile`` is the peak and
    the lowest ``100 - percentile`` is the largest feed-in. With ``at`` only that time step is simulated.
    """
    if not 50.0 < percentile < 100.0:
        raise ValueError("percentile must be between 50 and 100")
    if runs < 1 or candidates < 1:
        raise ValueError("runs and candidates must be at least 1")
    mean_total, upper, lower, group_means = normal_approximation(gm_counts, gm_types, percentile)
    rng = np.random.default_rng(seed)

    def extreme(score: np.ndarray, pct: float, highest: bool) -> tuple[float, tuple[int, int, int]]:
        order = np.argsort(score, axis=None, kind="stable")
        picks = order[::-1][:candidates] if highest else order[:candidates]
        if at is not None:
            picks = np.array([np.ravel_multi_index(at.index, TIME_SHAPE)])
        best: tuple[float, tuple[int, int, int]] | None = None
        for flat in picks:
            index = tuple(int(i) for i in np.unravel_index(flat, TIME_SHAPE))
            value = float(np.percentile(simulate_totals(gm_counts, gm_types, index, runs, rng), pct))  # type: ignore[arg-type]
            if best is None or (value > best[0] if highest else value < best[0]):
                best = (value, index)  # type: ignore[assignment]
        assert best is not None
        return best

    peak_kw, peak = extreme(upper, percentile, highest=True)
    feed_in_kw, feed_in = extreme(lower, 100.0 - percentile, highest=False)
    return PowerResult(
        peak_kw=peak_kw,
        peak_time=TimeStep.from_index(peak),
        peak_mean_kw=float(mean_total[peak]),
        feed_in_kw=feed_in_kw,
        feed_in_time=TimeStep.from_index(feed_in),
        mean_at_peak_kw={key: float(values[peak]) for key, values in group_means.items()},
    )


# --- command line ------------------------------------------------------------------------------


def _ignore_base_load_p(subnetworks: Iterable[Subnetwork], gm_types: Mapping[int, GmType]) -> list[int]:
    """Drop ``P`` from the base loads in ``gm_counts``; returns the GM type numbers that had one."""
    changed = set()
    for sub in subnetworks:
        counts: Counter = Counter()
        for (number, p_kw), count in sub.gm_counts.items():
            if p_kw is not None and number in gm_types and gm_types[number].is_base_load:
                changed.add(number)
                p_kw = None
            counts[(number, p_kw)] += count
        sub.gm_counts = counts
    return sorted(changed)


def _fmt(value: float | None, digits: int = 2) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simultaneous power per subnetwork of a .gnf network file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("gnf", type=Path, help="Network file (.gnf).")
    parser.add_argument(
        "--gm-xlsx",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        metavar="XLSX",
        help="xlsx files with GM definitions (one row per GM, matched by name). May be given more than once.",
    )
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE, help="Percentile of the load (%%).")
    parser.add_argument("--runs", type=int, default=DEFAULT_RUNS, help="Monte Carlo runs per simulated time step.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument(
        "--candidates",
        type=int,
        default=DEFAULT_CANDIDATES,
        help="Time steps per subnetwork that are simulated (highest load in a normal approximation).",
    )
    parser.add_argument(
        "--no-generation",
        action="store_true",
        help="Leave out GMs with a negative load impact (negative average or negative trend), e.g. solar panels.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Stem of the output files <STEM>.csv and <STEM>_by_gm.csv (default: output/<gnf name>).",
    )
    parser.add_argument(
        "--no-gnf-gms", action="store_true", help="Ignore GM definitions in the .gnf file; use only the xlsx files."
    )
    parser.add_argument(
        "--skip-missing", action="store_true", help="Leave out GMs without a definition instead of stopping."
    )
    parser.add_argument(
        "--time",
        type=datetime.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD HH:MM",
        help="Calculate all subnetworks at this time stamp instead of at their own peak "
        "(month, workday/weekend and quarter hour are used; the year is ignored).",
    )
    parser.add_argument(
        "--plot-time",
        type=datetime.fromisoformat,
        default=None,
        metavar="YYYY-MM-DD HH:MM",
        help="Also plot all GMs in the network overlaid for one connection at this time stamp "
        "(month, workday/weekend and quarter hour are used; the year is ignored).",
    )
    parser.add_argument(
        "--plot-file", type=Path, default=None, help="Plot file (default: <STEM>_gms_<time stamp>.png)."
    )
    parser.add_argument(
        "--plot-show",
        action="store_true",
        help="Also open the plot in an interactive window (zoom, pan, click legend entries to hide GMs).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    sections = read_gnf(args.gnf)
    type_names, gnf_types = gm_types_from_gnf(sections, source=args.gnf.name)
    try:
        library = build_gm_library([] if args.no_gnf_gms else gnf_types, args.gm_xlsx)
    except ValueError as error:
        print(
            f"Incomplete GM definition in {error}\n"
            "Expected columns: Name, Average[s], Deviation[s], Workday[s,1..96], Weekend[s,1..96], Month[s,1..12].",
            file=sys.stderr,
        )
        return 1
    subnetworks = find_subnetworks(sections)

    used = sorted({number for sub in subnetworks for number, _p in sub.gm_counts})
    gm_types: dict[int, GmType] = {}
    missing = []
    for number in used:
        name = type_names.get(number, f"GM type {number}")
        gm = library.get(name_key(name))
        if gm is None:
            missing.append(f"{number}: {name}")
        else:
            gm_types[number] = gm
    if missing:
        message = "No definition for GM type(s):\n  " + "\n  ".join(missing)
        if not args.skip_missing:
            print(message + "\nAdd them with --gm-xlsx, or pass --skip-missing to leave them out.", file=sys.stderr)
            return 1
        print(message + "\nThese GMs are left out (--skip-missing).", file=sys.stderr)

    if args.no_generation:
        generation = {number: gm for number, gm in gm_types.items() if gm.is_generation}
        if generation:
            print("Left out, negative load impact (--no-generation):")
            for number, gm in generation.items():
                print(f"  {number:>3}  {gm.name}")
        gm_types = {number: gm for number, gm in gm_types.items() if number not in generation}

    for number in _ignore_base_load_p(subnetworks, gm_types):
        print(
            f"Warning: GM type {number} ({gm_types[number].name}) is a base load in kW; "
            "the P on its connections is ignored.",
            file=sys.stderr,
        )
    without_p: Counter = Counter()
    for sub in subnetworks:
        for (number, p_kw), count in sub.gm_counts.items():
            if p_kw is None and number in gm_types and not gm_types[number].is_base_load:
                without_p[number] += count
    if without_p:
        print("Device GM(s), with one distribution, but without a P on the connection:", file=sys.stderr)
        for number, count in sorted(without_p.items()):
            print(f"  {number}: {gm_types[number].name} ({count} connections)", file=sys.stderr)
        print("Add the P in the .gnf file. A base load has more than one distribution.", file=sys.stderr)
        return 1

    print("GM definitions used:")
    for number, gm in gm_types.items():
        kind = f"base load, {len(gm.components)} distributions" if gm.is_base_load else "device"
        print(f"  {number:>3}  {gm.name}  ({kind}; {gm.source})")

    at = TimeStep.from_datetime(args.time) if args.time is not None else None
    summary_rows = []
    gm_rows = []
    for sub in subnetworks:
        counts = {key: n for key, n in sub.gm_counts.items() if key[0] in gm_types}
        result = simultaneous_power(counts, gm_types, args.percentile, args.runs, args.seed, args.candidates, at)
        per_connection = result.peak_kw / sub.connections if sub.connections else None
        summary_rows.append(
            [
                sub.label, sub.sheet, _fmt(sub.x, 0), _fmt(sub.y, 0), sub.nodes, sub.sources, sub.connections,
                _fmt(result.peak_kw), _fmt(per_connection), _fmt(result.peak_mean_kw),
                result.peak_time.month, result.peak_time.day_type, result.peak_time.clock,
                _fmt(result.feed_in_kw), result.feed_in_time.month, result.feed_in_time.day_type,
                result.feed_in_time.clock,
            ]
        )  # fmt: skip
        for (number, p_kw), mean in sorted(result.mean_at_peak_kw.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
            gm = gm_types[number]
            gm_rows.append(
                [sub.label, number, gm.name, _fmt(p_kw, 3), sub.gm_counts[(number, p_kw)], _fmt(mean), gm.source]
            )

    stem = args.output or DEFAULT_OUTPUT_DIR / args.gnf.stem
    summary_path = stem.with_name(stem.name + ".csv")
    by_gm_path = stem.with_name(stem.name + "_by_gm.csv")
    summary_header = [
        "subnetwork", "sheet", "x", "y", "nodes", "sources", "connections",
        f"p{args.percentile:g}_kw", "per_connection_kw", "mean_at_peak_kw", "peak_month", "peak_day_type", "peak_time",
        f"p{100 - args.percentile:g}_kw", "feed_in_month", "feed_in_day_type", "feed_in_time",
    ]  # fmt: skip
    _write_csv(summary_path, summary_header, summary_rows)
    _write_csv(
        by_gm_path,
        ["subnetwork", "gm_number", "gm_type", "p_kw", "count", "mean_at_peak_kw", "definition_source"],
        gm_rows,
    )

    if at is None:
        print(f"\nSimultaneous power, P{args.percentile:g} (kW); lowest P{100 - args.percentile:g} as feed-in:")
    else:
        when = f"{args.time:%Y-%m-%d %H:%M} (month {at.month}, {at.day_type} {at.clock})"
        print(f"\nSimultaneous power at {when}, P{args.percentile:g} (kW); P{100 - args.percentile:g} as feed-in:")
    width = max([len(str(row[0])) for row in summary_rows] + [4]) + 2
    print(f"{'':{width}}{'sources':>8}{'conn.':>7}{'peak kW':>10}{'kW/conn.':>10}  {'peak at':<22}{'feed-in kW':>11}")
    for row in summary_rows:
        label, _sheet, _x, _y, _nodes, n_sources, n_conn, peak, per_conn, _mean, month, day, clock = row[:13]
        feed_in = row[13]
        when = f"month {month:>2}, {day} {clock}"
        print(f"{label:<{width}}{n_sources:>8}{n_conn:>7}{peak:>10}{per_conn:>10}  {when:<22}{feed_in:>11}")
    print(f"\nWrote {summary_path}\nWrote {by_gm_path}")

    if args.plot_time is not None:
        from plot_gms import plot_gm_distributions

        step = TimeStep.from_datetime(args.plot_time)
        keys = {key for sub in subnetworks for key in sub.gm_counts if key[0] in gm_types}
        plot_path = args.plot_file or stem.with_name(f"{stem.name}_gms_{args.plot_time:%Y%m%d_%H%M}.png")
        when = f"month {step.month}, {step.day_type} {step.clock}"
        title = f"GMs per connection at {args.plot_time:%Y-%m-%d %H:%M} ({when})"
        print(f"Wrote {plot_path}" + ("; close the plot window to finish" if args.plot_show else ""), flush=True)
        plot_gm_distributions({key: gm_types[key[0]] for key in keys}, step, plot_path, title, show=args.plot_show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
