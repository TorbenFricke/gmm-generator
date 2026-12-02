#!/usr/bin/env python3
"""Fit one Gaussian model (GM) per profile variant from a long-format CSV and compare the variants.

Input columns: ``profile_group, profile_variant, datetime, scenario_variable_name, value``.
``profile_group`` and ``scenario_variable_name`` are ignored; rows are grouped by
``profile_variant``. Comma, semicolon and tab delimiters are detected automatically.

For every variant the script

1. writes the variant as a plain ``timestamp, consumption_kw`` profile,
2. fits a GM assuming the profile is the load at infinite simultaneity (the diversified average
   per household) with ``g_inf = 0.7`` and ``p(on) = 1`` at the profile peak, so that
   ``P_max = P_peak / 0.7``, ``mu = 0.7`` (ratio of P_max) and ``sigma = (1 - mu) / z_0.99``,
3. saves the GM config and, unless ``--no-simulate``, runs the Monte Carlo simulation at the
   critical point and saves results and a percentile plot.

It also plots the winter week with the highest combined peak of all variants in one figure, and
writes ``summary.csv`` and ``gm_variants.xlsx`` (all GMs, one row per variant, in the layout of
``grid-gmm --save-xlsx``).

Usage:
    python profile_variants/generate_variant_gms.py INPUT.csv [--output-dir DIR] [--week YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from grid_gmm.config import save_config_to_json  # noqa: E402
from grid_gmm.factors import FactorProfiles  # noqa: E402
from grid_gmm.model import GaussianComponent  # noqa: E402
from grid_gmm.plotting import plot_percentiles_per_connection  # noqa: E402
from grid_gmm.profile_fitter import ProfileFitSummary, _parse_timestamp, fit_gm_from_year_profile  # noqa: E402
from grid_gmm.reporting import save_results_to_csv  # noqa: E402
from grid_gmm.simulation import MonteCarloEngine  # noqa: E402
from grid_gmm.xlsx_export import save_models_to_xlsx  # noqa: E402

SIMULTANEITY = 0.7  # g_inf: profile peak / P_max of one household
PEAK_P_ON = 1.0  # p(on) at the profile peak
WINTER_MONTHS = (12, 1, 2)

VARIANT_COLUMN = "profile_variant"
DATETIME_COLUMN = "datetime"
VALUE_COLUMN = "value"

XLSX_NAME = "gm_variants.xlsx"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


@dataclass
class Variant:
    name: str
    timestamps: list[str]
    values: list[float]


@dataclass
class FittedVariant:
    variant: Variant
    component: GaussianComponent
    summary: ProfileFitSummary
    config_path: Path


def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("_")
    return slug or "variant"


def read_variants(path: Path) -> list[Variant]:
    """Read the long-format CSV and group (datetime, value) rows by profile variant (file order kept)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(64 * 1024)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.DictReader(f, dialect=dialect)
        fields = [c.strip() for c in reader.fieldnames or []]
        reader.fieldnames = fields
        missing = {VARIANT_COLUMN, DATETIME_COLUMN, VALUE_COLUMN} - set(fields)
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}; found {fields}")

        rows: dict[str, Variant] = {}
        for row in reader:
            raw_value = (row[VALUE_COLUMN] or "").strip()
            if not raw_value:
                continue
            name = row[VARIANT_COLUMN].strip()
            variant = rows.setdefault(name, Variant(name, [], []))
            variant.timestamps.append(row[DATETIME_COLUMN].strip())
            variant.values.append(float(raw_value.replace(",", ".")))

    if not rows:
        raise ValueError(f"{path}: no data rows")
    for variant in rows.values():
        if len(set(variant.timestamps)) != len(variant.timestamps):
            raise ValueError(
                f"Variant {variant.name!r} has duplicate timestamps. Several profile groups or scenario "
                "variables per variant are not supported; filter the CSV to one per variant."
            )
    return list(rows.values())


def write_variant_profile(variant: Variant, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "consumption_kw"])
        writer.writerows(zip(variant.timestamps, variant.values))
    return path


def local_times(timestamps: list[str], timezone: str | None) -> list[datetime]:
    """Parse timestamps the same way as the fitter: aware ones are converted to ``timezone`` if given."""
    tz = ZoneInfo(timezone) if timezone else None
    parsed = [_parse_timestamp(ts) for ts in timestamps]
    return [ts.astimezone(tz) if tz and ts.tzinfo else ts for ts in parsed]


def week_start(day: date) -> date:
    """Monday of the week (Monday to Sunday) that contains ``day``."""
    return day - timedelta(days=day.weekday())


def pick_winter_week(fitted: list[FittedVariant], times: dict[str, list[datetime]]) -> date:
    """Monday of the week with the highest winter peak of the load summed over all variants (in kW).

    The load of all variants is summed per timestamp. The week (Monday to Sunday) containing the
    highest of these sums in December, January or February is returned.
    """
    totals: dict[datetime, float] = defaultdict(float)
    for fv in fitted:
        scale = unit_scale(fv.summary)
        for ts, value in zip(times[fv.variant.name], fv.variant.values):
            if ts.month in WINTER_MONTHS:
                totals[ts] += value * scale
    if not totals:
        raise ValueError("No data in December, January or February; pass --week to choose a week")
    return week_start(max(totals, key=totals.__getitem__).date())


def unit_scale(summary: ProfileFitSummary) -> float:
    """Factor to kW, following the fitter's W/kW heuristic (peak above 20 means W)."""
    return 1e-3 if summary.source_unit == "W" else 1.0


def plot_winter_week(fitted: list[FittedVariant], times: dict[str, list[datetime]], monday: date, path: Path) -> Path:
    """Plot Monday to Sunday starting at ``monday`` for all variants in one figure."""
    from matplotlib.figure import Figure

    days = [monday + timedelta(days=i) for i in range(7)]
    fig = Figure(figsize=(14, 8), dpi=150)
    ax_kw, ax_rel = fig.subplots(2, 1, sharex=True)
    plotted = 0
    for fv in fitted:
        pairs = sorted(
            ((ts, v) for ts, v in zip(times[fv.variant.name], fv.variant.values) if monday <= ts.date() <= days[-1]),
            key=lambda pair: ((pair[0].date() - monday).days, pair[0].hour, pair[0].minute),
        )
        if not pairs:
            continue
        hours = np.array([(ts.date() - monday).days * 24 + ts.hour + ts.minute / 60 for ts, _ in pairs])
        kw = np.array([v for _, v in pairs]) * unit_scale(fv.summary)
        # Repeat the last value one time step later so the last interval is drawn to its end
        step = float(np.median(np.diff(hours))) if len(hours) > 1 else 1.0
        hours, kw = np.append(hours, hours[-1] + step), np.append(kw, kw[-1])
        label = fv.variant.name
        ax_kw.step(hours, kw, where="post", label=label)
        ax_rel.step(hours, kw / fv.summary.p_peak, where="post", label=label)
        plotted += 1
    if not plotted:
        raise ValueError(f"No variant has data in the week of {monday}")

    ax_kw.set_ylabel("Load per household (kW)")
    ax_kw.set_title(f"Winter week {monday:%Y-%m-%d} to {days[-1]:%Y-%m-%d}: all profile variants")
    ax_rel.set_ylabel("Load / annual peak = p(on, t)")
    ax_rel.set_xlim(0, 7 * 24)
    ax_rel.set_xticks(range(0, 7 * 24 + 1, 24))
    ax_rel.set_xticks(range(0, 7 * 24, 6), minor=True)
    ax_rel.set_xticklabels([f"{d:%a %d.%m.}" for d in days] + [""], ha="left")
    for ax in (ax_kw, ax_rel):
        ax.set_ylim(0, None)
        ax.grid(True, which="major", alpha=0.5)
        ax.grid(True, which="minor", alpha=0.15)
    ax_kw.legend(fontsize="small", ncol=2 if plotted > 6 else 1)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


SUMMARY_FIELDS = (
    "profile_variant",
    "source_unit",
    "resolution_min",
    "annual_energy_kwh",
    "p_peak_kw",
    "g_inf",
    "p_max_kw",
    "mu_ratio",
    "sigma_ratio",
    "mean_active_kw",
    "critical_month",
    "critical_day_type",
    "critical_time",
    "config",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="Long-format CSV with one block of rows per profile variant")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Default: profile_variants/output")
    parser.add_argument(
        "--week",
        type=date.fromisoformat,
        help="Any day (YYYY-MM-DD) of the week to plot, Monday to Sunday; default: week of the winter peak",
    )
    parser.add_argument("--timezone", help="IANA zone for timezone-aware timestamps, e.g. Europe/Berlin")
    parser.add_argument("--no-simulate", action="store_true", help="Only fit and save configs, skip Monte Carlo")
    parser.add_argument("--runs", type=int, default=1000, help="Monte Carlo runs per connection count")
    parser.add_argument("--seed", type=int, default=42, help="Random seed of the Monte Carlo simulation")
    args = parser.parse_args(argv)

    out = args.output_dir
    variants = read_variants(args.input)
    print(f"Read {len(variants)} profile variant(s) from {args.input}")

    fitted: list[FittedVariant] = []
    xlsx_models: list[tuple[GaussianComponent, FactorProfiles, str | None]] = []
    used_slugs: set[str] = set()
    summary_rows = []
    for variant in variants:
        slug = slugify(variant.name)
        while slug in used_slugs:
            slug += "_"
        used_slugs.add(slug)

        profile_path = write_variant_profile(variant, out / "profiles" / f"{slug}.csv")
        component, factors, summary = fit_gm_from_year_profile(
            profile_path,
            simultaneity=SIMULTANEITY,
            max_p_on=PEAK_P_ON,
            component_name=variant.name,
            timezone=args.timezone,
        )
        config_path = out / "configs" / f"{slug}.json"
        save_config_to_json(component, factors, config_path)
        fitted.append(FittedVariant(variant, component, summary, config_path))
        xlsx_models.append((component, factors, variant.name))

        critical = factors.find_critical_point()
        summary_rows.append(
            {
                "profile_variant": variant.name,
                "source_unit": summary.source_unit,
                "resolution_min": summary.source_resolution_minutes,
                "annual_energy_kwh": f"{summary.annual_energy_kwh:.1f}",
                "p_peak_kw": f"{summary.p_peak:.4f}",
                "g_inf": SIMULTANEITY,
                "p_max_kw": f"{component.p_max:.4f}",
                "mu_ratio": f"{component.mu_ratio:.4f}",
                "sigma_ratio": f"{component.sigma_ratio:.4f}",
                "mean_active_kw": f"{component.mean:.4f}",
                "critical_month": critical.month_name,
                "critical_day_type": critical.day_type.value,
                "critical_time": critical.time_str,
                "config": config_path.relative_to(out).as_posix(),
            }
        )
        print(
            f"  {variant.name}: P_peak = {summary.p_peak:.3f} kW -> P_max = {component.p_max:.3f} kW, "
            f"mu = {component.mu_ratio:.3f}, sigma = {component.sigma_ratio:.4f} (ratios of P_max)"
        )

        if not args.no_simulate:
            engine = MonteCarloEngine(component, factors, seed=args.seed)
            results = engine.run_critical_time_simulation(num_runs=args.runs)
            save_results_to_csv(results, out / "results" / f"{slug}.csv")
            plot_percentiles_per_connection(results, output_path=out / "results" / f"{slug}.png", dpi=150)

    summary_path = out / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Summary: {summary_path}")
    xlsx_path = save_models_to_xlsx(xlsx_models, out / XLSX_NAME)
    print(f"All GMs as xlsx ({len(xlsx_models)} rows): {xlsx_path}")

    times = {fv.variant.name: local_times(fv.variant.timestamps, args.timezone) for fv in fitted}
    monday = week_start(args.week) if args.week else pick_winter_week(fitted, times)
    plot_path = plot_winter_week(fitted, times, monday, out / f"winter_week_{monday:%Y-%m-%d}.png")
    print(f"Winter week plot: {plot_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
