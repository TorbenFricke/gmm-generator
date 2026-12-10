#!/usr/bin/env python3
"""Compare two ways to include a technology penetration (e.g. 6 of 10 houses own an EV) in a GM.

Example EV GM: one EV charges at most at ``P_max = 11 kW``; the diversified peak per EV is
``P_peak = 1 kW``, so ``g_inf = 1/11``. Not every EV charges at 11 kW: the assumed mix of charging
powers (:data:`CHARGING_POWER_MIX`: 20 % at 3.7 kW, 30 % at 7.4 kW, 50 % at 11 kW) has a mean of
8.46 kW. The GM matches that mean exactly:

- ``mu = P_max`` (most EVs charge at the full 11 kW; the density decreases towards lower powers),
- ``sigma`` is solved so that the mean of the truncated Gaussian on ``[0, P_max]`` is 8.46 kW,
- ``p(on) = P_peak / mean = 0.118``, so that ``p(on) * mean = 1 kW``.

For ``N`` houses and a penetration ``q`` (default 0.6), at the peak time step:

- **A, random (binomial) ownership**: every house owns an EV with probability ``q``,
  independently. The number of charging EVs is ``Binomial(N, q * p)``, so the GM is unchanged
  and only ``p(on)`` is multiplied by ``q``.
- **B, fixed number of EVs**: exactly ``round(q * N)`` of the ``N`` houses own an EV. The number
  of charging EVs is ``Binomial(round(q * N), p)``.

In both cases the total is divided by ``N`` (all houses), so the values are per house. A run with
an EV in every house (``q = 1``) is added as reference. Writes a CSV and a plot to ``results/``, and
``ev_penetration_p_on_sensitivity.csv`` with the P99 difference between A and B for several p(on).
The EV GM is also exported to ``ev_gm.xlsx`` in the layout of ``grid-gmm --save-xlsx``, with one row
without penetration (one EV) and one row with the month factors multiplied by ``q`` (approach A).

Usage:
    python ev_penetration/compare_penetration.py [--penetration 0.6] [--runs 200000]
        [--results STEM]
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import truncnorm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from grid_gmm.factors import FactorProfiles  # noqa: E402
from grid_gmm.model import GaussianComponent  # noqa: E402
from grid_gmm.simulation import DEFAULT_CONNECTIONS, MonteCarloEngine  # noqa: E402
from grid_gmm.xlsx_export import save_models_to_xlsx  # noqa: E402

EV_P_MAX_KW = 11.0
EV_PEAK_KW = 1.0  # diversified peak per EV (N -> infinity)
#: Assumed shares of charging powers (kW): 1-phase 16 A, 1-phase 32 A, 3-phase 16 A.
CHARGING_POWER_MIX = {3.7: 0.2, 7.4: 0.3, 11.0: 0.5}
PERCENTILES = (95.0, 99.0)
#: p(on) values and house counts of the sensitivity table (same GM, only p(on) varied).
SENSITIVITY_P_ON = (0.1, 0.3, 0.5, 0.8, 1.0)
SENSITIVITY_CONNECTIONS = (10, 50)

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_STEM = HERE / "results" / "ev_penetration_comparison"


@dataclass(frozen=True)
class EvModel:
    component: GaussianComponent
    peak_p_on: float
    label: str


def mix_mean_kw(mix: dict[float, float] = CHARGING_POWER_MIX) -> float:
    return sum(power * share for power, share in mix.items()) / sum(mix.values())


def mix_std_kw(mix: dict[float, float] = CHARGING_POWER_MIX) -> float:
    mean = mix_mean_kw(mix)
    return float(np.sqrt(sum(share * (power - mean) ** 2 for power, share in mix.items()) / sum(mix.values())))


def charging_mix_model(mix: dict[float, float] = CHARGING_POWER_MIX) -> EvModel:
    """GM whose mean active load equals the mean of the charging power mix, with ``mu = P_max``."""
    target = mix_mean_kw(mix) / EV_P_MAX_KW

    def mean_ratio(sigma: float) -> float:
        return float(truncnorm.mean(-1.0 / sigma, 0.0, loc=1.0, scale=sigma))

    sigma = brentq(lambda s: mean_ratio(s) - target, 1e-6, 10.0)
    component = GaussianComponent(p_max=EV_P_MAX_KW, mu_ratio=1.0, sigma_ratio=sigma, name="Example EV (mix)")
    return EvModel(component, EV_PEAK_KW / component.mean, "laadvermogens 3,7 / 7,4 / 11 kW")


def active_std_kw(component: GaussianComponent) -> float:
    a, b = -component.mu / component.sigma, (component.p_max - component.mu) / component.sigma
    return float(truncnorm.std(a, b, loc=component.mu, scale=component.sigma))


def _engine(component: GaussianComponent, seed: int) -> MonteCarloEngine:
    """Engine for a single time step: the factors are not used by ``simulate_total_power``."""
    flat = FactorProfiles([1.0] * 12, [1.0] * 96, [1.0] * 96)
    return MonteCarloEngine(component, flat, seed=seed)


def fixed_ev_count(n_houses: int, penetration: float) -> int:
    """Number of EVs for approach B: ``q * N`` rounded half up (0.5 -> 1)."""
    return int(np.floor(penetration * n_houses + 0.5))


def per_house_totals(engine: MonteCarloEngine, n_ev_slots: int, p_on: float, n_houses: int, runs: int) -> np.ndarray:
    if n_ev_slots == 0:
        return np.zeros(runs)
    return engine.simulate_total_power(n_ev_slots, p_on, runs) / n_houses


def compare(
    model: EvModel, penetration: float, connections: tuple[int, ...], runs: int, seed: int
) -> list[dict[str, float]]:
    component, p = model.component, model.peak_p_on
    rows = []
    for n in connections:
        n_fixed = fixed_ev_count(n, penetration)
        # A separate engine per approach and N keeps every column reproducible on its own
        a = per_house_totals(_engine(component, seed), n, penetration * p, n, runs)
        b = per_house_totals(_engine(component, seed + 1), n_fixed, p, n, runs)
        ref = per_house_totals(_engine(component, seed + 2), n, p, n, runs)
        row: dict[str, float] = {"connections": n, "n_ev_fixed": n_fixed}
        for pct in PERCENTILES:
            tag = f"p{pct:g}"
            row[f"random_{tag}_kw"] = float(np.percentile(a, pct))
            row[f"fixed_{tag}_kw"] = float(np.percentile(b, pct))
            row[f"all_ev_{tag}_kw"] = float(np.percentile(ref, pct))
        row["random_mean_kw"] = float(a.mean())
        row["fixed_mean_kw"] = float(b.mean())
        rows.append(row)
    return rows


def p_on_sensitivity(model: EvModel, penetration: float, runs: int, seed: int) -> list[dict[str, float]]:
    """P99 of A and B for several p(on) at the peak, with the same charging power distribution.

    Only p(on) changes, so the peak per EV is no longer 1 kW except at the model's own p(on); the
    table shows how the relative difference between A and B grows with p(on).
    """
    p_values = sorted({*SENSITIVITY_P_ON, model.peak_p_on})
    rows = []
    for p in p_values:
        variant = EvModel(model.component, p, model.label)
        row: dict[str, float] = {"peak_p_on": p}
        row["var_ratio_count"] = (1 - penetration * p) / (1 - p) if p < 1 else float("inf")
        for r in compare(variant, penetration, SENSITIVITY_CONNECTIONS, runs, seed):
            n = r["connections"]
            row[f"random_p99_n{n}_kw"] = r["random_p99_kw"]
            row[f"fixed_p99_n{n}_kw"] = r["fixed_p99_kw"]
            row[f"random_vs_fixed_p99_n{n}"] = r["random_p99_kw"] / r["fixed_p99_kw"] - 1.0
        rows.append(row)
    return rows


def ev_factors(model: EvModel, penetration: float = 1.0) -> FactorProfiles:
    """Flat factors: ``p(on) = month factor * interval factor = penetration * p(on) at the peak``.

    The example GM only defines the peak, so p(on) is the same at every time step. The penetration
    goes into the month factors (approach A), the interval factors hold the peak p(on) of one EV.
    """
    return FactorProfiles([penetration] * 12, [model.peak_p_on] * 96, [model.peak_p_on] * 96)


def export_xlsx(model: EvModel, penetration: float, results_dir: Path) -> Path:
    """Write the EV GM as one xlsx with two rows: without penetration (one EV) and with ``p(on) * q`` (approach A)."""
    return save_models_to_xlsx(
        [
            (model.component, ev_factors(model), "EV zonder q"),
            (model.component, ev_factors(model, penetration), f"EV q={penetration:g}"),
        ],
        results_dir / "ev_gm.xlsx",
    )


def write_csv(rows: list[dict[str, float]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items()})
    return path


def plot(rows: list[dict[str, float]], model: EvModel, penetration: float, path: Path) -> Path:
    from matplotlib.figure import Figure

    n = np.array([r["connections"] for r in rows])
    fig = Figure(figsize=(10, 6), dpi=150)
    ax = fig.add_subplot()
    styles = {
        "random": ("tab:blue", f"A: willekeurig bezit, p(on) × {penetration:g}"),
        "fixed": ("tab:orange", f"B: vast aantal EV's, round({penetration:g}·N)"),
        "all_ev": ("tab:gray", "referentie: EV in elk huis"),
    }
    for key, (color, label) in styles.items():
        for pct, ls in zip(PERCENTILES, ("--", "-")):
            ax.plot(
                n,
                [r[f"{key}_p{pct:g}_kw"] for r in rows],
                ls,
                marker="o",
                markersize=4,
                color=color,
                alpha=0.6 if key == "all_ev" else 1.0,
                label=f"{label} (P{pct:g})",
            )
    ax.axhline(penetration * EV_PEAK_KW, color="black", lw=1, ls=":", label=f"verwachting {penetration:g} kW/huis")
    ax.set_xscale("log")
    ax.set_xticks(n)
    ax.set_xticklabels([str(int(v)) for v in n])
    ax.set_xlabel("Aantal huizen N")
    ax.set_ylabel("EV-vermogen per huis (kW)")
    ax.set_title(
        f"EV-penetratie {penetration:.0%}: willekeurig bezit vs. vast aantal\n"
        f"({model.label}; P_max = 11 kW, 1 kW per EV in de piek, p(on) = {model.peak_p_on:.3f})"
    )
    ax.set_ylim(0, None)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize="small")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--penetration", type=float, default=0.6, help="Share of houses with an EV (default 0.6)")
    parser.add_argument("--runs", type=int, default=200_000, help="Monte Carlo runs per N and approach")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_STEM, help="Results path without extension")
    args = parser.parse_args(argv)
    if not 0.0 < args.penetration <= 1.0:
        parser.error("--penetration must be in (0, 1]")

    model = charging_mix_model()
    c = model.component
    print(f"Charging power mix: mean = {mix_mean_kw():.3f} kW, std = {mix_std_kw():.3f} kW")
    print(
        f"Example EV GM: P_max = {c.p_max:g} kW, g_inf = {EV_PEAK_KW / c.p_max:.4f}, p(on) = {model.peak_p_on:.4f}, "
        f"mu = {c.mu_ratio:.4f} ({c.mu:.2f} kW), sigma = {c.sigma_ratio:.4f} ({c.sigma:.2f} kW), "
        f"mean active = {c.mean:.3f} kW, std active = {active_std_kw(c):.3f} kW"
    )
    rows = compare(model, args.penetration, DEFAULT_CONNECTIONS, args.runs, args.seed)
    stem = str(args.results)
    print(f"Results: {write_csv(rows, Path(stem + '.csv'))}")
    print(f"Plot:    {plot(rows, model, args.penetration, Path(stem + '.png'))}")
    sensitivity = p_on_sensitivity(model, args.penetration, args.runs, args.seed)
    sens_path = write_csv(sensitivity, Path(stem).with_name("ev_penetration_p_on_sensitivity.csv"))
    print(f"p(on) sensitivity: {sens_path}")
    print(f"GM as xlsx:        {export_xlsx(model, args.penetration, Path(stem).parent)}")
    print(f"\n{'N':>4} {'EVs B':>5} | {'A P95':>6} {'A P99':>6} | {'B P95':>6} {'B P99':>6} | {'all P99':>7}")
    for r in rows:
        print(
            f"{r['connections']:>4} {r['n_ev_fixed']:>5} | {r['random_p95_kw']:6.2f} {r['random_p99_kw']:6.2f} | "
            f"{r['fixed_p95_kw']:6.2f} {r['fixed_p99_kw']:6.2f} | {r['all_ev_p99_kw']:7.2f}"
        )
    n10, n50 = SENSITIVITY_CONNECTIONS
    print(f"\n{'p(on)':>6} | {'var ratio':>9} | {f'A vs B P99 N={n10}':>17} | {f'A vs B P99 N={n50}':>17}")
    for r in sensitivity:
        print(
            f"{r['peak_p_on']:6.3f} | {r['var_ratio_count']:9.2f} | {r[f'random_vs_fixed_p99_n{n10}']:+17.1%} | "
            f"{r[f'random_vs_fixed_p99_n{n50}']:+17.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
