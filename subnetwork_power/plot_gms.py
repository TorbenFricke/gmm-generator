"""Plot the power distribution of every GM in a network at one time stamp.

For one connection, every GM component is on with probability ``f`` (day factor x month factor at
that time) and then draws ``N(mu, sigma^2)``; the trend is added as a constant. The distribution of
the connection's power is therefore a mixture over all on/off combinations of its components: the
combination "all off" is a point mass at the trend value (0 kW without a trend), the others are normal
distributions. All GMs (type and P) used in the network are overlaid in one plot of one connection:
power on the x axis, the chance per power bin on the y axis, with the same bins for every GM. The
point mass is listed in the legend and marked with a triangle on top of the plot.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import norm
from simultaneous_power import DAY_TYPES, PERCENT, GmKey, GmType, TimeStep

#: Number of power bins.
NUM_BINS = 300
#: The x range covers every normal part of the mixture up to this many standard deviations.
RANGE_SIGMAS = 4.0
#: Opacity of the fill under each line.
FILL_ALPHA = 0.08


def time_step_from_datetime(moment: datetime) -> TimeStep:
    """Saturday and Sunday are weekend days; the time is rounded down to the quarter hour."""
    day_type = DAY_TYPES[1] if moment.weekday() >= 5 else DAY_TYPES[0]
    return TimeStep(day_type, moment.month, (moment.hour * 60 + moment.minute) // 15)


@dataclass(frozen=True)
class MixturePart:
    weight: float
    mean_kw: float
    sd_kw: float


def connection_distribution(gm: GmType, p_kw: float | None, step: TimeStep) -> list[MixturePart]:
    """Power distribution of one connection at ``step`` as a mixture of normals (sd 0 = point mass)."""
    scale = p_kw / PERCENT if p_kw is not None else 1.0
    index = (DAY_TYPES.index(step.day_type), step.month - 1, step.interval)
    offset = float(gm.trend.values()[index]) * scale if gm.trend is not None else 0.0
    probabilities = [float(c.on_probability()[index]) for c in gm.components]

    parts = []
    for states in itertools.product((False, True), repeat=len(gm.components)):
        weight = math.prod(p if on else 1.0 - p for p, on in zip(probabilities, states))
        if weight <= 0.0:
            continue
        on = [c for c, is_on in zip(gm.components, states) if is_on]
        mean = offset + sum(c.average for c in on) * scale
        sd = math.sqrt(sum(c.deviation**2 for c in on)) * abs(scale)
        parts.append(MixturePart(weight, mean, sd))
    return parts


def power_range(parts: Sequence[MixturePart]) -> tuple[float, float]:
    """Power range (kW) that covers 0 and every normal part up to ``RANGE_SIGMAS`` standard deviations."""
    low = min([p.mean_kw - RANGE_SIGMAS * p.sd_kw for p in parts] + [0.0])
    high = max([p.mean_kw + RANGE_SIGMAS * p.sd_kw for p in parts] + [0.0])
    return low, high


def binned_probability(
    parts: Sequence[MixturePart], edges: np.ndarray | None = None, num_bins: int = NUM_BINS
) -> tuple[np.ndarray, np.ndarray, dict[float, float]]:
    """Bin edges (kW), the chance per bin of the normal parts, and the point masses (kW -> chance).

    Without ``edges`` the bins span :func:`power_range`. Bins and point masses together add up to 1
    (up to the tails outside the bins).
    """
    if edges is None:
        low, high = power_range(parts)
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        edges = np.linspace(low, high, num_bins + 1)
    chance = np.zeros(len(edges) - 1)
    atoms: dict[float, float] = {}
    for part in parts:
        if part.sd_kw <= 0.0:
            atoms[part.mean_kw] = atoms.get(part.mean_kw, 0.0) + part.weight
        else:
            chance += part.weight * np.diff(norm.cdf(edges, loc=part.mean_kw, scale=part.sd_kw))
    return edges, chance, atoms


def plot_gm_distributions(gms: Mapping[GmKey, GmType], step: TimeStep, path: str | Path, title: str = "") -> Path:
    """All GMs (type number, P) of one connection overlaid in one plot at ``step``. Returns the file path.

    Every GM is a line with the chance per power bin; all GMs share the same bins, so the lines can be
    compared directly. The chance that a GM is completely off (a point mass) is given in the legend and
    marked with a triangle on top of the plot; the y axis is scaled to the lines, so these large
    chances do not flatten them.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(gms, key=lambda key: (key[0], key[1] or 0.0))
    if not keys:
        raise ValueError("No GMs to plot")
    distributions = {key: connection_distribution(gms[key], key[1], step) for key in keys}
    ranges = [power_range(parts) for parts in distributions.values()]
    low, high = min(r[0] for r in ranges), max(r[1] for r in ranges)
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, NUM_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = plt.get_cmap("tab10" if len(keys) <= 10 else "tab20")
    binned = {key: binned_probability(distributions[key], edges) for key in keys}
    peak = max((chance.max() for _e, chance, _a in binned.values()), default=0.0)
    top = peak * 1.1 if peak > 0 else 1.0
    for i, key in enumerate(keys):
        number, p_kw = key
        _edges, chance, atoms = binned[key]
        color = colors(i % colors.N)
        p_text = f", P = {p_kw:g} kW" if p_kw is not None else ""
        off_text = "; ".join(f"{w:.1%} at {kw:.2f} kW" for kw, w in sorted(atoms.items()))
        label = f"{number}: {gms[key].name}{p_text}" + (f"  (point mass {off_text})" if off_text else "")
        ax.plot(centers, chance, color=color, linewidth=1.6, label=label)
        ax.fill_between(centers, chance, color=color, alpha=FILL_ALPHA, linewidth=0)
        for kw in atoms:
            ax.plot([kw], [top], marker="v", markersize=9, color=color, clip_on=False, linestyle="none")
    ax.set_xlim(low, high)
    ax.set_ylim(0, top)
    ax.set_xlabel("Power per connection (kW)")
    ax.set_ylabel(f"Chance per {edges[1] - edges[0]:.3g} kW bin")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.set_title(title or f"GMs per connection at month {step.month}, {step.day_type} {step.clock}")
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
