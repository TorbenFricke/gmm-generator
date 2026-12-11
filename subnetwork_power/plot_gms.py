"""Plot the power distribution of every GM in a network at one time stamp.

For one connection, every GM component is on with probability ``f`` (day factor x month factor at
that time) and then draws ``N(mu, sigma^2)``; the trend is added as a constant. The distribution of
the connection's power is therefore a mixture over all on/off combinations of its components: the
combination "all off" is a point mass at the trend value (0 kW without a trend), the others are normal
distributions. All GMs (type and P) used in the network are overlaid in one plot of one connection:
power on the x axis, the chance per power bin on the y axis, with the same bins for every GM. The
area under each line is the chance that the GM is on at that moment (P(on) per component is in the
legend); the chance that it is completely off is marked with a triangle on top of the plot.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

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


def _index(step: TimeStep) -> tuple[int, int, int]:
    return (DAY_TYPES.index(step.day_type), step.month - 1, step.interval)


def on_probabilities(gm: GmType, step: TimeStep) -> list[float]:
    """P(on) of every component of ``gm`` at ``step``: clip(day factor x month factor, 0, 1)."""
    return [float(c.on_probability()[_index(step)]) for c in gm.components]


def connection_distribution(gm: GmType, p_kw: float | None, step: TimeStep) -> list[MixturePart]:
    """Power distribution of one connection at ``step`` as a mixture of normals (sd 0 = point mass)."""
    scale = p_kw / PERCENT if p_kw is not None else 1.0
    offset = float(gm.trend.values()[_index(step)]) * scale if gm.trend is not None else 0.0
    probabilities = on_probabilities(gm, step)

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


def plot_gm_distributions(
    gms: Mapping[GmKey, GmType], step: TimeStep, path: str | Path, title: str = "", show: bool = False
) -> Path:
    """All GMs (type number, P) of one connection overlaid in one plot at ``step``. Returns the file path.

    With ``show`` the plot is also opened in an interactive window (zoom and pan with the toolbar;
    click a legend entry to hide or show that GM). The call returns when the window is closed.

    Every GM is a line with the chance per power bin; all GMs share the same bins, so the lines can be
    compared directly. Each line includes P(on) at ``step``: the area under it is the chance that the
    GM is on. P(on) of every component is given in the legend. The rest, the chance that the GM is
    completely off (a point mass at 0 kW or at the trend value), is marked with a triangle on top of
    the plot; the y axis is scaled to the lines, so these large chances do not flatten them.
    """
    import matplotlib

    if not show:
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
    artists: dict[str, list] = {}
    for i, key in enumerate(keys):
        number, p_kw = key
        _edges, chance, atoms = binned[key]
        color = colors(i % colors.N)
        p_text = f", P = {p_kw:g} kW" if p_kw is not None else ""
        p_on = " / ".join(f"{p:.1%}" for p in on_probabilities(gms[key], step)) or "-"
        off_kw = [kw for kw in atoms if abs(kw) > 1e-9]
        off_text = f", off at {off_kw[0]:.2f} kW" if off_kw else ""
        label = f"{number}: {gms[key].name}{p_text}  (P(on) {p_on}{off_text})"
        (line,) = ax.plot(centers, chance, color=color, linewidth=1.6, label=label)
        artists[label] = [line, ax.fill_between(centers, chance, color=color, alpha=FILL_ALPHA, linewidth=0)]
        for kw in atoms:
            artists[label] += ax.plot([kw], [top], marker="v", markersize=9, color=color, clip_on=False, ls="none")
    ax.set_xlim(low, high)
    ax.set_ylim(0, top)
    ax.set_xlabel("Power per connection (kW)")
    ax.set_ylabel(f"Chance per {edges[1] - edges[0]:.3g} kW bin")
    ax.grid(alpha=0.3)
    legend = ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.annotate(
        "Area under each line = P(on) at this moment (for several components: chance that any is on).\n"
        "▼ = power while completely off (0 kW, or the trend value); its chance is 1 − that area.",
        (0.0, -0.13),
        xycoords="axes fraction",
        va="top",
        fontsize=8,
        color="#555555",
    )
    ax.set_title(title or f"GMs per connection at month {step.month}, {step.day_type} {step.clock}")
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    if show:
        _make_legend_clickable(fig, legend, artists)
        plt.show()
    plt.close(fig)
    return out


def _make_legend_clickable(fig: Any, legend: Any, artists: Mapping[str, list]) -> None:
    """Clicking a legend entry (line or text) hides or shows the line, fill and marker of that GM."""
    by_handle = {}
    for handle, text in zip(legend.get_lines(), legend.get_texts()):
        for item in (handle, text):
            item.set_picker(5)
            by_handle[item] = (handle, text, artists[text.get_text()])

    def on_pick(event: Any) -> None:
        if event.artist not in by_handle:
            return
        handle, text, items = by_handle[event.artist]
        visible = not items[0].get_visible()
        for item in items:
            item.set_visible(visible)
        handle.set_alpha(1.0 if visible else 0.2)
        text.set_alpha(1.0 if visible else 0.4)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("pick_event", on_pick)
