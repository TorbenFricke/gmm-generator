"""Plot the power distribution of every GM in a network at one time stamp.

A base load (a GM without P) is a mixture: the connection is always in exactly one of the
distributions, so the line is their weighted sum and the area under it is 1.

For one connection with a device, every GM component is on with probability ``p(on)`` (day factor x month factor
at that time) and then draws its load from the same truncated normal distribution as the calculation
and the engine (:class:`simultaneous_power.ActiveLoad`: a load is limited to ``[0, P]``); the trend is
added as a constant. The components are independent, so the distribution of the connection's power
is the convolution of the per-component distributions; it is computed numerically on a fine grid.
The combination "all components off" is a point mass at the trend value (0 kW without a trend).

All GMs (type and P) used in the network are overlaid in one plot of one connection: power on the x
axis, the chance per power bin on the y axis, with the same bins for every GM. The area under each
line is the chance that the GM is on at that moment (P(on) per component is in the legend); the
chance that a device is completely off is marked with a triangle on top of the plot.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from simultaneous_power import DAY_TYPES, ActiveLoad, GmKey, GmType, TimeStep

#: Number of power bins in the plot.
NUM_BINS = 300
#: Grid points per plot bin for the numerical convolution.
FINE_PER_BIN = 10
#: An untruncated side of a load is shown up to this many standard deviations from ``mu``.
RANGE_SIGMAS = 4.0
#: Opacity of the fill under each line.
FILL_ALPHA = 0.08


def time_step_from_datetime(moment: datetime) -> TimeStep:
    """Saturday and Sunday are weekend days; the time is rounded down to the quarter hour."""
    day_type = DAY_TYPES[1] if moment.weekday() >= 5 else DAY_TYPES[0]
    return TimeStep(day_type, moment.month, (moment.hour * 60 + moment.minute) // 15)


def _index(step: TimeStep) -> tuple[int, int, int]:
    return (DAY_TYPES.index(step.day_type), step.month - 1, step.interval)


def on_probabilities(gm: GmType, step: TimeStep) -> list[float]:
    """P(on) of every component of a device at ``step``: clip(day factor x month factor, 0, 1)."""
    return [float(c.on_probability()[_index(step)]) for c in gm.components]


def load_range(load: ActiveLoad) -> tuple[float, float]:
    """Finite range (kW) of a load while on: its bounds, or ``RANGE_SIGMAS`` from ``mu`` where unbounded."""
    if load.deterministic:
        return load.mean(), load.mean()
    low = load.lower if np.isfinite(load.lower) else load.mu - RANGE_SIGMAS * load.sigma
    high = load.upper if np.isfinite(load.upper) else load.mu + RANGE_SIGMAS * load.sigma
    return low, high


def connection_range(gm: GmType, p_kw: float | None, step: TimeStep) -> tuple[float, float]:
    """Range (kW) of the power of one connection at ``step``, including 0 kW (a device that is off)."""
    offset = float(gm.trend_kw(p_kw)[_index(step)])
    if p_kw is None:
        ranges = [load_range(ActiveLoad.of(comp, None)) for comp in gm.components]
        return (
            offset + min([lo for lo, _hi in ranges] + [0.0]),
            offset + max([hi for _lo, hi in ranges] + [0.0]),
        )
    low = high = offset
    for comp in gm.components:
        lo, hi = load_range(ActiveLoad.of(comp, p_kw))
        low, high = low + min(lo, 0.0), high + max(hi, 0.0)
    return low, high


@dataclass(frozen=True)
class GridDistribution:
    """Power distribution of one connection on the grid ``power_kw``: ``chance`` per grid point.

    ``off_chance`` of it is the point mass "all components off" at ``off_kw`` (also in ``chance``).
    """

    power_kw: np.ndarray
    chance: np.ndarray
    off_kw: float
    off_chance: float

    def continuous(self) -> np.ndarray:
        """``chance`` without the point mass "all components off"."""
        chance = self.chance.copy()
        chance[int(np.argmin(np.abs(self.power_kw - self.off_kw)))] -= self.off_chance
        return np.clip(chance, 0.0, None)

    def binned(self, edges: np.ndarray) -> np.ndarray:
        """Chance per bin of :meth:`continuous`. Each grid point stands for ``[x - dx/2, x + dx/2)``;
        the cumulative chance is interpolated at the bin edges, so bins that do not line up with the
        grid get their exact share (no jitter from counting grid points per bin)."""
        continuous = self.continuous()
        if len(self.power_kw) < 2:
            return np.histogram(self.power_kw, bins=edges, weights=continuous)[0]
        half = 0.5 * (self.power_kw[1] - self.power_kw[0])
        cumulative = np.concatenate([[0.0], np.cumsum(continuous)])
        knots = np.concatenate([[self.power_kw[0] - half], self.power_kw + half])
        return np.diff(np.interp(edges, knots, cumulative))


def _load_pmf(load: ActiveLoad, dx: float) -> tuple[int, np.ndarray]:
    """Grid index of the first point and the chance per grid point of a load; the grid includes 0 kW."""
    lo, hi = load_range(load)
    k_lo, k_hi = min(math.floor(lo / dx), 0), max(math.ceil(hi / dx), 0)
    k = np.arange(k_lo, k_hi + 1)
    if load.deterministic:
        return k_lo, np.where(k == int(round(load.mean() / dx)), 1.0, 0.0)
    # chance of [(k - 1/2) dx, (k + 1/2) dx) for every grid point k
    pmf = np.diff(load.cdf(np.append(k - 0.5, k_hi + 0.5) * dx))
    pmf[0] += float(load.cdf(np.array([(k_lo - 0.5) * dx]))[0])
    pmf[-1] += 1.0 - float(load.cdf(np.array([(k_hi + 0.5) * dx]))[0])
    return k_lo, pmf


def _base_load_distribution(gm: GmType, step: TimeStep, dx: float) -> GridDistribution:
    """Weighted sum of the distributions of a base load; it has no "off" state."""
    index = _index(step)
    offset = float(gm.trend_kw(None)[index])
    weights = gm.base_weights()[(slice(None), *index)]
    if weights.sum() <= 0:  # no load at this moment
        return GridDistribution(np.array([offset]), np.array([1.0]), offset, 1.0)
    pmfs = [_load_pmf(ActiveLoad.of(comp, None), dx) for comp in gm.components]
    first = min(k_lo for k_lo, _pmf in pmfs)
    chance = np.zeros(max(k_lo + len(pmf) for k_lo, pmf in pmfs) - first)
    for w, (k_lo, pmf) in zip(weights, pmfs):
        chance[k_lo - first : k_lo - first + len(pmf)] += w * pmf
    power = (int(round(offset / dx)) + first + np.arange(len(chance))) * dx
    return GridDistribution(power, chance, offset, 0.0)


def connection_distribution(gm: GmType, p_kw: float | None, step: TimeStep, dx: float) -> GridDistribution:
    """Distribution of the power of one connection at ``step`` on a grid with spacing ``dx`` (kW)."""
    if p_kw is None:
        return _base_load_distribution(gm, step, dx)
    index = _index(step)
    offset = float(gm.trend_kw(p_kw)[index])
    origin = int(round(offset / dx))  # grid index of the first point
    chance = np.array([1.0])
    off_chance = 1.0
    for comp, f in zip(gm.components, on_probabilities(gm, step)):
        k_lo, pmf = _load_pmf(ActiveLoad.of(comp, p_kw), dx)
        component = f * pmf
        component[-k_lo] += 1.0 - f  # off: 0 kW
        chance = np.convolve(chance, component)
        origin += k_lo
        off_chance *= 1.0 - f
    power = (origin + np.arange(len(chance))) * dx
    return GridDistribution(power, chance, offset, off_chance)


def plot_gm_distributions(
    gms: Mapping[GmKey, GmType], step: TimeStep, path: str | Path, title: str = "", show: bool = False
) -> Path:
    """All GMs (type number, P) of one connection overlaid in one plot at ``step``. Returns the file path.

    With ``show`` the plot is also opened in an interactive window (zoom and pan with the toolbar;
    click a legend entry to hide or show that GM). The call returns when the window is closed.

    Every GM is a line with the chance per power bin; all GMs share the same bins, so the lines can be
    compared directly. For a base load the legend gives the weight of each distribution and the area
    under the line is 1. For a device the line includes P(on) at ``step`` (in the legend): the area
    under it is the chance that the device is on. The rest, the chance that the device is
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
    ranges = [connection_range(gms[key], key[1], step) for key in keys]
    low, high = min(r[0] for r in ranges), max(r[1] for r in ranges)
    if high - low < 1e-9:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, NUM_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dx = (high - low) / (NUM_BINS * FINE_PER_BIN)
    distributions = {key: connection_distribution(gms[key], key[1], step, dx) for key in keys}

    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = plt.get_cmap("tab10" if len(keys) <= 10 else "tab20")
    binned = {key: dist.binned(edges) for key, dist in distributions.items()}
    peak = max((chance.max() for chance in binned.values()), default=0.0)
    top = peak * 1.1 if peak > 0 else 1.0
    artists: dict[str, list] = {}
    for i, key in enumerate(keys):
        number, p_kw = key
        chance = binned[key]
        dist = distributions[key]
        color = colors(i % colors.N)
        p_text = f", P = {p_kw:g} kW" if p_kw is not None else ""
        if p_kw is None:
            shares = gms[key].base_weights()[(slice(None), *_index(step))]
            detail = "base load, weights " + (" / ".join(f"{w:.1%}" for w in shares) or "-")
        else:
            detail = "P(on) " + (" / ".join(f"{p:.1%}" for p in on_probabilities(gms[key], step)) or "-")
            detail += f", off at {dist.off_kw:.2f} kW" if abs(dist.off_kw) > 1e-9 else ""
        label = f"{number}: {gms[key].name}{p_text}  ({detail})"
        (line,) = ax.plot(centers, chance, color=color, linewidth=1.6, label=label)
        artists[label] = [line, ax.fill_between(centers, chance, color=color, alpha=FILL_ALPHA, linewidth=0)]
        if dist.off_chance > 0:
            artists[label] += ax.plot(
                [dist.off_kw], [top], marker="v", markersize=9, color=color, clip_on=False, ls="none"
            )
    ax.set_xlim(low, high)
    ax.set_ylim(0, top)
    ax.set_xlabel("Power per connection (kW)")
    ax.set_ylabel(f"Chance per {edges[1] - edges[0]:.3g} kW bin")
    ax.grid(alpha=0.3)
    legend = ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    ax.annotate(
        "Area under each line = P(on) at this moment; for a base load it is 1 (never off).\n"
        "▼ = power while a device is off (0 kW, or the trend value); its chance is 1 − that area.",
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
