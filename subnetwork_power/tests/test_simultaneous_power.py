"""Tests for the subnetwork power script; run with ``pytest subnetwork_power/tests``."""

from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import make_examples  # noqa: E402
import plot_gms  # noqa: E402
import simultaneous_power as sp  # noqa: E402

EXAMPLES = HERE.parent / "examples"
GNF = EXAMPLES / "example_network.gnf"
XLSX = [EXAMPLES / "example_gms_household.xlsx", EXAMPLES / "example_gms_ev_solar.xlsx"]
Z99 = NormalDist().inv_cdf(0.99)


def flat_gm(average: float, deviation: float, f: float = 1.0, correlation: float = 0.0) -> sp.GmType:
    comp = sp.GmComponent(average, deviation, np.full(96, f), np.full(96, f), np.ones(12))
    return sp.GmType("flat", (comp,), correlation)


# --- parsing -----------------------------------------------------------------------------------


def test_parse_fields_handles_quotes_and_decimal_commas() -> None:
    fields = sp.parse_fields("Number:3 Name:'It''s a name' P:0,011 Empty:''")
    assert fields == {"Number": "3", "Name": "It's a name", "P": "0,011", "Empty": ""}
    assert sp.to_float(fields["P"]) == pytest.approx(0.011)
    assert sp.to_float("") is None


def test_examples_are_up_to_date(tmp_path: Path) -> None:
    make_examples.write_examples(tmp_path)
    assert (tmp_path / "example_network.gnf").read_bytes() == GNF.read_bytes()
    for path in XLSX:
        assert sp.read_xlsx_rows(tmp_path / path.name) == sp.read_xlsx_rows(path)


def test_gnf_gm_types_name_all_types_and_define_only_some() -> None:
    names, types = sp.gm_types_from_gnf(sp.read_gnf(GNF))
    assert names == {1: "Example household", 2: "Example EV charger", 3: "Example solar panels", 4: "Example heat pump"}
    assert [gm.name for gm in types] == ["Example heat pump"]
    heat_pump = types[0]
    assert heat_pump.components[0].average == pytest.approx(55.0)
    assert heat_pump.components[0].month[6] == pytest.approx(0.1)


def test_xlsx_round_trip_matches_example_definition() -> None:
    (household,) = sp.gm_types_from_xlsx(XLSX[0])
    ev, solar = sp.gm_types_from_xlsx(XLSX[1])
    expected = make_examples.EXAMPLE_GMS["Example household"]["components"]
    assert len(household.components) == 2
    for comp, (average, deviation, workday, weekend, month) in zip(household.components, expected):
        assert comp.average == pytest.approx(average)
        assert comp.deviation == pytest.approx(deviation)
        np.testing.assert_allclose(comp.workday, workday, atol=1e-6)
        np.testing.assert_allclose(comp.weekend, weekend, atol=1e-6)
        np.testing.assert_allclose(comp.month, month, atol=1e-6)
    assert ev.trend is None and ev.correlation == 0.0
    assert solar.correlation == 1.0
    assert solar.trend is not None and solar.trend.month[5] == pytest.approx(1.0)


def test_xlsx_trend_on_workdays_only_is_kept(tmp_path: Path) -> None:
    columns = make_examples.xlsx_columns()
    row = {"Name": "Trend only", "TrendWorkday[1]": -50.0, "TrendMonth[1]": 1.0}
    path = make_examples.write_xlsx(tmp_path / "t.xlsx", [columns, [row.get(c) for c in columns]])
    (gm,) = sp.gm_types_from_xlsx(path)
    assert gm.components == ()
    assert gm.trend is not None and gm.trend.workday[0] == -50.0 and gm.trend.weekend[0] == 0.0


def test_xlsx_with_inline_strings_from_the_repo_export_is_read() -> None:
    path = HERE.parents[1] / "ev_penetration" / "results" / "ev_gm.xlsx"
    if not path.exists():
        pytest.skip("repo export not present")
    types = sp.gm_types_from_xlsx(path)
    assert len(types) == 2
    assert all(len(gm.components) == 1 and gm.components[0].workday.max() > 0 for gm in types)


def test_xlsx_definitions_replace_gnf_definitions() -> None:
    gnf_gm = sp.GmType("Example solar panels", (), 0.0, None, "gnf")
    library = sp.build_gm_library([gnf_gm], XLSX)
    assert library[sp.name_key(" example solar panels ")].source == str(XLSX[1])


# --- topology ----------------------------------------------------------------------------------


def test_subnetworks_respect_open_switches_and_transformers() -> None:
    subs = sp.find_subnetworks(sp.read_gnf(GNF))
    assert [(s.label, s.sources, s.connections, s.nodes) for s in subs] == [
        ("Example station A", 1, 10, 3),
        ("Example node B", 1, 5, 2),
        ("Example island node", 0, 3, 1),
    ]
    assert subs[0].gm_counts == {(1, None): 10, (3, 5.0): 10, (2, 7.4): 3}
    assert subs[1].gm_counts == {(1, None): 5, (4, 2.2): 5}


def test_subnetworks_without_names_are_numbered_and_duplicates_get_a_suffix(tmp_path: Path) -> None:
    text = GNF.read_text(encoding="utf-8")
    for name in (*make_examples.SOURCE_NAMES.values(), *make_examples.NODE_NAMES.values()):
        text = text.replace(f"Name:'{name}' ", "")
    unnamed = tmp_path / "unnamed.gnf"
    unnamed.write_text(text, encoding="utf-8")
    assert [s.label for s in sp.find_subnetworks(sp.read_gnf(unnamed))] == ["S1", "S2", "S3"]

    same = tmp_path / "same.gnf"
    same.write_text(GNF.read_text(encoding="utf-8").replace("Example island node", "Example node B"), encoding="utf-8")
    assert [s.label for s in sp.find_subnetworks(sp.read_gnf(same))][1:] == ["Example node B", "Example node B (2)"]


# --- calculation -------------------------------------------------------------------------------


def test_single_connection_is_mean_plus_z_sigma() -> None:
    # 50 % of P = 10 kW -> mu = 5 kW, sigma = 1 kW, always on
    result = sp.simultaneous_power({(1, 10.0): 1}, {1: flat_gm(50.0, 10.0)})
    assert result.peak_kw == pytest.approx(5.0 + Z99 * 1.0)
    assert result.feed_in_kw == pytest.approx(5.0 - Z99 * 1.0)


@pytest.mark.parametrize(("correlation", "expected_sd"), [(0.0, 2.0), (1.0, 4.0), (0.5, np.sqrt(4 + 0.5 * 12))])
def test_correlation_between_connections(correlation: float, expected_sd: float) -> None:
    result = sp.simultaneous_power({(1, 10.0): 4}, {1: flat_gm(50.0, 10.0, correlation=correlation)})
    assert result.peak_kw == pytest.approx(20.0 + Z99 * expected_sd)


def test_on_off_variance_and_gm_without_p_in_kw() -> None:
    # no P: average in kW; on half of the time, no spread -> variance f (1 - f) mu^2
    result = sp.simultaneous_power({(1, None): 1}, {1: flat_gm(2.0, 0.0, f=0.5)})
    assert result.peak_mean_kw == pytest.approx(1.0)
    assert result.peak_kw == pytest.approx(1.0 + Z99 * 1.0)


def test_peak_time_and_trend() -> None:
    workday = np.zeros(96)
    workday[72] = 1.0  # 18:00
    month = np.zeros(12)
    month[0] = 1.0
    comp = sp.GmComponent(100.0, 0.0, workday, np.zeros(96), month)
    trend = sp.GmTrend(np.full(96, -50.0), np.full(96, -50.0), np.ones(12))
    result = sp.simultaneous_power({(1, 2.0): 3}, {1: sp.GmType("x", (comp,), trend=trend)})
    assert (result.peak_time.month, result.peak_time.day_type, result.peak_time.clock) == (1, "workday", "18:00")
    assert result.peak_kw == pytest.approx(3 * (2.0 - 1.0))
    assert result.feed_in_kw == pytest.approx(-3.0)


# --- plot --------------------------------------------------------------------------------------


def test_time_step_from_datetime() -> None:
    assert plot_gms.time_step_from_datetime(datetime(2026, 7, 4, 13, 20)) == sp.TimeStep("weekend", 7, 53)
    assert plot_gms.time_step_from_datetime(datetime(2026, 1, 14, 18, 0)) == sp.TimeStep("workday", 1, 72)


def test_connection_distribution_sums_to_one_and_has_the_right_mean() -> None:
    (household,) = sp.gm_types_from_xlsx(XLSX[0])
    step = sp.TimeStep("workday", 1, 76)
    parts = plot_gms.connection_distribution(household, None, step)
    mean, _var = household.connection_moments(None)
    assert len(parts) == 4
    assert sum(p.weight for p in parts) == pytest.approx(1.0)
    assert sum(p.weight * p.mean_kw for p in parts) == pytest.approx(mean[0, 0, 76])
    edges, chance, atoms = plot_gms.binned_probability(parts)
    assert chance.sum() + sum(atoms.values()) == pytest.approx(1.0, abs=1e-3)
    assert list(atoms) == [0.0]
    # the area under the line is the chance that at least one component is on
    p_on = plot_gms.on_probabilities(household, step)
    assert atoms[0.0] == pytest.approx(np.prod([1 - p for p in p_on]))
    assert p_on[0] == pytest.approx(household.components[0].on_probability()[0, 0, 76])


# --- command line ------------------------------------------------------------------------------


def test_cli_writes_csvs_and_plot(tmp_path: Path) -> None:
    stem = tmp_path / "result"
    args = [str(GNF), "--gm-xlsx", *map(str, XLSX), "--output", str(stem), "--plot-time", "2026-07-04 13:00"]
    assert sp.main(args) == 0
    with open(tmp_path / "result.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["subnetwork"] for r in rows] == ["Example station A", "Example node B", "Example island node"]
    assert all(float(r["p99_kw"]) > 0 for r in rows)
    assert float(rows[0]["p1_kw"]) < 0  # solar feed-in
    assert (tmp_path / "result_by_gm.csv").exists()
    assert (tmp_path / "result_gms_20260704_1300.png").stat().st_size > 0


def test_cli_stops_on_missing_gms_unless_skipped(tmp_path: Path) -> None:
    assert sp.main([str(GNF), "--output", str(tmp_path / "a")]) == 1
    assert sp.main([str(GNF), "--output", str(tmp_path / "b"), "--skip-missing"]) == 0
    assert sp.main([str(GNF), "--gm-xlsx", *map(str, XLSX), "--no-gnf-gms", "--output", str(tmp_path / "c")]) == 1


def test_interactive_plot_toggles_gms_from_the_legend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from types import SimpleNamespace

    import matplotlib.pyplot as plt

    toggled = []

    def fake_show() -> None:
        fig = plt.gcf()
        legend = fig.axes[0].get_legend()
        handle = legend.get_lines()[0]
        line = fig.axes[0].get_lines()[0]
        fig.canvas.callbacks.process("pick_event", SimpleNamespace(artist=handle))
        toggled.append(line.get_visible())
        fig.canvas.callbacks.process("pick_event", SimpleNamespace(artist=legend.get_texts()[0]))
        toggled.append(line.get_visible())

    monkeypatch.setattr(plt, "show", fake_show)
    (household,) = sp.gm_types_from_xlsx(XLSX[0])
    path = plot_gms.plot_gm_distributions(
        {(1, None): household}, sp.TimeStep("workday", 1, 76), tmp_path / "p.png", show=True
    )
    assert path.exists()
    assert toggled == [False, True]
