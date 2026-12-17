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
    for path in [*XLSX, EXAMPLES / "example_gms_new.xlsx"]:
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


def write_household(path: Path, change: dict[str, object], drop: str = "") -> Path:
    """The example base load with some cells changed, and without the columns that start with ``drop``."""
    row = {**make_examples.gm_xlsx_row("Example household"), **change}
    columns = [c for c in make_examples.xlsx_columns() if not (drop and c.startswith(drop))]
    return make_examples.write_xlsx(path, [columns, [row.get(c) for c in columns]])


@pytest.mark.parametrize(
    ("drop", "message"),
    [
        ("Workday[2,", r"96 column\(s\) missing for distribution 2: Workday\[2,1\]"),
        ("Month[1,12]", r"1 column\(s\) missing for distribution 1: Month\[1,12\]"),
        ("Deviation[2]", r"missing for distribution 2: Deviation\[2\]"),
        ("Average[2]", r"no Average\[2\]"),
    ],
)
def test_xlsx_with_missing_columns_is_rejected(tmp_path: Path, drop: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sp.gm_types_from_xlsx(write_household(tmp_path / "m.xlsx", {}, drop))


def test_xlsx_with_empty_factors_is_rejected(tmp_path: Path) -> None:
    empty_months = {f"Month[2,{m}]": None for m in range(1, 13)}
    with pytest.raises(ValueError, match="factors of distribution 2 are all empty"):
        sp.gm_types_from_xlsx(write_household(tmp_path / "e.xlsx", empty_months))


def test_xlsx_sets_filled_with_zeros_do_not_count_as_distributions(tmp_path: Path) -> None:
    columns = make_examples.xlsx_columns()
    row = make_examples.gm_xlsx_row("Example EV charger")
    values = [0.0 if row.get(c) is None and not c.startswith("Trend") else row.get(c) for c in columns]
    (ev,) = sp.gm_types_from_xlsx(make_examples.write_xlsx(tmp_path / "z.xlsx", [columns, values]))
    assert len(ev.components) == 1 and not ev.is_base_load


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


def test_active_load_is_the_engines_truncated_model() -> None:
    from grid_gmm.model import GaussianComponent

    comp = sp.GmComponent(47.35, 100.0, np.ones(96), np.ones(96), np.ones(12))
    load = sp.ActiveLoad.of(comp, 3.0)
    engine = GaussianComponent(p_max=3.0, mu_ratio=0.4735, sigma_ratio=1.0)
    assert (load.lower, load.upper) == (0.0, 3.0)
    assert load.mean() == pytest.approx(engine.mean)
    ours = load.ppf(np.random.default_rng(1).random(200_000))
    theirs = engine.sample_active_power(200_000, rng=np.random.default_rng(2))
    assert ours.min() >= 0.0 and ours.max() <= 3.0
    np.testing.assert_allclose(np.percentile(ours, [5, 50, 95]), np.percentile(theirs, [5, 50, 95]), atol=0.02)
    assert ours.var() == pytest.approx(load.variance(), rel=0.01)


def test_active_load_bounds_without_p_and_for_generation() -> None:
    household = sp.ActiveLoad.of(sp.GmComponent(2.0, 1.5, np.ones(96), np.ones(96), np.ones(12)), None)
    solar = sp.ActiveLoad.of(sp.GmComponent(-8.0, 15.0, np.ones(96), np.ones(96), np.ones(12)), 5.0)
    assert (household.lower, household.upper) == (0.0, np.inf)
    assert household.mean() > 2.0  # the negative tail is cut off
    assert (solar.lower, solar.upper) == (-np.inf, np.inf)
    assert solar.mean() == pytest.approx(-0.4)


def test_monte_carlo_matches_the_engine() -> None:
    from grid_gmm.factors import FactorProfiles
    from grid_gmm.model import GaussianComponent
    from grid_gmm.simulation import MonteCarloEngine

    p_on = 0.3
    gm = flat_gm(90.0, 40.0, f=p_on)
    ours = sp.simulate_totals({(1, 11.0): 10}, {1: gm}, (0, 0, 0), 200_000, np.random.default_rng(3))
    engine = MonteCarloEngine(
        GaussianComponent(11.0, 0.9, 0.4), FactorProfiles(np.ones(12), np.ones(96), np.ones(96)), 4
    )
    theirs = engine.simulate_total_power(10, p_on, 200_000)
    np.testing.assert_allclose(np.percentile(ours, [50, 95, 99]), np.percentile(theirs, [50, 95, 99]), rtol=0.015)
    assert ours.mean() == pytest.approx(theirs.mean(), rel=0.01)


def test_normal_approximation_formulas() -> None:
    # 50 % of P = 10 kW -> mu = 5 kW, sigma = 1 kW (truncation at 0 and 10 kW is negligible)
    _mean, upper, _lower, _groups = sp.normal_approximation({(1, 10.0): 1}, {1: flat_gm(50.0, 10.0)})
    assert upper.max() == pytest.approx(5.0 + Z99, rel=1e-5)
    for correlation, sd in ((0.0, 2.0), (1.0, 4.0), (0.5, np.sqrt(4 + 0.5 * 12))):
        _m, upper, _l, _g = sp.normal_approximation({(1, 10.0): 4}, {1: flat_gm(50.0, 10.0, correlation=correlation)})
        assert upper.max() == pytest.approx(20.0 + Z99 * sd, rel=1e-5)
    # on half of the time, no spread: variance f (1 - f) mu^2
    _m, upper, _l, _g = sp.normal_approximation({(1, 2.0): 1}, {1: flat_gm(100.0, 0.0, f=0.5)})
    assert upper.max() == pytest.approx(1.0 + Z99)


@pytest.mark.parametrize(("correlation", "expected"), [(0.0, 20.0 + Z99 * 2.0), (1.0, 20.0 + Z99 * 4.0)])
def test_simulated_percentile_with_correlation(correlation: float, expected: float) -> None:
    result = sp.simultaneous_power({(1, 10.0): 4}, {1: flat_gm(50.0, 10.0, correlation=correlation)}, candidates=1)
    assert result.peak_kw == pytest.approx(expected, rel=0.02)


def test_simulated_percentile_of_an_on_off_load_is_the_load() -> None:
    # on half of the time: the 99th percentile is the full load, not mean + z sigma
    result = sp.simultaneous_power({(1, 2.0): 1}, {1: flat_gm(100.0, 0.0, f=0.5)}, candidates=1)
    assert result.peak_kw == pytest.approx(2.0)
    assert result.peak_mean_kw == pytest.approx(1.0)


def base_gm(*components: tuple[float, float, float], correlation: float = 0.0) -> sp.GmType:
    """Base load with constant factors; components are (average kW, deviation kW, factor)."""
    flat = [sp.GmComponent(a, d, np.full(96, f), np.full(96, f), np.ones(12)) for a, d, f in components]
    return sp.GmType("base", tuple(flat), correlation)


def test_base_load_weights_add_up_to_one() -> None:
    # factors that add up to 1.5 (some above 1) and to 0.5 are both rescaled
    high = base_gm((1.0, 0.1, 1.2), (3.0, 0.1, 0.3)).base_weights()
    low = base_gm((1.0, 0.1, 0.4), (3.0, 0.1, 0.1)).base_weights()
    np.testing.assert_allclose(high[:, 0, 0, 0], [0.8, 0.2])
    np.testing.assert_allclose(low, high)
    assert np.all(base_gm((1.0, 0.1, 0.0)).base_weights() == 0.0)


def test_base_load_connection_is_in_exactly_one_distribution() -> None:
    # 1 kW (80 %) or 3 kW (20 %): never 0 kW (off) and never 4 kW (both)
    gm = base_gm((1.0, 0.0, 0.8), (3.0, 0.0, 0.2))
    totals = sp.simulate_totals({(1, None): 1}, {1: gm}, (0, 0, 0), 50_000, np.random.default_rng(1))
    assert set(np.unique(totals)) == {1.0, 3.0}
    assert (totals == 3.0).mean() == pytest.approx(0.2, abs=0.01)


def test_base_load_moments_match_the_simulation() -> None:
    # the wide distribution is cut off at 0 kW; a correlation is ignored
    gm = base_gm((0.3, 0.1, 0.5), (0.8, 0.3, 0.7), (2.0, 1.8, 0.2), correlation=1.0)
    mean, var = gm.connection_moments(None)
    totals = sp.simulate_totals({(1, None): 20}, {1: gm}, (1, 6, 40), 200_000, np.random.default_rng(2))
    assert totals.min() > 0.0
    assert totals.mean() == pytest.approx(20 * mean[1, 6, 40], rel=0.005)
    assert totals.var() == pytest.approx(20 * var[1, 6, 40], rel=0.02)
    _mean, upper, _lower, _groups = sp.normal_approximation({(1, None): 20}, {1: gm})
    assert upper[1, 6, 40] == pytest.approx(20 * mean[1, 6, 40] + Z99 * np.sqrt(20 * var[1, 6, 40]))


def test_base_load_and_device_add_up() -> None:
    gms = {1: base_gm((1.0, 0.0, 0.5), (1.0, 0.0, 0.1)), 2: flat_gm(50.0, 0.0)}
    totals = sp.simulate_totals({(1, None): 4, (2, 6.0): 2}, gms, (0, 0, 0), 100, np.random.default_rng(3))
    np.testing.assert_allclose(totals, 4 * 1.0 + 2 * 3.0)


def test_calculation_at_a_fixed_time() -> None:
    workday = np.zeros(96)
    workday[72] = 1.0  # on at 18:00 only
    gm = sp.GmType("x", (sp.GmComponent(100.0, 0.0, workday, workday, np.ones(12)),))
    at_peak = sp.simultaneous_power({(1, 2.0): 3}, {1: gm}, at=sp.TimeStep("workday", 3, 72))
    assert at_peak.peak_kw == pytest.approx(6.0) and at_peak.feed_in_kw == pytest.approx(6.0)
    assert at_peak.peak_time == at_peak.feed_in_time == sp.TimeStep("workday", 3, 72)
    at_night = sp.simultaneous_power({(1, 2.0): 3}, {1: gm}, at=sp.TimeStep("weekend", 7, 8))
    assert at_night.peak_kw == 0.0 and at_night.peak_time == sp.TimeStep("weekend", 7, 8)


def test_number_of_distributions_decides_the_kind_of_gm() -> None:
    base, device = base_gm((1.0, 0.0, 0.5), (3.0, 0.0, 0.5)), flat_gm(50.0, 0.0)
    assert base.is_base_load and not device.is_base_load
    # the power of a base load is in the GM: a P makes no difference
    for p_kw in (None, 11.0):
        totals = sp.simulate_totals({(1, p_kw): 1}, {1: base}, (0, 0, 0), 1000, np.random.default_rng(1))
        assert set(np.unique(totals)) == {1.0, 3.0}
        assert base.connection_moments(p_kw)[0][0, 0, 0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="needs a P"):
        sp.simulate_totals({(1, None): 1}, {1: device}, (0, 0, 0), 10, np.random.default_rng(1))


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


def test_generation_gms_are_recognised() -> None:
    (household,) = sp.gm_types_from_xlsx(XLSX[0])
    ev, solar = sp.gm_types_from_xlsx(XLSX[1])
    assert solar.is_generation
    assert not household.is_generation and not ev.is_generation


# --- plot --------------------------------------------------------------------------------------


def test_time_step_from_datetime() -> None:
    assert plot_gms.time_step_from_datetime(datetime(2026, 7, 4, 13, 20)) == sp.TimeStep("weekend", 7, 53)
    assert plot_gms.time_step_from_datetime(datetime(2026, 1, 14, 18, 0)) == sp.TimeStep("workday", 1, 72)


def test_plotted_distribution_matches_the_calculation() -> None:
    (household,) = sp.gm_types_from_xlsx(XLSX[0])
    step = sp.TimeStep("workday", 1, 76)
    dx = 0.002
    dist = plot_gms.connection_distribution(household, None, step, dx)
    mean, var = household.connection_moments(None)
    assert dist.chance.sum() == pytest.approx(1.0)
    assert (dist.power_kw * dist.chance).sum() == pytest.approx(mean[0, 0, 76], abs=dx)
    assert ((dist.power_kw - mean[0, 0, 76]) ** 2 * dist.chance).sum() == pytest.approx(var[0, 0, 76], rel=0.01)
    assert dist.off_chance == 0.0  # a base load is never off
    assert dist.continuous().sum() == pytest.approx(1.0)
    edges = np.linspace(-0.3, 9.1, 97)  # not aligned with the grid
    assert dist.binned(edges).sum() == pytest.approx(1.0 - dist.off_chance, abs=1e-6)


def test_plotted_device_distribution_matches_the_calculation() -> None:
    ev = sp.gm_types_from_xlsx(XLSX[1])[0]
    step = sp.TimeStep("workday", 1, 76)
    dist = plot_gms.connection_distribution(ev, 7.4, step, 0.002)
    mean, _var = ev.connection_moments(7.4)
    assert (dist.power_kw * dist.chance).sum() == pytest.approx(mean[0, 0, 76], abs=0.002)
    (p_on,) = plot_gms.on_probabilities(ev, step)
    assert p_on == pytest.approx(ev.components[0].on_probability()[0, 0, 76])
    assert dist.off_chance == pytest.approx(1 - p_on)
    assert dist.continuous().sum() == pytest.approx(p_on)


def test_binning_has_no_jitter() -> None:
    flat = plot_gms.GridDistribution(np.arange(0, 1000) * 0.01, np.full(1000, 0.001), 0.0, 0.0)
    chance = flat.binned(np.linspace(0.0, 9.0, 31))  # 30 bins of 0.3 kW = 30 grid points each
    np.testing.assert_allclose(chance, 0.03, rtol=1e-9)


def test_plotted_load_has_no_negative_power() -> None:
    gm = flat_gm(47.35, 100.0, f=0.4)
    dist = plot_gms.connection_distribution(gm, 3.0, sp.TimeStep("workday", 1, 0), 0.01)
    assert dist.chance[dist.power_kw < -0.005].sum() == 0.0
    assert dist.chance[dist.power_kw > 3.005].sum() == 0.0


# --- command line ------------------------------------------------------------------------------


def test_cli_time_applies_to_all_subnetworks(tmp_path: Path) -> None:
    args = [str(GNF), "--gm-xlsx", *map(str, XLSX), "--runs", "2000", "--time", "2026-07-04 13:20", "--output"]
    assert sp.main([*args, str(tmp_path / "t")]) == 0
    with open(tmp_path / "t.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    for row in rows:  # a Saturday, rounded down to 13:15
        assert (row["peak_month"], row["peak_day_type"], row["peak_time"]) == ("7", "weekend", "13:15")
        assert (row["feed_in_month"], row["feed_in_day_type"], row["feed_in_time"]) == ("7", "weekend", "13:15")
        assert float(row["p1_kw"]) <= float(row["p99_kw"])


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


def test_cli_no_generation_leaves_out_solar(tmp_path: Path) -> None:
    args = [str(GNF), "--gm-xlsx", *map(str, XLSX), "--output", str(tmp_path / "r"), "--no-generation"]
    assert sp.main(args) == 0
    with open(tmp_path / "r.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert all(float(r["p1_kw"]) >= 0 for r in rows)
    with open(tmp_path / "r_by_gm.csv", newline="") as fh:
        assert "Example solar panels" not in {r["gm_type"] for r in csv.DictReader(fh)}


def test_cli_ignores_p_of_a_base_load(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = GNF.read_text(encoding="utf-8").replace("GMTypeNumber:1 ", "GMTypeNumber:1 P:0,011 ", 1)
    gnf = tmp_path / GNF.name  # same name: it is in the output
    gnf.write_text(text, encoding="utf-8")
    args = ["--gm-xlsx", *map(str, XLSX), "--runs", "1000", "--output"]
    assert sp.main([str(GNF), *args, str(tmp_path / "a")]) == 0
    assert capsys.readouterr().err == ""
    assert sp.main([str(gnf), *args, str(tmp_path / "b"), "--plot-time", "2026-01-14 18:00"]) == 0
    captured = capsys.readouterr()
    assert "GM type 1 (Example household) is a base load" in captured.err
    assert "base load, 2 distributions" in captured.out
    assert (tmp_path / "a.csv").read_text() == (tmp_path / "b.csv").read_text()
    assert (tmp_path / "a_by_gm.csv").read_text() == (tmp_path / "b_by_gm.csv").read_text()


def test_cli_stops_on_an_incomplete_xlsx(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    broken = write_household(tmp_path / "broken.xlsx", {}, "Workday[2,")
    assert sp.main([str(GNF), "--gm-xlsx", str(broken), str(XLSX[1]), "--output", str(tmp_path / "x")]) == 1
    err = capsys.readouterr().err
    assert "broken.xlsx" in err and "Workday[2,1]" in err
    assert not (tmp_path / "x.csv").exists()


def test_cli_stops_on_a_device_without_p(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    text = GNF.read_text(encoding="utf-8").replace("GMTypeNumber:4 P:0,0022 ", "GMTypeNumber:4 ")
    gnf = tmp_path / "no_p.gnf"
    gnf.write_text(text, encoding="utf-8")
    args = ["--gm-xlsx", *map(str, XLSX), "--output", str(tmp_path / "w"), "--runs", "100"]
    assert sp.main([str(gnf), *args]) == 1
    assert "4: Example heat pump" in capsys.readouterr().err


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
