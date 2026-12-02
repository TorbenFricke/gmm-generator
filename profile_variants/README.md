# Profile variants: one GM per variant

`generate_variant_gms.py` reads a CSV that contains several load profiles (variants) and fits one
Gaussian model (GM) for each. It also plots the winter week with the highest peak of all variants
in a single figure, so you can check the differences between them by eye.

## Input

A long-format CSV with these columns (comma, semicolon or tab separated):

| Column | Use |
| --- | --- |
| `profile_group` | ignored |
| `profile_variant` | rows are grouped by this column; one GM per variant |
| `datetime` | timestamp (e.g. `2024-01-01 00:00:00`, ISO 8601 with offset also works) |
| `scenario_variable_name` | ignored |
| `value` | load per household in kW (a peak above 20 is taken as W and converted) |

Each variant must have each timestamp only once. Hourly, 30-minute and 15-minute data are
supported, and a full year is expected so that every month and weekday/weekend is covered.

## Model assumptions

The profile of a variant is taken as the load at **infinite simultaneity**, i.e. the diversified
average per household. At the profile peak $P_{\text{peak}}$:

- simultaneity $g_\infty = 0.7$, so one household's maximum is $P_{\max} = P_{\text{peak}} / 0.7$,
- activation probability $p(\text{on}) = 1$, so every household is on at the peak,
- $\mu = 0.7 \cdot P_{\max}$ and $\sigma = (1 - \mu / P_{\max}) / z_{0.99} \cdot P_{\max}$, where
  $z_{0.99} \approx 2.326$ is the standard-normal 99th percentile, so one household reaches
  $P_{\max}$ at its 99th percentile.

At other times $p(\text{on}, t) = P(t) / P_{\text{peak}}$, split into month and time-of-day factors
(weekday and weekend). This is the repository's standard fit (`fit_gm_from_year_profile` with
`simultaneity=0.7`, `max_p_on=1.0`); see the main [README](../README.md) for the theory.

## Usage

```bash
python profile_variants/generate_variant_gms.py path/to/variants.csv
```

Options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--output-dir` | `profile_variants/output` | where all outputs go |
| `--week YYYY-MM-DD` | week of the winter peak | any day of the week to plot (Monday to Sunday) |
| `--timezone` | none | IANA zone for timestamps with UTC offset, e.g. `Europe/Berlin` |
| `--no-simulate` | off | only fit and save the configs, skip the Monte Carlo run |
| `--runs` / `--seed` | 1000 / 42 | Monte Carlo runs per connection count and seed |

Without `--week`, the script sums the load of all variants per timestamp, finds the highest of
these sums in December, January or February, and plots the week (Monday to Sunday) that contains
it.

## Output

In `--output-dir`, with variant names made file-safe:

| File | Content |
| --- | --- |
| `winter_week_<monday>.png` | all variants over the winter week: load in kW (top) and load relative to each variant's annual peak, i.e. $p(\text{on}, t)$ (bottom) |
| `summary.csv` | one row per variant: unit, resolution, annual energy, $P_{\text{peak}}$, $P_{\max}$, $\mu$, $\sigma$, mean active load, critical point |
| `gm_variants.xlsx` | all GMs in one sheet, one row per variant, in the layout of `grid-gmm --save-xlsx`: `Name` is the variant name, `Average[1]` and `Deviation[1]` are $\mu$ and $\sigma$ in percent of $P_{\max}$, `Workday`/`Weekend`/`Month[1,*]` are the factors. The layout has no $P_{\max}$ column; take it from `summary.csv` |
| `configs/<variant>.json` | GM config, loadable with `grid-gmm --config` |
| `profiles/<variant>.csv` | the variant as a `timestamp, consumption_kw` profile |
| `results/<variant>.{csv,meta.json,png}` | Monte Carlo percentiles per connection count at the critical point |
