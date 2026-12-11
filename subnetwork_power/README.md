# Simultaneous power per subnetwork

`simultaneous_power.py` reads a `.gnf` network file, splits it into subnetworks and computes the
simultaneous active power of every subnetwork from the GMs of its connections. Phases, currents,
cos φ and voltage drops are ignored.

```bash
python subnetwork_power/simultaneous_power.py NETWORK.gnf \
    --gm-xlsx gms_a.xlsx gms_b.xlsx [--percentile 99] [--output STEM] \
    [--plot-time "2026-01-14 18:00"]
```

Try it on the synthetic example:

```bash
python subnetwork_power/simultaneous_power.py subnetwork_power/examples/example_network.gnf --gm-xlsx subnetwork_power/examples/example_gms_household.xlsx subnetwork_power/examples/example_gms_ev_solar.xlsx --plot-time "2026-07-04 13:00"
```

## Options

| Option | Meaning |
| --- | --- |
| `--gm-xlsx A.xlsx [B.xlsx ...]` | xlsx files with GM definitions. Can be given more than once. |
| `--percentile P` | Percentile of the total load, default 99. The feed-in uses `100 - P`. |
| `--output STEM` | Writes `STEM.csv` and `STEM_by_gm.csv`. Default: `subnetwork_power/output/<gnf name>` (git-ignored). |
| `--no-gnf-gms` | Ignores the GM definitions in the `.gnf` file, so every GM must come from the xlsx files. |
| `--skip-missing` | Leaves out GMs that have no definition. Without it, the script stops and lists them. |
| `--plot-time "YYYY-MM-DD HH:MM"` | Also plots all GMs (type and P) of the network overlaid for one connection at this time stamp. |
| `--plot-file PNG` | Plot file. Default: `STEM_gms_<time stamp>.png`. |
| `--plot-show` | Also opens the plot in an interactive window: zoom and pan with the toolbar, click a legend entry to hide or show a GM. The script finishes when you close the window. |

## Outputs

- **`STEM.csv`**, one row per subnetwork: position of its source, number of nodes, sources and
  connections, the simultaneous power `pP_kw`, the power per connection, the mean load at that
  moment, and the time of the peak (month, workday/weekend, quarter hour). It also has the largest
  feed-in (`p(100-P)_kw`, negative) and its time.
- **`STEM_by_gm.csv`**: per subnetwork and GM (type and P), the number of connections, the mean load
  at the peak time, and where the definition came from.
- **Plot**: all GMs (type and P) of the network overlaid in one plot for one connection, at the
  given time stamp. Power is on the x axis and the chance per power bin on the y axis. All GMs share
  the same bins, so the lines can be compared directly. Each line includes P(on) at that moment: the
  area under it is the chance that the GM is on, and P(on) of each component is in the legend. The
  chance that a GM is completely off (0 kW, or the trend value) is marked with a triangle on top of
  the plot. The y axis is scaled to the lines, so these large off-chances do not flatten them.

## Subnetworks

Nodes connected by closed links or cables form one subnetwork. Transformers separate subnetworks,
and so does a branch that is open on one side (L1, L2 and L3 all off). Subnetworks are sorted by
sheet and then by the position of their source, top to bottom and left to right. An island with
connections but no source is reported with `sources = 0`.

Each subnetwork is named after the `Name:'…'` of its source. If the source has no name, it uses the
name of the node the source is on, and otherwise the name of any named node in the subnetwork.
Several names are joined with " / ". A subnetwork without any name is called S1, S2, … after its
place in the order, and a name used twice gets " (2)".

## GM definitions

The `[GM TYPE]` section of the `.gnf` file gives every GM type number a name and usually also its
definition. xlsx files can add definitions or replace them. Names are matched case-insensitively,
an xlsx definition replaces a `.gnf` definition with the same name, and a later xlsx file replaces
an earlier one. The console output lists where each definition came from.

The xlsx layout is the one written by `grid-gmm --save-xlsx`: a header row followed by one row per
GM. The script reads every sheet that has a `Name` column. Columns:

`Name`, `Correlation`, `Average[s]`, `Deviation[s]`, `Workday[s,i]`, `Weekend[s,i]`, `Month[s,m]`
(s = 1..4 components, i = 1..96 quarter hours, m = 1..12), and optionally `TrendWorkday[i]`,
`TrendWeekend[i]`, `TrendMonth[m]`. A component with an empty `Average[s]` is not used, and empty
factor cells count as 0. Other columns (`Cos`, `Indicator`, …) are ignored.

## Model

For one connection with a GM at time step (day type d, month m, quarter hour t):

- component k is on with probability `f = clip(day_k[d,t] · month_k[m], 0, 1)` and then draws
  `N(μ_k, σ_k²)`. The mean is `f μ` and the variance is `f σ² + f (1 − f) μ²`. The components are
  independent.
- the trend `trend_day[d,t] · trend_month[m]` is added as a fixed load.
- **Units:** `P` on a connection is in MW in the `.gnf` file. `Average`, `Deviation` and the trend are
  in % of `P`. A GM without `P` (such as a standard household load) has them in kW.

Connections with the same GM type have that type's correlation ρ:
`Var = (1 − ρ) Σ vᵢ + ρ (Σ √vᵢ)²`. With ρ = 0 the connections are independent; with ρ = 1 they all
draw the same value, as with solar panels under one sky. Different GM types are independent. The total is
treated as normal. The simultaneous power is `max over all 2 × 12 × 96 time steps of (mean + z_P · σ)`,
and the feed-in is `min of (mean − z_P · σ)`.

## Files

- `simultaneous_power.py`: the command-line script (reads `.gnf`, reads xlsx, finds subnetworks,
  does the calculation).
- `plot_gms.py`: the plot of all GMs overlaid.
- `make_examples.py`: writes the synthetic files in `examples/`. All names and numbers in them are
  made up.
- `tests/`: run with `pytest subnetwork_power/tests`.

`.gnf` files (except the example) and `output/` are git-ignored, so real networks and results stay
local.
