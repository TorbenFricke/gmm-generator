# Simultaneous power per subnetwork

`simultaneous_power.py` reads a `.gnf` network file, splits it into subnetworks and computes the
simultaneous active power of every subnetwork from the GMs of its connections. Phases, currents,
cos φ and voltage drops are ignored. `replace_gms.py` replaces the GMs of connections by name; see
[Replacing GMs per connection](#replacing-gms-per-connection).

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
| `--no-generation` | Leaves out every GM with a negative load impact (a component with a negative average, or a negative trend), such as solar panels. They are listed in the console. |
| `--runs N` | Monte Carlo runs per simulated time step, default 20000. |
| `--seed S` | Random seed, default 42 (the engine's default). |
| `--candidates K` | Time steps per subnetwork that are simulated, default 10 (see [Model](#model)). |
| `--output STEM` | Writes `STEM.csv` and `STEM_by_gm.csv`. Default: `subnetwork_power/output/<gnf name>` (git-ignored). |
| `--no-gnf-gms` | Ignores the GM definitions in the `.gnf` file, so every GM must come from the xlsx files. |
| `--skip-missing` | Leaves out GMs that have no definition. Without it, the script stops and lists them. |
| `--time "YYYY-MM-DD HH:MM"` | Calculates all subnetworks at this moment instead of at their own peak. Saturday and Sunday count as weekend days, the time is rounded down to the quarter hour and the year is ignored. The output columns stay the same; the peak and feed-in times are then this moment. |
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
  the same bins, so the lines can be compared directly. The line of a device includes P(on) at that
  moment (in the legend): the area under it is the chance that the device is on. The area under a
  base load is 1, and the legend gives the weight of each of its distributions. The
  chance that a device is completely off (0 kW, or the trend value) is marked with a triangle on top of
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
`TrendWeekend[i]`, `TrendMonth[m]`. A set whose `Average[s]` is empty, or that has only zeros, is not used.
Otherwise the script stops with an error if one of its columns is missing from the file, if
`Deviation[s]` is empty, or if all its day or month factors are empty. A single empty factor cell
counts as 0. Other columns (`Cos`, `Indicator`, …) are ignored.

## Model

There are two kinds of GM, told apart by the number of distributions (μ and σ) in the definition. A
GM with one is a **device**; a GM with more than one (up to four) is a **base load**. The console
output lists the kind of every GM. Both are evaluated per time step (day type d, month m, quarter hour t).

**Base load** (for example a household without its large devices): a mixture of up to four normal
distributions, for example standby, normal and peak use.

- A connection is in exactly one distribution at a time, so it always has a load and is never "off".
- The weight of distribution k is `day_k[d,t] · month_k[m]`, divided by the sum over all
  distributions so that the weights add up to 1. The factors in the file do not have to.
- Each distribution is `N(μ_k, σ_k²)` in kW, truncated to `[0, ∞)` and rescaled separately, so the
  weights stay as given.
- Connections are independent; a correlation on a base load is ignored.
- The power is in the GM itself. A `P` on the connection is ignored, with a warning.

**Device**: the same model as the rest of the engine (`grid_gmm`). It needs a `P` on every connection;
the script stops if one is missing.

- the device is on with probability `p(on) = clip(day[d,t] · month[m], 0, 1)`, and then draws
  its load from `N(μ, σ²)` truncated to `[0, P]`. This is the engine's load model
  (`grid_gmm.model.GaussianComponent`), so a load is never negative and never above `P`.
  - A device with a negative average is generation (solar panels, around their trend). The
    engine has no generation model, so it is not truncated. Use `--no-generation` to leave such
    GMs out.
- the trend `trend_day[d,t] · trend_month[m]` is added as a fixed load.
- **Units:** `P` on a connection is in MW in the `.gnf` file. `Average`, `Deviation` and the trend are
  in % of `P`. For a base load they are in kW.

The total of a subnetwork is simulated with Monte Carlo, as in the engine's `MonteCarloEngine`: per
device type, the number of connections that are on is `Binomial(count, p(on))`; per base load,
the connections are divided over its distributions with a multinomial draw. Each of them draws its
load. The simultaneous power is the `P`th percentile of the simulated totals, and the feed-in is
the `(100 − P)`th percentile.

Devices with the same GM type have that type's correlation ρ. With ρ = 0 they are independent,
as in the engine. With ρ = 1 they are all on together and draw the same quantile of their load, as
with solar panels under one sky. In between, a Gaussian copula with correlation ρ is used. Different
GM types are independent.

Simulating all 2 × 12 × 96 time steps would be slow. The script first ranks the time steps with a
normal approximation (truncated means and variances, total treated as normal) and simulates only
the `--candidates` highest ones (the lowest ones for the feed-in). The peak is the highest simulated
percentile. On the networks tested, 40 candidates gave the same peaks and peak times as 10.

## Replacing GMs per connection

`replace_gms.py` replaces the GMs of connections in a `.gnf` network file. It matches connections by
name and writes a new network file; the rest of the network is not changed.

```bash
python subnetwork_power/replace_gms.py NETWORK.gnf REPLACEMENTS.json \
    [--gm-xlsx gms_a.xlsx gms_b.xlsx] [--output NEW.gnf]
```

Try it on the synthetic example:

```bash
python subnetwork_power/replace_gms.py subnetwork_power/examples/example_network.gnf subnetwork_power/examples/example_replacements.json --gm-xlsx subnetwork_power/examples/example_gms_new.xlsx
```

The new file goes to `--output`, by default `subnetwork_power/output/<network name>_replaced.gnf`
(git-ignored). The input file is never overwritten.

### The JSON file

Every key is the name of a connection: the `Name:'…'` of a connection in the `[HOME]` section. Its
value is the complete new list of GMs of that connection.

A name in the network that starts with `$` is hexadecimal, for example `$4B0061007300` for `Kas`.
The script decodes it before matching, so the JSON file uses the readable name. If the bytes contain
a zero byte they are read as UTF-16, as Windows programs write it, otherwise as UTF-8 (or
Windows-1252).
A name that is not valid hexadecimal after the `$` is matched as it is, and so is a JSON key with
the hexadecimal text itself. Giving one connection under both names stops the script.

```json
{
    "Example home 1": [
        {"name": "Example household"},
        {"name": "Example heat pump", "pmax": 3.5}
    ],
    "Example home 4": [["Example household"], ["Example EV charger", 11]],
    "Example home 12": []
}
```

- `name`: the name of a GM type. Case and spaces around it are ignored. The `Cos` of the
  connection is the type's `CosPhi` (1 if not given).
- `pmax`: peak power of a device in **kW**. The file stores it as `P` in MW.
  - A GM with one distribution is a device and needs `pmax`.
  - A GM with more than one distribution is a base load. Its power is in the GM itself, so it has no
    `pmax`.
  - The definition in the xlsx files decides which kind a GM is, else the one in the network file.
    A GM type without any definition is not checked.
- A GM can also be written as `[name, pmax]`, `[name]` or just `"name"`.
- An empty list removes all GMs of the connection.

### GM types that the network does not have yet

A GM that is in the `[GM TYPE]` section of the network keeps its type number and definition there.
Any other GM must be in one of the xlsx files given with `--gm-xlsx` (same layout as for
`simultaneous_power.py`; a later file replaces a GM with the same name). The script then adds it to the
end of the `[GM TYPE]` section:

- It gets the next free type number, in the order the GMs first appear in the JSON file.
- It gets its distributions (`#GM1` to `#GM4`, with their day and month factors), and its trend,
  correlation, `Cos` and `Indicator` if the xlsx file has them.
- The `Indicator` is translated to the value the network file uses (upper or lower case does not
  matter):

  | xlsx | Network file |
  | --- | --- |
  | `Koken`, `Apparaat` | `Device` |
  | `EV` | `EV` |
  | `HP`, `WP` | `HP` |
  | `Belasting` | `Load` |

  `Device`, `Load` and `PV` are kept as they are. Any other indicator stops the script, with
  nothing written.
- Only GMs that a connection in the JSON file uses are added.

The new network file then holds these definitions, so `simultaneous_power.py` needs no xlsx file for
them.

### What changes

- Every connection whose name is in the JSON file gets exactly the listed GMs, in that order. They
  replace its old `#GM` lines at the same place. A connection without GMs gets them right after its
  `#General` line.
- If several connections have the same name, all of them are changed; the console says so.
- Names that match no connection are listed in the console; the rest is still written.
- All other lines stay byte for byte the same, including the line endings and the text encoding.
- New GM types are added to the end of the `[GM TYPE]` section; the types already there do not change.
- The script writes nothing if a GM is neither in the network nor in the xlsx files, a device has no
  `pmax`, a base load has one, an xlsx file is incomplete, or the JSON file is malformed or has a name
  twice.

The new file can be used directly with `subnetwork_power/simultaneous_power.py`.

## Files

- `simultaneous_power.py`: the command-line script (reads `.gnf`, reads xlsx, finds subnetworks,
  does the calculation).
- `plot_gms.py`: the plot of all GMs overlaid.
- `replace_gms.py`: replaces the GMs of connections by name (see
  [Replacing GMs per connection](#replacing-gms-per-connection)).
- `make_examples.py`: writes the synthetic network and xlsx files in `examples/`. All names and
  numbers in them are made up. `examples/example_replacements.json` and `examples/example_gms_new.xlsx`
  (two GMs that are not in the network) belong to `replace_gms.py`.
- `tests/`: run with `pytest subnetwork_power/tests`.

`.gnf` files (except the example) and `output/` are git-ignored, so real networks and results stay
local.
