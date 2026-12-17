# Replace GMs per connection

`replace_gms.py` replaces the GMs of connections in a `.gnf` network file. It matches connections by
name and writes a new network file; the rest of the network is not changed.

```bash
python replace_gms/replace_gms.py NETWORK.gnf REPLACEMENTS.json [--output NEW.gnf]
```

Try it on the synthetic example:

```bash
python replace_gms/replace_gms.py subnetwork_power/examples/example_network.gnf replace_gms/examples/example_replacements.json
```

The new file goes to `--output`, by default `replace_gms/output/<network name>_replaced.gnf`
(git-ignored). The input file is never overwritten.

## The JSON file

Every key is the name of a connection: the `Name:'…'` of a connection in the `[HOME]` section. Its
value is the complete new list of GMs of that connection:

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

- `name`: the name of a GM type in the `[GM TYPE]` section of the network file. Case and spaces
  around it are ignored. It gives the GM type number, and the `Cos` of the connection is the type's
  `CosPhi`.
- `pmax`: peak power of a device in **kW**. The file stores it as `P` in MW.
  - A GM with one distribution in the network file is a device and needs `pmax`.
  - A GM with more than one distribution is a base load. Its power is in the GM itself, so it has no
    `pmax`.
  - A GM type that is only named in the network file (its definition is elsewhere, such as in an
    xlsx file) is not checked.
- A GM can also be written as `[name, pmax]`, `[name]` or just `"name"`.
- An empty list removes all GMs of the connection.

## What changes

- Every connection whose name is in the JSON file gets exactly the listed GMs, in that order. They
  replace its old `#GM` lines at the same place. A connection without GMs gets them right after its
  `#General` line.
- If several connections have the same name, all of them are changed; the console says so.
- Names that match no connection are listed in the console; the rest is still written.
- All other lines stay byte for byte the same, including the line endings and the text encoding.
- The script writes nothing if a GM name is not in the network, a device has no `pmax`, a base load
  has one, or the JSON file is malformed or has a name twice.

The new file can be used directly with `subnetwork_power/simultaneous_power.py`.

## Files

| Path | Contents |
| --- | --- |
| `replace_gms.py` | The script. It uses the `.gnf` parser of `subnetwork_power/simultaneous_power.py`. |
| `examples/example_replacements.json` | Replacements for the synthetic example network in `subnetwork_power/examples/`. |
| `tests/` | Tests: `pytest replace_gms/tests`. |

Real network files (`*.gnf`) and the `output/` folder are git-ignored.
