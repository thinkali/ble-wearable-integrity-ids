"""
load_ble_features.py

Loads the tshark-extracted BLE CSV (time, length, opcode, handle, direction)
and produces a clean feature dataframe, handling two real quirks found in
this capture:

1. `handle` can contain MULTIPLE comma-separated values when a single ATT
   PDU bundles several attributes (Read By Type Response, Find By Type
   Value Response, etc). We keep the first handle (the primary one) and
   add `handle_count` as a separate feature -- how many handles were
   bundled is itself informative (bulk discovery vs single notification).

2. `direction` is a boolean string ("True"/"False") from nordic_ble.direction.
   Verified against ATT opcode semantics (some opcodes are structurally
   one-directional by spec):
       True  -> client -> server  (phone -> watch)
       False -> server -> client  (watch -> phone)
   Encoded numerically as +1 / -1 to match the convention used elsewhere
   in the pipeline.
"""

import pandas as pd
import numpy as np


def _first_handle(cell):
    if pd.isna(cell):
        return np.nan
    s = str(cell)
    first = s.split(",")[0].strip()
    if first == "":
        return np.nan
    try:
        return int(first, 16) if first.lower().startswith("0x") else int(first)
    except ValueError:
        return np.nan


def _handle_count(cell):
    if pd.isna(cell) or str(cell).strip() == "":
        return 0
    return len(str(cell).split(","))


def _opcode_to_int(cell):
    if pd.isna(cell):
        return np.nan
    s = str(cell).strip()
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return np.nan


def load_ble_csv(path, sep="\t"):
    df = pd.read_csv(
        path, sep=sep, names=["time", "length", "opcode", "handle", "direction"],
        dtype=str,
    )

    df["time"] = df["time"].astype(float)
    df["length"] = df["length"].astype(float)
    df["opcode"] = df["opcode"].apply(_opcode_to_int)

    df["handle_count"] = df["handle"].apply(_handle_count)
    df["handle"] = df["handle"].apply(_first_handle)

    # direction: True -> client->server (+1), False -> server->client (-1)
    df["direction"] = df["direction"].map({"True": 1, "False": -1})

    # fill missing opcode/handle (rare, non-ATT or malformed rows) with 0
    df["opcode"] = df["opcode"].fillna(0)
    df["handle"] = df["handle"].fillna(0)
    df["direction"] = df["direction"].fillna(0)  # unknown direction -> neutral

    df["iat"] = df["time"].diff().fillna(0)

    return df[["time", "length", "opcode", "handle", "handle_count", "direction", "iat"]]


def load_multiple_ble_csv(paths, sep="\t"):
    """
    Load several capture sessions (different device pairs, different days,
    whatever) and return them as a LIST of separate dataframes -- one per
    file, each with its own correctly-computed `iat`.

    Deliberately does NOT concatenate them into one dataframe here.
    Concatenating raw rows before computing `iat` would create a nonsense
    giant time-gap at every file boundary. Keep them as a list; the
    training script splits each session individually (train/val/test)
    and only concatenates the SPLIT PARTS afterward, so no session's
    ending ever gets treated as if it flows into another session's start.
    """
    return [load_ble_csv(p, sep=sep) for p in paths]


if __name__ == "__main__":
    df = load_ble_csv("/mnt/user-data/uploads/charge6_capture1.csv")
    print(df.head(10))
    print("\nShape:", df.shape)
    print("\nDirection distribution:\n", df["direction"].value_counts())
    print("\nhandle_count distribution:\n", df["handle_count"].value_counts().head())
    print("\nAny remaining NaN?\n", df.isna().sum())
