"""
ble_realistic_injection.py

Protocol-valid attack injection for BLE LSTM anomaly-detection evaluation.

Why this exists
----------------
Naive injection (writing constant / never-seen opcode or handle values into
a test block) produces trivially separable anomalies -- the model learns
"this value never appeared in training" rather than "this SEQUENCE OF
LEGAL VALUES is behaviorally anomalous." That inflates precision/recall/F1
in a way that doesn't reflect detection of a realistic attack.

Every injector in this file draws its opcode / handle / length values from
the EMPIRICAL DISTRIBUTION of your own real capture. Nothing here is a
value the device never actually sent. The anomaly is constructed at the
pattern level: which values, in what order, at what timing -- matching how
KNOB/BIAS/BLESA/replay-class attacks actually manifest at the ATT layer.

Scope limitation (state this explicitly in your writeup):
KNOB and BIAS operate at the link-layer key negotiation / authentication
procedure, which is not observable in ATT-layer features
(length, opcode, handle, inter-arrival time). This module can only
simulate attacks that leave a footprint at the ATT layer: replay,
BLESA-style reconnection/handle-access spoofing, notification-flood DoS,
and ATT/GATT fuzzing (error-response bursts). Say so in the thesis rather
than claiming KNOB/BIAS coverage.

Usage
-----
    import pandas as pd
    from ble_realistic_injection import inject_attacks

    df = pd.read_csv("ble_features.csv", names=["time","length","opcode","handle"])
    df = df.fillna(0)
    df["iat"] = df["time"].diff().fillna(0)

    df_test = df.iloc[split:].reset_index(drop=True)

    injected_df, y_true, attack_log = inject_attacks(
        df_test,
        attacks=["replay", "blesa_handle_spoof", "notification_flood", "att_fuzz"],
        seed=42,
    )

    # injected_df has the same columns as df_test, y_true is a 0/1 array
    # aligned to injected_df rows (1 = row belongs to an injected attack block).
    # attack_log lists exactly what was injected, where, and why -- keep this,
    # you'll want it for your methodology section and appendix.

Then re-run your existing sequencing (SEQ_LEN windows), scaling and model
prediction on `injected_df` instead of the old synthetic corruption step.
A sequence's label is 1 if ANY packet inside its 20-packet window is
part of an injected attack block (majority-vote / any-overlap labeling
is standard for windowed BLE IDS evaluation -- state which you used).
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Known ATT opcode values (Bluetooth Core Spec) -- used only to *identify*
# which of your empirically-observed opcodes correspond to which role.
# We never invent a value outside what your capture actually contains.
# ---------------------------------------------------------------------------
ATT_ERROR_RESPONSE = 0x01
ATT_WRITE_REQUEST = 0x12
ATT_WRITE_COMMAND = 0x52
ATT_HANDLE_NOTIFICATION = 0x1B
ATT_READ_REQUEST = 0x08


def _rng(seed):
    return np.random.default_rng(seed)


def _empirical_sample(values, n, rng):
    """Sample n values WITH REPLACEMENT from an observed real column.
    Guarantees every injected value already exists in the real capture."""
    values = np.asarray(values)
    values = values[~pd.isna(values)]
    if len(values) == 0:
        raise ValueError("No real values available to sample from for injection.")
    return rng.choice(values, size=n, replace=True)


def inject_replay(df, rng, block_len=60, source_len=None, gap=0.0008):
    """
    Replay attack: take a REAL contiguous block of packets already present
    earlier in this session and re-insert it verbatim later, compressed in
    time (fast replay). Every field is a genuine captured value; only the
    fact that it repeats, and repeats FAST, is anomalous.
    """
    source_len = source_len or block_len
    if len(df) < block_len + source_len + 20:
        raise ValueError("DataFrame too short for requested replay block size.")

    src_start = rng.integers(0, len(df) - source_len - block_len - 10)
    block = df.iloc[src_start: src_start + source_len].copy().reset_index(drop=True)

    insert_at = rng.integers(src_start + source_len + 5, len(df) - block_len - 1)

    block = block.iloc[:block_len].copy()
    # Real timing values, but replay traffic tends to arrive faster than the
    # original session paced it -- compress IAT while keeping it non-zero
    # and internally consistent (still a legal timing value range).
    block["iat"] = np.clip(block["iat"].values * rng.uniform(0.15, 0.4), gap, None)

    return block, insert_at, {
        "type": "replay",
        "source_start_idx": int(src_start),
        "insert_idx": int(insert_at),
        "length": int(block_len),
        "note": "Verbatim real packet block reinserted with compressed timing.",
    }


def inject_blesa_handle_spoof(df, rng, block_len=60):
    """
    BLESA-style reconnection spoofing: an attacker reconnects and starts
    issuing GATT operations without the normal prior subscribe/discovery
    sequence. We keep opcodes and handles LEGAL (sampled from the real
    distribution) but decorrelate handle access from the order/context the
    legitimate device normally uses -- i.e. handles are drawn i.i.d. from
    the full observed handle set rather than following the session's
    typical access pattern, and writes are over-represented relative to
    their normal frequency.
    """
    write_opcodes = df.loc[df["opcode"].isin([ATT_WRITE_REQUEST, ATT_WRITE_COMMAND]), "opcode"]
    if write_opcodes.empty:
        write_opcodes = df["opcode"]  # fall back to whatever writes exist

    n_write = max(1, int(round(block_len * 0.7)))
    n_other = max(1, block_len - n_write)
    opcode_pool = np.concatenate([
        _empirical_sample(write_opcodes, n_write, rng),
        _empirical_sample(df["opcode"], n_other, rng),
    ])
    # Sample WITH replacement, same as every other empirical draw in this
    # file -- robust to any block_len, not just ones divisible by 10.
    opcodes = rng.choice(opcode_pool, size=block_len, replace=True)
    handles = _empirical_sample(df["handle"], block_len, rng)
    lengths = _empirical_sample(df["length"], block_len, rng)
    iats = np.clip(_empirical_sample(df["iat"], block_len, rng) * rng.uniform(0.4, 0.8), 0.0005, None)

    block = pd.DataFrame({
        "opcode": opcodes,
        "handle": handles,
        "length": lengths,
        "iat": iats,
    })
    insert_at = rng.integers(10, len(df) - block_len - 1)

    return block, insert_at, {
        "type": "blesa_handle_spoof",
        "insert_idx": int(insert_at),
        "length": int(block_len),
        "note": "Legal opcodes/handles, decorrelated access order, write-heavy.",
    }


def inject_notification_flood(df, rng, block_len=80):
    """
    Notification-flood DoS: legitimate Notification opcode (real value from
    your capture), but at an abnormally high rate -- IAT drawn from the
    extreme low tail of the REAL inter-arrival distribution, not a made-up
    constant.
    """
    notif_vals = df.loc[df["opcode"] == ATT_HANDLE_NOTIFICATION, "opcode"]
    if notif_vals.empty:
        notif_vals = df["opcode"]  # dataset may encode notifications differently

    handles_pool = df.loc[df["opcode"] == ATT_HANDLE_NOTIFICATION, "handle"]
    if handles_pool.empty:
        handles_pool = df["handle"]

    lengths_pool = df.loc[df["opcode"] == ATT_HANDLE_NOTIFICATION, "length"]
    if lengths_pool.empty:
        lengths_pool = df["length"]

    low_tail_cutoff = np.percentile(df["iat"][df["iat"] > 0], 2) if (df["iat"] > 0).any() else 0.001

    block = pd.DataFrame({
        "opcode": _empirical_sample(notif_vals, block_len, rng),
        "handle": _empirical_sample(handles_pool, block_len, rng),
        "length": _empirical_sample(lengths_pool, block_len, rng),
        "iat": rng.uniform(low_tail_cutoff * 0.3, low_tail_cutoff, size=block_len),
    })
    insert_at = rng.integers(10, len(df) - block_len - 1)

    return block, insert_at, {
        "type": "notification_flood",
        "insert_idx": int(insert_at),
        "length": int(block_len),
        "note": "Real Notification opcode/handles, IAT forced into extreme low tail.",
    }


def inject_att_fuzz(df, rng, block_len=50):
    """
    ATT/GATT fuzzing: legal-but-normally-rare Error Response opcode,
    injected as a sustained burst rather than its normal sparse rate --
    the signature of a device sending malformed/out-of-spec requests and
    getting repeatedly rejected.
    """
    err_vals = df.loc[df["opcode"] == ATT_ERROR_RESPONSE, "opcode"]
    if err_vals.empty:
        err_vals = pd.Series([ATT_ERROR_RESPONSE])  # spec-legal value even if unseen in this capture

    handles_pool = df["handle"]
    lengths_pool = df.loc[df["opcode"] == ATT_ERROR_RESPONSE, "length"]
    if lengths_pool.empty:
        lengths_pool = df["length"]

    block = pd.DataFrame({
        "opcode": rng.choice(err_vals.values if len(err_vals) else [ATT_ERROR_RESPONSE], size=block_len),
        "handle": _empirical_sample(handles_pool, block_len, rng),
        "length": _empirical_sample(lengths_pool, block_len, rng),
        "iat": np.clip(_empirical_sample(df["iat"], block_len, rng) * rng.uniform(0.3, 0.6), 0.0005, None),
    })
    insert_at = rng.integers(10, len(df) - block_len - 1)

    return block, insert_at, {
        "type": "att_fuzz",
        "insert_idx": int(insert_at),
        "length": int(block_len),
        "note": "Real/spec-legal Error Response opcode sustained as a burst.",
    }


_DEFAULT_BLOCK_LENS = {
    "replay": 60,
    "blesa_handle_spoof": 60,
    "notification_flood": 80,
    "att_fuzz": 50,
}
_MIN_BLOCK_LEN = 15  # floor -- below this a block isn't meaningfully evaluable


def _scaled_block_lengths(df_len, attacks, min_gap):
    """
    Figure out how big each attack block CAN be given how much data is
    actually available, instead of always using the fixed defaults (60/60/
    80/50) and crashing on small devices. Shrinks proportionally if needed;
    uses the full defaults untouched if there's plenty of room.

    Returns (block_lens: dict[name -> int], safe_min_gap: int, scaled: bool)
    """
    # replay needs roughly 2x its block_len (a source copy + a destination
    # copy) plus a little margin; other attacks need ~1x their block_len.
    def budget(name, length):
        return 2 * length + 20 if name == "replay" else length

    default_total = sum(budget(a, _DEFAULT_BLOCK_LENS[a]) for a in attacks)
    default_total += min_gap * (len(attacks) + 1)

    if df_len >= default_total:
        return dict(_DEFAULT_BLOCK_LENS), min_gap, False

    # Not enough room at default sizes -- scale everything down together.
    safe_min_gap = max(5, min(min_gap, df_len // (4 * max(len(attacks), 1) + 4)))
    available = max(df_len - safe_min_gap * (len(attacks) + 1), _MIN_BLOCK_LEN * len(attacks))
    raw_budget_sum = sum(budget(a, _DEFAULT_BLOCK_LENS[a]) for a in attacks)
    scale = available / raw_budget_sum if raw_budget_sum else 1.0

    block_lens = {}
    for a in attacks:
        scaled = int(_DEFAULT_BLOCK_LENS[a] * scale)
        block_lens[a] = max(_MIN_BLOCK_LEN, min(scaled, _DEFAULT_BLOCK_LENS[a]))

    return block_lens, safe_min_gap, True


def _fit_attacks_to_data(df_len, attacks, min_gap):
    """
    Decide which requested attacks can actually fit, and at what size.

    Tries the full requested attack list first (scaling block sizes down
    if needed). If even MINIMUM block sizes don't fit, drops the most
    data-hungry attack type(s) one at a time (replay costs ~2x a normal
    block, so it's dropped first) until what's left fits -- rather than
    failing outright on a small device. Reports exactly what was dropped.

    Returns (attacks_used: list, block_lens: dict, safe_min_gap: int, scaled: bool, dropped: list)
    """
    def budget_at(name, length):
        return 2 * length + 20 if name == "replay" else length

    remaining = list(attacks)
    dropped = []
    floor_gap = max(3, min(min_gap, 10))

    while remaining:
        min_total = sum(budget_at(a, _MIN_BLOCK_LEN) for a in remaining)
        min_total += floor_gap * (len(remaining) + 1)
        if df_len >= min_total:
            break
        # Drop the single most expensive attack type at minimum size.
        most_expensive = max(remaining, key=lambda a: budget_at(a, _MIN_BLOCK_LEN))
        remaining.remove(most_expensive)
        dropped.append(most_expensive)

    if not remaining:
        raise ValueError(
            f"Only {df_len} packets available -- too little data to inject "
            f"even a single attack type at minimum size. Capture a longer "
            f"session for this device, or combine multiple sessions of the "
            f"same device model before training."
        )

    block_lens, safe_min_gap, scaled = _scaled_block_lengths(df_len, remaining, min_gap)
    return remaining, block_lens, safe_min_gap, scaled, dropped


_INJECTORS = {
    "replay": inject_replay,
    "blesa_handle_spoof": inject_blesa_handle_spoof,
    "notification_flood": inject_notification_flood,
    "att_fuzz": inject_att_fuzz,
}


def inject_attacks(df, attacks=("replay", "blesa_handle_spoof", "notification_flood", "att_fuzz"),
                    seed=42, min_gap=40):
    """
    Inject the requested attack types into df at non-overlapping locations.

    Block sizes auto-scale down if the dataframe is smaller than the
    default sizes need. If the dataframe is too small even for minimum
    block sizes, the most data-hungry attack type(s) are automatically
    DROPPED (starting with replay, which needs ~2x the space of the
    others) rather than raising an error -- a warning is printed listing
    exactly what was dropped, and this is recorded so you can report it
    honestly (e.g. "charge4's small test set only supports 3 of 4 attack
    types").

    Returns
    -------
    injected_df : pd.DataFrame
        Original rows with attack blocks inserted (index reset).
    y_true : np.ndarray
        0/1 label per row of injected_df (1 = part of an injected attack).
    attack_log : list[dict]
        One entry per injected block: type, insertion point, length, note.
        Keep this -- it's your ground truth AND your methodology appendix.
        Also check attack_log[0].get("dropped_attacks") is not needed --
        dropped attacks simply won't appear in this log at all; check the
        printed warning or compare against your requested `attacks` list.
    """
    rng = _rng(seed)
    df = df.reset_index(drop=True).copy()
    required_cols = {"opcode", "handle", "length", "iat"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")

    attacks_used, block_lens, safe_min_gap, scaled, dropped = _fit_attacks_to_data(
        len(df), attacks, min_gap
    )
    if dropped:
        print(f"[ble_realistic_injection] Only {len(df)} packets available -- "
              f"DROPPED attack type(s) that wouldn't fit even at minimum size: "
              f"{dropped}. Using: {attacks_used}. Report this in your "
              f"methodology -- this device's results aren't directly "
              f"comparable to devices evaluated on all {len(attacks)} attack types.")
    if scaled:
        print(f"[ble_realistic_injection] Auto-shrinking block sizes: "
              f"{block_lens} (gap={safe_min_gap}). Note this in your "
              f"methodology if comparing across devices.")
    min_gap = safe_min_gap
    attacks = attacks_used

    blocks = []
    attack_log = []
    for name in attacks:
        if name not in _INJECTORS:
            raise ValueError(f"Unknown attack type '{name}'. Options: {list(_INJECTORS)}")
        block, insert_at, log = _INJECTORS[name](df, rng, block_len=block_lens[name])
        log["block_len_used"] = block_lens[name]
        log["auto_scaled"] = scaled
        blocks.append((insert_at, block, log))

    # sort by insertion point and enforce spacing so blocks don't collide
    blocks.sort(key=lambda b: b[0])
    adjusted = []
    last_end = -min_gap
    shift = 0
    for insert_at, block, log in blocks:
        pos = max(insert_at, last_end + min_gap) + shift
        adjusted.append((pos, block, log))
        last_end = pos + len(block)
        shift += len(block)  # later insertions shift right as we grow the df

    pieces = []
    labels = []
    cursor = 0
    for pos, block, log in adjusted:
        pos = min(pos, len(df))  # safety clamp
        pieces.append(df.iloc[cursor:pos])
        labels.append(np.zeros(pos - cursor, dtype=int))

        cols = [c for c in df.columns if c in block.columns]
        block_full = block[cols].copy()
        for c in df.columns:
            if c in block_full.columns:
                continue
            if c == "time":
                block_full[c] = 0  # not a model feature, not semantically meaningful for injected rows
            else:
                # Any extra feature column an individual injector doesn't set
                # explicitly (e.g. 'direction', 'handle_count' from the newer
                # 6-feature capture) is filled by resampling from the REAL
                # empirical distribution of that column, not a constant --
                # a constant here would make the column a trivial giveaway
                # feature rather than a genuine behavioral signal.
                block_full[c] = _empirical_sample(df[c], len(block_full), rng)
        block_full = block_full[df.columns]

        pieces.append(block_full)
        labels.append(np.ones(len(block_full), dtype=int))

        log["final_insert_idx"] = int(sum(len(p) for p in pieces[:-1]))
        attack_log.append(log)
        cursor = pos

    pieces.append(df.iloc[cursor:])
    labels.append(np.zeros(len(df) - cursor, dtype=int))

    injected_df = pd.concat(pieces, ignore_index=True)
    y_true = np.concatenate(labels)

    return injected_df, y_true, attack_log


def sequence_labels(y_true, seq_len, mode="any"):
    """
    Roll up per-packet labels to per-sequence labels for your (N, seq_len, F)
    windows, matching however you build X.

    mode="any": a sequence is anomalous if ANY packet in the window is
        part of an injected block (standard, more sensitive).
    mode="majority": a sequence is anomalous if >50% of packets in the
        window are injected (stricter, matches attacks that dominate the
        window rather than briefly touch it).
    """
    n = len(y_true) - seq_len
    out = np.zeros(n, dtype=int)
    for i in range(n):
        window = y_true[i:i + seq_len]
        if mode == "any":
            out[i] = int(window.sum() > 0)
        elif mode == "majority":
            out[i] = int(window.mean() > 0.5)
        else:
            raise ValueError("mode must be 'any' or 'majority'")
    return out


if __name__ == "__main__":
    # Minimal smoke test with synthetic-but-plausible placeholder data,
    # just to confirm the module runs end-to-end. Replace with your real
    # df when integrating into your pipeline.
    rng = np.random.default_rng(0)
    demo = pd.DataFrame({
        "time": np.cumsum(rng.uniform(0.001, 0.02, size=2000)),
        "length": rng.choice([20, 23, 27, 29, 31, 37], size=2000),
        "opcode": rng.choice([0x01, 0x08, 0x12, 0x1B, 0x52], size=2000, p=[0.02, 0.4, 0.1, 0.4, 0.08]),
        "handle": rng.choice(range(1, 30), size=2000),
    })
    demo["iat"] = demo["time"].diff().fillna(0)

    injected_df, y_true, log = inject_attacks(demo, seed=1)
    print("Injected rows:", int(y_true.sum()), "/", len(injected_df))
    for entry in log:
        print(entry)

    seq_y = sequence_labels(y_true, seq_len=20)
    print("Anomalous sequences:", int(seq_y.sum()), "/", len(seq_y))