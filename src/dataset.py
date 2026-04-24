"""
AtBatDataset: converts Statcast pitch data into transformer-ready samples.

Memory-efficient version: encodes all features into numpy arrays during
preprocessing, then indexes into them at __getitem__ time. No per-at-bat
DataFrames are kept in memory.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ── Categorical vocabularies ──────────────────────────────────────────────
# Index 0 is reserved for <UNK> in each vocabulary.

PITCH_TYPES = ["<UNK>", "CH", "CU", "EP", "FA", "FC", "FF", "FO", "FS", "KC", "KN", "SI", "SL", "ST", "SV"]

OUTCOME_MAP = {
    "ball": "ball",
    "blocked_ball": "ball",
    "automatic_ball": "ball",
    "hit_by_pitch": "ball",
    "called_strike": "called_strike",
    "automatic_strike": "called_strike",
    "swinging_strike": "swinging_strike",
    "swinging_strike_blocked": "swinging_strike",
    "missed_bunt": "swinging_strike",
    "foul": "foul",
    "foul_bunt": "foul",
    "foul_tip": "foul",
    "hit_into_play": "in_play",
}
OUTCOMES = ["<UNK>", "ball", "called_strike", "swinging_strike", "foul", "in_play"]

STANDS = ["<UNK>", "L", "R"]

TEAMS = [
    "<UNK>", "ARI", "ATL", "BAL", "BOS", "CHC", "CIN", "CLE", "COL", "CWS",
    "DET", "HOU", "KC", "LAA", "LAD", "MIA", "MIL", "MIN", "NYM", "NYY",
    "OAK", "PHI", "PIT", "SD", "SEA", "SF", "STL", "TB", "TEX", "TOR", "WSH",
]

PITCH_TYPE_TO_IDX = {v: i for i, v in enumerate(PITCH_TYPES)}
OUTCOME_TO_IDX = {v: i for i, v in enumerate(OUTCOMES)}
STAND_TO_IDX = {v: i for i, v in enumerate(STANDS)}
TEAM_TO_IDX = {v: i for i, v in enumerate(TEAMS)}


# ── Normalization stats ───────────────────────────────────────────────────

NORM_STATS = {
    "release_speed": (92.0, 5.5),
    "release_spin_rate": (2300.0, 450.0),
    "spin_axis": (180.0, 80.0),
    "pfx_x": (0.0, 8.0),
    "pfx_z": (0.0, 8.0),
    "plate_x": (0.0, 0.9),
    "plate_z": (2.5, 0.7),
    "release_extension": (6.2, 0.5),
    "release_pos_x": (0.0, 1.5),
    "release_pos_z": (5.8, 0.5),
}


def _norm_col(series, feature_name):
    """Vectorized z-score normalization of a pandas Series."""
    mean, std = NORM_STATS[feature_name]
    return ((series.fillna(mean) - mean) / std).astype(np.float32).values


# ── Preprocessing ─────────────────────────────────────────────────────────

def preprocess(df, pitcher_vocab=None, batter_vocab=None):
    """
    Encodes a raw Statcast DataFrame into compact numpy arrays.

    Returns:
        encoded: dict of numpy arrays (one row per pitch, sorted by at-bat)
        ab_index: array of (start_row, end_row) per at-bat
        pitcher_vocab: dict mapping MLBAM ID -> embedding index
        batter_vocab: dict mapping MLBAM ID -> embedding index
    """
    print(f"Preprocessing {len(df):,} pitches...")

    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df = df.dropna(subset=["pitch_type", "release_speed"]).reset_index(drop=True)
    n = len(df)
    print(f"  After dropping nulls: {n:,} pitches")

    # Build player vocabs
    if pitcher_vocab is None:
        pitcher_ids = sorted(df["pitcher"].dropna().unique())
        pitcher_vocab = {int(pid): i + 1 for i, pid in enumerate(pitcher_ids)}
    if batter_vocab is None:
        batter_ids = sorted(df["batter"].dropna().unique())
        batter_vocab = {int(bid): i + 1 for i, bid in enumerate(batter_ids)}

    # ── Encode everything into arrays ─────────────────────────────────

    # Context: categorical indices
    pitcher_id = df["pitcher"].map(lambda x: pitcher_vocab.get(int(x), 0) if pd.notna(x) else 0).values.astype(np.int32)
    batter_id = df["batter"].map(lambda x: batter_vocab.get(int(x), 0) if pd.notna(x) else 0).values.astype(np.int32)

    balls = df["balls"].fillna(0).astype(int).clip(0, 3).values
    strikes = df["strikes"].fillna(0).astype(int).clip(0, 2).values
    count_idx = (balls * 4 + strikes).astype(np.int32)

    stand_idx = df["stand"].map(lambda x: STAND_TO_IDX.get(x, 0)).values.astype(np.int32)
    park_idx = df["home_team"].map(lambda x: TEAM_TO_IDX.get(x, 0)).values.astype(np.int32)

    # Context: continuous vectors
    game_state = np.column_stack([
        df["inning"].fillna(5).astype(float).values / 9.0,
        (df["inning_topbot"] == "Top").astype(np.float32).values,
        df["outs_when_up"].fillna(0).astype(float).values / 2.0,
        df["on_1b"].notna().astype(np.float32).values,
        df["on_2b"].notna().astype(np.float32).values,
        df["on_3b"].notna().astype(np.float32).values,
        ((df["bat_score"].fillna(0).astype(float) - df["fld_score"].fillna(0).astype(float)) / 10.0).values,
    ]).astype(np.float32)

    workload = np.column_stack([
        df["pitcher_days_since_prev_game"].fillna(5).astype(float).values / 10.0,
        df["n_thruorder_pitcher"].fillna(1).astype(float).values / 3.0,
        # pitch_idx_in_ab gets filled per-sample in __getitem__
        np.zeros(n, dtype=np.float32),  # placeholder
    ]).astype(np.float32)

    # Pitch physics (used both for sequence tokens and as targets)
    pitch_type_idx = df["pitch_type"].map(lambda x: PITCH_TYPE_TO_IDX.get(x, 0)).values.astype(np.int32)
    outcome_idx = df["description"].map(lambda x: OUTCOME_TO_IDX.get(OUTCOME_MAP.get(x, "<UNK>"), 0)).values.astype(np.int32)

    physics = np.column_stack([
        _norm_col(df["release_speed"], "release_speed"),
        _norm_col(df["pfx_x"], "pfx_x"),
        _norm_col(df["pfx_z"], "pfx_z"),
        _norm_col(df["plate_x"], "plate_x"),
        _norm_col(df["plate_z"], "plate_z"),
        _norm_col(df["release_spin_rate"], "release_spin_rate"),
        _norm_col(df["release_extension"], "release_extension"),
    ]).astype(np.float32)

    # Targets (velocity and location are already in physics[:, 0], physics[:, 3:5])
    target_velocity = physics[:, 0].copy()
    target_location = physics[:, 3:5].copy()

    # Metadata
    game_pk = df["game_pk"].fillna(0).astype(np.int64).values
    pitcher_mlbam = df["pitcher"].fillna(0).astype(np.int64).values
    game_date = df["game_date"].astype(str).values

    encoded = {
        "pitcher_id": pitcher_id,
        "batter_id": batter_id,
        "count_idx": count_idx,
        "stand_idx": stand_idx,
        "park_idx": park_idx,
        "game_state": game_state,
        "workload": workload,
        "pitch_type_idx": pitch_type_idx,
        "outcome_idx": outcome_idx,
        "physics": physics,
        "target_velocity": target_velocity,
        "target_location": target_location,
        "game_pk": game_pk,
        "pitcher_mlbam": pitcher_mlbam,
        "game_date": game_date,
    }

    # ── Build at-bat index ────────────────────────────────────────────
    # Find where each at-bat starts/ends in the sorted array

    ab_key = df["game_pk"].astype(str) + "_" + df["at_bat_number"].astype(str)
    ab_boundaries = (ab_key != ab_key.shift(1))
    starts = np.where(ab_boundaries.values)[0]
    ends = np.append(starts[1:], n)
    ab_index = np.column_stack([starts, ends]).astype(np.int64)

    mem_mb = sum(v.nbytes for v in encoded.values() if isinstance(v, np.ndarray)) / 1024**2
    print(f"  Encoded into {len(ab_index):,} at-bats, {n:,} pitches")
    print(f"  Memory: {mem_mb:.1f} MB (numpy arrays)")

    return encoded, ab_index, pitcher_vocab, batter_vocab


# ── Dataset ───────────────────────────────────────────────────────────────

class AtBatDataset(Dataset):
    """
    Memory-efficient dataset. Stores pre-encoded numpy arrays and indexes
    into them at __getitem__ time. No DataFrames kept in memory.
    """

    def __init__(self, encoded, ab_index):
        self.enc = encoded
        self.ab_index = ab_index

        # Build flat sample index: (ab_idx, pitch_position_in_ab, global_row_idx)
        self.samples = []
        for ab_idx, (start, end) in enumerate(ab_index):
            for pos, row_idx in enumerate(range(start, end)):
                self.samples.append((start, pos, row_idx))

        self.samples = np.array(self.samples, dtype=np.int64)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ab_start, pitch_pos, row = self.samples[idx]
        enc = self.enc

        # Context
        game_state = torch.from_numpy(enc["game_state"][row])
        workload = torch.from_numpy(enc["workload"][row].copy())
        workload[2] = pitch_pos / 15.0  # fill in pitch position in at-bat

        # Prior pitch sequence (all pitches in this AB before the current one)
        if pitch_pos > 0:
            seq_slice = slice(ab_start, ab_start + pitch_pos)
            seq_pitch_types = torch.from_numpy(enc["pitch_type_idx"][seq_slice].astype(np.int64))
            seq_outcomes = torch.from_numpy(enc["outcome_idx"][seq_slice].astype(np.int64))
            seq_physics = torch.from_numpy(enc["physics"][seq_slice])
        else:
            seq_pitch_types = torch.zeros(0, dtype=torch.long)
            seq_outcomes = torch.zeros(0, dtype=torch.long)
            seq_physics = torch.zeros(0, 7, dtype=torch.float32)

        return {
            "pitcher_id": torch.tensor(enc["pitcher_id"][row], dtype=torch.long),
            "batter_id": torch.tensor(enc["batter_id"][row], dtype=torch.long),
            "count_idx": torch.tensor(enc["count_idx"][row], dtype=torch.long),
            "stand_idx": torch.tensor(enc["stand_idx"][row], dtype=torch.long),
            "park_idx": torch.tensor(enc["park_idx"][row], dtype=torch.long),
            "game_state": game_state,
            "workload": workload,

            "seq_pitch_types": seq_pitch_types,
            "seq_outcomes": seq_outcomes,
            "seq_physics": seq_physics,
            "seq_len": torch.tensor(pitch_pos, dtype=torch.long),

            "target_pitch_type": torch.tensor(enc["pitch_type_idx"][row], dtype=torch.long),
            "target_velocity": torch.tensor(enc["target_velocity"][row], dtype=torch.float32),
            "target_location": torch.from_numpy(enc["target_location"][row].copy()),

            "game_pk": int(enc["game_pk"][row]),
            "pitcher_mlbam": int(enc["pitcher_mlbam"][row]),
            "game_date": str(enc["game_date"][row]),
        }


# ── Collate function (unchanged) ─────────────────────────────────────────

def collate_fn(batch):
    max_seq = max(b["seq_len"].item() for b in batch)
    if max_seq == 0:
        max_seq = 1

    padded = {
        "pitcher_id": torch.stack([b["pitcher_id"] for b in batch]),
        "batter_id": torch.stack([b["batter_id"] for b in batch]),
        "count_idx": torch.stack([b["count_idx"] for b in batch]),
        "stand_idx": torch.stack([b["stand_idx"] for b in batch]),
        "park_idx": torch.stack([b["park_idx"] for b in batch]),
        "game_state": torch.stack([b["game_state"] for b in batch]),
        "workload": torch.stack([b["workload"] for b in batch]),
        "seq_len": torch.stack([b["seq_len"] for b in batch]),
        "target_pitch_type": torch.stack([b["target_pitch_type"] for b in batch]),
        "target_velocity": torch.stack([b["target_velocity"] for b in batch]),
        "target_location": torch.stack([b["target_location"] for b in batch]),
    }

    batch_size = len(batch)
    seq_pitch_types = torch.zeros(batch_size, max_seq, dtype=torch.long)
    seq_outcomes = torch.zeros(batch_size, max_seq, dtype=torch.long)
    seq_physics = torch.zeros(batch_size, max_seq, 7, dtype=torch.float32)
    seq_mask = torch.ones(batch_size, max_seq, dtype=torch.bool)

    for i, b in enumerate(batch):
        sl = b["seq_len"].item()
        if sl > 0:
            seq_pitch_types[i, :sl] = b["seq_pitch_types"]
            seq_outcomes[i, :sl] = b["seq_outcomes"]
            seq_physics[i, :sl] = b["seq_physics"]
            seq_mask[i, :sl] = False

    padded["seq_pitch_types"] = seq_pitch_types
    padded["seq_outcomes"] = seq_outcomes
    padded["seq_physics"] = seq_physics
    padded["seq_mask"] = seq_mask

    padded["game_pk"] = [b["game_pk"] for b in batch]
    padded["pitcher_mlbam"] = [b["pitcher_mlbam"] for b in batch]
    padded["game_date"] = [b["game_date"] for b in batch]

    return padded
