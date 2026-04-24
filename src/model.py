"""
PitchTransformer: predicts the next pitch in an at-bat given context and sequence.

Architecture (FT-Transformer style):
  1. Each input feature is independently embedded into d_model dimensions
  2. All embeddings are concatenated into a token sequence
  3. A standard transformer encoder attends over the full sequence
  4. The CLS token's final representation feeds into 3 prediction heads

Token sequence layout:
  [CLS] [pitcher] [batter] [count] [stand] [park] [game_state] [workload] [pitch_1] ... [pitch_k]
  └─────────────────────── context tokens (fixed) ──────────────────────┘  └── sequence ──┘

Total max tokens: 1 CLS + 7 context + ~15 sequence = ~23 (tiny for a transformer)
"""

import torch
import torch.nn as nn


class PitchTransformer(nn.Module):
    def __init__(
        self,
        num_pitchers: int,
        num_batters: int,
        num_pitch_types: int = 15,   # including <UNK>
        num_outcomes: int = 6,
        num_counts: int = 15,        # 0-0 through 3-2, encoded as balls*4+strikes
        num_stands: int = 3,         # UNK, L, R
        num_parks: int = 31,         # UNK + 30 teams
        game_state_dim: int = 7,     # inning, top/bot, outs, 3 bases, score_diff
        workload_dim: int = 3,       # days rest, times thru order, pitch num in AB
        seq_physics_dim: int = 7,    # velo, pfx_x, pfx_z, plate_x, plate_z, spin, extension
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # ── Context embeddings ────────────────────────────────────────
        # Each context feature gets its own embedding/projection to d_model

        self.pitcher_emb = nn.Embedding(num_pitchers, d_model)
        self.batter_emb = nn.Embedding(num_batters, d_model)
        self.count_emb = nn.Embedding(num_counts, d_model)
        self.stand_emb = nn.Embedding(num_stands, d_model)
        self.park_emb = nn.Embedding(num_parks, d_model)

        # Continuous context features get a linear projection
        self.game_state_proj = nn.Linear(game_state_dim, d_model)
        self.workload_proj = nn.Linear(workload_dim, d_model)

        # ── Sequence token embeddings ─────────────────────────────────
        # Each prior pitch token = pitch_type_emb + outcome_emb + physics_proj
        # (summed, like word_emb + pos_emb in standard transformers)

        self.seq_pitch_type_emb = nn.Embedding(num_pitch_types, d_model)
        self.seq_outcome_emb = nn.Embedding(num_outcomes, d_model)
        self.seq_physics_proj = nn.Linear(seq_physics_dim, d_model)

        # Positional encoding for sequence tokens (position in at-bat)
        # Max 20 pitches in an at-bat is more than enough
        self.seq_pos_emb = nn.Embedding(20, d_model)

        # ── CLS token ─────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        # ── Transformer encoder ───────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,       # (batch, seq, d_model)
            norm_first=True,        # PreNorm (more stable training)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # Final LayerNorm on CLS representation
        self.norm = nn.LayerNorm(d_model)

        # ── Prediction heads ──────────────────────────────────────────
        # Each head takes the CLS token's final representation

        self.head_pitch_type = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_pitch_types),
        )

        self.head_velocity = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        self.head_location = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

        self._init_weights()

    def _init_weights(self):
        """Xavier init for projections, normal init for embeddings."""
        for name, p in self.named_parameters():
            if "emb" in name and p.dim() >= 2:
                nn.init.normal_(p, std=0.02)
            elif "proj" in name or "head" in name or "linear" in name.lower():
                if p.dim() >= 2:
                    nn.init.xavier_uniform_(p)
                elif "bias" in name:
                    nn.init.zeros_(p)

    def forward(self, batch):
        """
        Args:
            batch: dict from collate_fn with keys:
                pitcher_id:      (B,)
                batter_id:       (B,)
                count_idx:       (B,)
                stand_idx:       (B,)
                park_idx:        (B,)
                game_state:      (B, 7)
                workload:        (B, 3)
                seq_pitch_types: (B, S)
                seq_outcomes:    (B, S)
                seq_physics:     (B, S, 7)
                seq_mask:        (B, S) — True where padded

        Returns:
            dict with keys:
                pitch_type_logits: (B, num_pitch_types)
                velocity:          (B, 1)
                location:          (B, 2)
        """
        B = batch["pitcher_id"].size(0)
        device = batch["pitcher_id"].device

        # ── Build context tokens: each is (B, 1, d_model) ────────────
        ctx_tokens = []

        ctx_tokens.append(self.pitcher_emb(batch["pitcher_id"]).unsqueeze(1))
        ctx_tokens.append(self.batter_emb(batch["batter_id"]).unsqueeze(1))
        ctx_tokens.append(self.count_emb(batch["count_idx"]).unsqueeze(1))
        ctx_tokens.append(self.stand_emb(batch["stand_idx"]).unsqueeze(1))
        ctx_tokens.append(self.park_emb(batch["park_idx"]).unsqueeze(1))
        ctx_tokens.append(self.game_state_proj(batch["game_state"]).unsqueeze(1))
        ctx_tokens.append(self.workload_proj(batch["workload"]).unsqueeze(1))

        ctx = torch.cat(ctx_tokens, dim=1)  # (B, 7, d_model)
        num_ctx = ctx.size(1)

        # ── Build sequence tokens ─────────────────────────────────────
        S = batch["seq_pitch_types"].size(1)  # max seq len in this batch

        seq_tok = (
            self.seq_pitch_type_emb(batch["seq_pitch_types"])   # (B, S, d)
            + self.seq_outcome_emb(batch["seq_outcomes"])        # (B, S, d)
            + self.seq_physics_proj(batch["seq_physics"])        # (B, S, d)
        )

        # Add positional encoding
        positions = torch.arange(S, device=device).unsqueeze(0).expand(B, -1)  # (B, S)
        seq_tok = seq_tok + self.seq_pos_emb(positions)

        # ── Prepend CLS, concat context + sequence ────────────────────
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, d_model)

        # Full token sequence: [CLS] [ctx_1..ctx_7] [seq_1..seq_S]
        tokens = torch.cat([cls, ctx, seq_tok], dim=1)  # (B, 1+7+S, d_model)

        # ── Build attention mask ──────────────────────────────────────
        # CLS and context tokens are never masked. Sequence tokens use seq_mask.
        # src_key_padding_mask: True = ignore this position
        cls_ctx_mask = torch.zeros(B, 1 + num_ctx, dtype=torch.bool, device=device)
        full_mask = torch.cat([cls_ctx_mask, batch["seq_mask"]], dim=1)  # (B, 1+7+S)

        # ── Transformer forward ───────────────────────────────────────
        out = self.transformer(tokens, src_key_padding_mask=full_mask)  # (B, 1+7+S, d_model)

        # Extract CLS token output
        cls_out = self.norm(out[:, 0, :])  # (B, d_model)

        # ── Prediction heads ──────────────────────────────────────────
        return {
            "pitch_type_logits": self.head_pitch_type(cls_out),   # (B, num_pitch_types)
            "velocity": self.head_velocity(cls_out),               # (B, 1)
            "location": self.head_location(cls_out),               # (B, 2)
        }
