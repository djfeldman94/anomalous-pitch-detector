# Anomalous pitch detection via contextual sequence modeling

## Project overview

Build a transformer-based model that learns the distribution of "normal" pitching behavior conditioned on rich context (pitcher identity, batter, game state, pitch sequence), then use prediction residuals as anomaly scores to detect manipulated or otherwise anomalous pitches. Validate against known cases: the Clase/Ortiz pitch-fixing scheme (2023-2025), and other known anomalies like the Framber Valdez intentional cross-up hypothesis (2025).

The core thesis: **pitch-level physics data contains detectable signal of manipulation, independent of proprietary betting data, and transformer-based sequence models are better suited to capture it than flat-feature approaches because the sequential context of an at-bat is critical to defining what's "normal."**

### Outcome framing

- **Model reliably flags known cheaters:** "Pitch physics contain detectable manipulation signal. Transformer sequence models capture it. Integrity monitoring doesn't require betting-side data."
- **Model partially works (catches some manipulation types but not others):** "We characterize which manipulation types are detectable from pitch data (e.g., velocity manipulation) and which are below the noise floor (e.g., subtle outcome manipulation). This decomposition is useful for integrity monitoring system design."
- **Model doesn't work:** "The manipulation signal is below the noise floor of natural pitch-to-pitch variance. Betting-side monitoring (IC360's approach) is not replaceable by pitch-data-only analysis." Still publishable as a rigorous negative result with practical implications.

---

## Background and motivation

### The Clase case

- Emmanuel Clase (Cleveland Guardians closer) indicted November 2025 on wire fraud and bribery charges
- Allegedly manipulated pitches across 48 games from May 2023 through July 2025
- At least 250 identified pitches on which bets were placed
- Manipulation types: velocity (throwing slower/faster than a preset line), outcome (throwing a ball instead of a strike), sometimes both parlayed
- Luis Ortiz (teammate) allegedly involved in 2 games in June 2025
- Detected by IC360, a betting-integrity firm, via anomalous bet volumes — NOT from the pitch data itself
- Trial jury selection scheduled May 4, 2026 — additional evidence (specific pitch identifiers) may become public after trial

### Research gap

IC360 detects manipulation from the betting side using proprietary sportsbook data (wager amounts, timing, account patterns). Nobody has systematically tested whether the same manipulation is detectable from publicly available pitch physics data alone. If it is, that enables integrity monitoring without expensive data partnerships.

### Other validation cases to investigate

- **Luis Ortiz:** 2 games in June 2025 with alleged rigged pitches (same indictment as Clase)
- **Framber Valdez (2025):** Hypothesis circulating in baseball community that he intentionally crossed up his catcher after a disputed pitch call, resulting in a ball hitting the catcher in the chest. Worth examining as a single-game anomaly case.
- Search for additional cases in the news before beginning the project — there may be other historical incidents (sticky stuff era pitchers showing sudden movement changes, etc.)

---

## Data

### Primary dataset: Statcast pitch-level data via pybaseball

- Source: `pybaseball.statcast()` pulling from Baseball Savant
- Coverage: 2015-2024 (2025 data as it becomes available)
- Volume: ~700K pitches per season, ~7M total
- Key features per pitch:
  - **Physical characteristics:** release_speed, release_spin_rate, release_extension, release_pos_x/y/z, pfx_x (horizontal movement), pfx_z (vertical movement), spin_axis
  - **Location:** plate_x, plate_z, zone
  - **Outcome:** pitch type (pitch_type), description (called_strike, ball, swinging_strike, foul, hit_into_play, etc.), events, launch_speed, launch_angle (for batted balls)
  - **Context:** inning, inning_topbot, balls, strikes, outs_when_up, on_1b/2b/3b, bat_score, fld_score, at_bat_number, pitch_number
  - **Identity:** pitcher (MLBAM ID), batter (MLBAM ID), stand (batter handedness), p_throws (pitcher handedness)
  - **Game info:** game_pk, game_date, home_team, away_team

### Supplementary data

- **Park factors:** Available from FanGraphs, join on home_team + season
- **Pitcher workload:** Derive from the data — days since last appearance, pitch count in current game, pitches in last 7/14/30 days
- **Pitcher season-level tendencies:** Derive from the data — pitch mix percentages, average velo by pitch type, usage rates by count

### Validation labels

- **Clase manipulation window:** May 2023 through July 2025. Specific game dates from the indictment (9 initially named, 48 total alleged). Scrape specific dates from reporting before beginning.
- **Ortiz manipulation:** 2 specific games in June 2025 (June 15 vs SEA, June 27 — confirm exact dates)
- **Clean baseline:** Clase pre-May 2023 data, plus all other pitchers (with acknowledgment that unknown cheaters may exist but at negligible contamination rate)

### Train/test splits

- **Training set:** All pitchers 2015-2022, PLUS Clase pre-May 2023 data only. Exclude Clase from May 2023 onward. Exclude Ortiz from June 2025 onward.
- **Validation set:** 2023 data from all pitchers EXCEPT Clase (for tuning model hyperparameters and training stopping)
- **Anomaly evaluation set:** Clase May 2023 - July 2025, Ortiz June 2025. This is NOT used for training or tuning — only for final anomaly detection evaluation.
- **General test set:** 2024 data from non-Clase/Ortiz pitchers (for evaluating baseline pitch prediction quality)

---

## Model architecture

### Design philosophy

Option B from our discussion: CLS token approach inspired by FT-Transformer. All input features are independently embedded into a shared d-dimensional space, then concatenated into a single sequence. The transformer's self-attention operates over the full sequence, allowing the model to learn which context features matter for which aspects of pitch prediction. The CLS token's final representation feeds into the prediction head.

### Input tokenization

Each input element becomes a d-dimensional vector (suggested d=128, tunable). The sequence fed to the transformer consists of:

**Context tokens (static for this at-bat moment):**

1. **Pitcher ID** → learned embedding lookup (dim d). One embedding per pitcher. ~1500 unique pitchers in the dataset.
2. **Batter ID** → learned embedding lookup (dim d). ~3000 unique batters.
3. **Count** → learned embedding lookup (dim d). 12 possible counts (0-0 through 3-2).
4. **Game state** → linear projection to dim d. Input vector: [inning (normalized), inning_half (binary), outs (0/1/2), runners_on_1b (binary), runners_on_2b (binary), runners_on_3b (binary), score_differential (normalized), pitch_count_in_game (normalized)]
5. **Batter handedness** → learned embedding (dim d). 3 values: L/R/S.
6. **Park** → learned embedding (dim d). 30 parks.
7. **Pitcher workload** → linear projection to dim d. Input vector: [days_since_last_appearance (normalized), pitches_last_7_days (normalized), pitches_last_30_days (normalized), pitch_number_in_game (normalized)]
8. **Pitcher tendencies** → linear projection to dim d. Input vector: pitcher's season-to-date pitch mix percentages, average velo per pitch type, etc. (~15-20 features depending on pitch type granularity)

**Pitch sequence tokens (one per previous pitch in this at-bat):**

For each pitch already thrown in this at-bat (up to ~15, though 95%+ of at-bats are ≤8 pitches):

9. **Pitch token** → combined embedding (dim d). Each pitch is represented as: pitch_type (learned embedding) + linear projection of [release_speed (normalized), pfx_x (normalized), pfx_z (normalized), plate_x (normalized), plate_z (normalized), release_extension (normalized), spin_rate (normalized)] + result (learned embedding: called_strike, ball, swinging_strike, foul, hit_into_play).

    These three components (type embedding + physical projection + result embedding) are summed to produce the pitch token, similar to how word embedding + positional encoding are summed in standard transformers.

**Positional encoding:** Add learned positional embeddings to the pitch sequence tokens only (position = order in at-bat). Context tokens don't need positional encoding — they're unordered.

**CLS token:** A learned d-dimensional vector appended to the beginning (or end) of the full sequence.

### Transformer body

- Standard PreNorm transformer encoder layers (LayerNorm → Multi-Head Self-Attention → residual → LayerNorm → FFN → residual)
- Hyperparameters to tune: n_layers (try 2-4), n_heads (try 2-8), d_ffn (try 2x to 4x d), dropout (try 0.1-0.3)
- The full sequence length is: 8 context tokens + up to ~8 pitch tokens + 1 CLS token ≈ 17 tokens max. This is tiny — no need for efficient attention variants.

### Prediction head

The CLS token's final representation is fed into separate prediction heads:

1. **Pitch type prediction:** Linear → softmax over pitch types (FF, SL, CH, CU, SI, FC, KC, etc.). Cross-entropy loss.
2. **Velocity prediction:** Linear → single scalar. MSE loss.
3. **Location prediction:** Linear → 2 scalars (plate_x, plate_z). MSE loss.

Total loss = weighted sum of the three losses. Weights are a hyperparameter.

### Anomaly scoring

For each pitch in the evaluation set:

1. Run the model with all context + prior pitch sequence as input
2. Get the model's predicted distribution for the next pitch
3. Compute anomaly sub-scores:
   - **Type anomaly:** negative log-probability of the actual pitch type under the softmax distribution
   - **Velocity anomaly:** |actual_velocity - predicted_velocity| / pitcher's historical velocity std
   - **Location anomaly:** Euclidean distance between actual and predicted location / pitcher's historical location spread
4. **Composite anomaly score:** weighted combination of the three sub-scores (weights can be tuned on a small held-out set of synthetic anomalies, or just averaged)

### Game-level aggregation

For each pitcher appearance (game):
- Mean anomaly score across all pitches in that appearance
- Max anomaly score (single most anomalous pitch)
- Count of pitches exceeding a threshold (e.g., 95th percentile of the training distribution)
- Proportion of pitches exceeding threshold

---

## Experimental plan

### Phase 1: Data pipeline (Week 1)

1. Pull Statcast data for 2015-2024 via pybaseball. Cache locally (this takes a while — pybaseball rate-limits and pulls day-by-day).
2. Clean and preprocess: handle missing values (some Statcast fields have gaps, especially pre-2017), normalize continuous features, label-encode categoricals.
3. Derive supplementary features: pitcher workload, season-level tendencies, park factors.
4. Structure into at-bats: group pitches by game_pk + at_bat_number, create pitch sequences.
5. Build train/val/test/anomaly splits as described above.
6. Scrape and compile the Clase/Ortiz validation labels: specific game dates from news reporting and court documents.
7. Research the Framber Valdez incident and any other known anomaly cases.

### Phase 2: Baseline models (Week 2)

Before building the transformer, establish baselines with simpler models on the same prediction task (next pitch type, velocity, location):

1. **Frequency baseline:** For each pitcher × count × batter-handedness combination, predict the most common pitch type, average velocity, and average location. This is the "no ML" floor.
2. **XGBoost baseline:** Flatten the pitch sequence into hand-engineered features (previous pitch type, previous pitch velocity, pitch number in at-bat, etc.) and train XGBoost on the flat feature set. This is the "tree-based without sequence modeling" comparison.
3. **MLP baseline:** Same flat features as XGBoost but through a simple feedforward network. This establishes whether a neural network adds anything over trees even without the sequence modeling.

Evaluate all baselines on the general test set (2024 non-Clase/Ortiz pitchers) using pitch type accuracy, velocity RMSE, and location RMSE.

### Phase 3: Transformer model (Weeks 2-3)

1. Implement the architecture described above in PyTorch.
2. Train on the training set with early stopping on the validation set.
3. Hyperparameter tuning via Optuna (or manual grid search given the small search space): d_model, n_layers, n_heads, learning rate, dropout, loss weights.
4. Evaluate prediction quality on the general test set. Compare to baselines. The transformer should beat the flat-feature models on pitch type prediction (where sequence matters most) — if it doesn't, the architecture needs debugging before proceeding to anomaly detection.

### Phase 4: Anomaly detection evaluation (Week 3-4)

1. Compute per-pitch anomaly scores for all Clase pitches from May 2023 - July 2025.
2. Compute per-pitch anomaly scores for all Clase pitches BEFORE May 2023 (clean baseline).
3. Compute per-pitch anomaly scores for the Ortiz flagged games.
4. Compute per-pitch anomaly scores for the Valdez incident game.
5. Aggregate to game-level for Clase.

**Key analyses:**

- **Distribution comparison:** Plot the distribution of game-level anomaly scores for Clase's flagged games vs. Clase's non-flagged games vs. Clase's pre-2023 games. Are the flagged games statistically distinguishable? (Kolmogorov-Smirnov test, Mann-Whitney U test)
- **Ranking analysis:** If you rank all Clase appearances by anomaly score, where do the flagged games fall? Compute AUC treating flagged games as positives.
- **Manipulation type decomposition:** Separate the anomaly score into its components (type, velocity, location). Which component drives the signal? Does velocity manipulation show up differently than outcome manipulation?
- **Temporal analysis:** Plot Clase's anomaly score over time. Is there a visible shift starting May 2023?
- **False positive analysis:** Which non-flagged Clase games have the highest anomaly scores? Are they plausibly suspicious, or do they correspond to known legitimate factors (injury, fatigue, unusual game situation)?
- **Baseline comparison:** Run the same anomaly detection pipeline using XGBoost residuals instead of transformer residuals. Does the transformer's sequence modeling provide better discrimination than flat features?

### Phase 5: Broader screening (Week 4)

Run the anomaly detection pipeline on ALL pitchers, not just Clase. For each pitcher-season, compute aggregate anomaly statistics. Look for:

- Other pitchers with anomaly patterns similar to Clase's (clustered anomalous games, specific manipulation signatures)
- Known anomaly cases that the model rediscovers (sticky stuff era effects, the Bauer pine tar period, etc.)
- Seasonal trends in league-wide anomaly rates

This is exploratory and the results are unpredictable, but any interesting findings strengthen the paper.

### Phase 6: Ablation studies (Week 4-5)

- **Sequence ablation:** Remove the pitch sequence tokens entirely — just use context tokens. How much does the sequential information contribute to anomaly detection?
- **Pitcher embedding ablation:** Replace learned pitcher embeddings with pitcher summary statistics. Does the model need to "know" the pitcher's identity, or is the statistical profile sufficient?
- **Feature ablation:** Remove velocity features, remove movement features, remove location features one at a time. Which physical characteristics are most important for detecting anomalies?
- **Dataset size ablation:** Train on 25%, 50%, 75%, 100% of the data. How much data does the transformer need to learn normal pitching behavior well enough for anomaly detection?

### Phase 7: Write-up (Week 5-6)

Structure:

1. **Introduction:** The Clase case, the gap between betting-side and pitch-side monitoring, the research question
2. **Related work:** Tabular deep learning (FT-Transformer, TabM), anomaly detection in sports, pitch prediction models in baseball analytics
3. **Data:** Statcast dataset, preprocessing, train/test splits, validation labels
4. **Method:** Architecture, training, anomaly scoring
5. **Experiments:** Prediction quality, anomaly detection results, ablations, broader screening
6. **Discussion:** What worked, what didn't, manipulation types that are/aren't detectable, implications for integrity monitoring
7. **Limitations:** Incomplete validation labels (indictment may not cover all manipulation), unknown contamination in training data, single-sport evaluation
8. **Conclusion**

---

## Technical stack

- **Data:** pybaseball, pandas, numpy
- **Model:** PyTorch (manual implementation — the architecture is custom enough that using a library like rtdl isn't necessary)
- **Training:** PyTorch + Optuna for hyperparameter tuning
- **Baselines:** XGBoost (xgboost), scikit-learn (MLP, metrics)
- **Visualization:** matplotlib, seaborn (for paper figures), potentially Streamlit for an interactive demo
- **Hardware:** Framework AMD AI Max 395 desktop (128GB unified RAM) — more than sufficient for this model size. Training on CPU is feasible given the small model and moderate dataset; GPU via Vulkan/ROCm if available.
- **Experiment tracking:** MLflow or Weights & Biases (or simple CSV logging if preferred)

---

## Open questions and risks

1. **Pitcher embedding cold start:** For pitchers with few historical pitches in the training data, the learned embedding may be unreliable. Consider a fallback to a "generic pitcher" embedding for low-sample pitchers, or use pitcher summary statistics as a warm start.
2. **Clase's manipulation may be too subtle:** If the rigged pitches are within the normal variance of his pitching (e.g., throwing 98 instead of 99 on a "slow" bet), the signal may genuinely be below the noise floor. This is a valid negative result but worth planning for.
3. **Validation label quality:** The indictment names 48 games but the full list of manipulated pitches isn't public yet. We're working with game-level labels (flagged vs not flagged) rather than pitch-level labels. The May 2026 trial may provide more granular labels.
4. **Temporal confounds:** Pitcher behavior changes over a season for legitimate reasons (fatigue, injury, mechanical adjustments). The model needs to account for this or risk flagging legitimate decline as anomalous.
5. **At-bat sequence length variance:** Most at-bats are 3-6 pitches, but some extend to 10+. The transformer handles variable-length sequences naturally, but padding/masking needs to be handled correctly.
6. **Evaluation metrics:** With only 48 positive games out of ~150+ Clase appearances in the window, and incomplete labels, standard classification metrics will be noisy. Focus on ranking metrics (AUC) and distribution comparisons rather than precision/recall at a fixed threshold.

---

## Publication targets

- **Primary:** Workshop paper at NeurIPS (ML for Sports Analytics) or AAAI (AI for Sports)
- **Alternative:** Journal of Quantitative Analysis in Sports, Journal of Sports Analytics
- **Accessible:** arXiv preprint + blog post (strong narrative, timely topic, likely to get attention)
- **Code:** Open-source on GitHub with reproducible pipeline

---

## Key references

- Gorishniy et al. (2021). "Revisiting Deep Learning Models for Tabular Data." NeurIPS. (FT-Transformer architecture)
- Gorishniy et al. (2022). "On Embeddings for Numerical Features in Tabular Deep Learning." NeurIPS. (Numerical feature embeddings)
- Gorishniy et al. (2025). "TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling." ICLR. (Current SOTA for tabular DL)
- Hollmann et al. (2025). "Accurate predictions on small data with a tabular foundation model." Nature. (TabPFN - zero-shot tabular prediction)
- Vaswani et al. (2017). "Attention Is All You Need." NeurIPS. (Original transformer)
- ESPN/Ringer/CNN reporting on Clase indictment (November 2025 - February 2026)
