# Config settings

Every YAML file is validated by a pydantic model in `schemas/surrogates.py`; unknown keys
are rejected. Relative paths resolve against the YAML file. Defaults are given in
parentheses.

- [Training config](#training-config) (`python -m core.surrogates train`)
- [GP config](#gp-config) (`python -m core.surrogates mfgp`, or `mfgp:` in a training config)
- [Binomial GP config](#binomial-gp-config) (`python -m core.surrogates binomial`)
- [Residual test config](#residual-test-config) (`python -m core.surrogates residual`)
- [Within-design-point config](#within-design-point-config) (`python -m core.surrogates within_point`)
- [Score config](#score-config) (`python -m core.surrogates score`)

## Training config

`SurrogateRunConfig`.

### Data and output

| Key | Meaning |
|---|---|
| `data_directory` | Prepared data, read by the dataset provider. Required. |
| `data_provider` | Provider as `module:Class` (none: `.npz` batches, `batches/<partition>/<fidelity>.npz`). |
| `data_config` | Data-preparation YAML for the provider; the data are rebuilt when it or the raw files change (none). |
| `partitions` | Provider partitions for `train`, `validation`, `test` (each named like the key). |
| `train_sets` | Train on these sets instead of `partitions.train` at LF: a list of `{partition, fidelity}`, e.g. the GP's training data `[{partition: rate_unlabeled, fidelity: lf}, {partition: rate_train, fidelity: hf}]` for a model that predicts design point rates itself. Their design points form one zero-padded batch; the validation and test partitions are not allowed (none). |
| `output_directory` | Run directory. Required; must be new or empty. |

### Evaluation

| Key | Meaning |
|---|---|
| `selection` | Checkpoint metric on the selection set: `bernoulli_log_loss`, `average_precision`, `design_point_rate_mae`, `design_point_count_nll` (`design_point_rate_mae`). Use log loss or `design_point_count_nll` (plug-in binomial count NLL per design point, much more sensitive with few hits) for natural-event runs, AP for mixup runs. |
| `lf_validation` | Load and report LF validation; without a loaded selection set the final checkpoint is kept (`true`). |
| `hf_validation` | Load and report HF validation (`true`). |
| `selection_fidelity` | Validation fidelity that selects the checkpoint: `lf` or `hf` (`lf`). With `hf` that set's scores are selection-biased; keep a blinded test set for the final comparison. |
| `test_fidelities` | Test sets that exist, e.g. `[lf]` (`[]`). |
| `unblind_test` | Evaluate the test sets. Leave `false` until all choices are final (`false`). |
| `validation_context_events` | Context events per design point for context models during evaluation (64). Context-free models score all events. |
| `validation_context_sweep` | Extra context sizes evaluated after training, on the same targets (`[]`). |
| `validation_seed` | Seed of the evaluation context/target split (12345). |
| `selection_max_design_points` | Select checkpoints on a seeded subset of this many validation design points (all). |
| `evaluation_threads` | CPU threads for evaluation passes (1). |
| `training_threads` | torch CPU threads of the training steps and the last-layer fit (1; more is faster on CPU, results then differ in the last digits). |
| `within_point_null_draws` | Label draws per design point for the within-design-point null (1000, ≥ 100). The ±3σ coverage is rough at 1000; 10 000 costs ~10×. Also in stream configs. |
| `feature_calibration` | Calibration per input column on every held-out split: `{bins: 10}`, equal-count bins per column (≥ 2), also for the residual-test correction plot. Also in stream configs (validation events and evaluation sets). |
| `residual_test` | Residual learnability test on every held-out split, settings below (none: off). Needs the `lgbm` extra; the run fails at start without it. |

### Residual learnability test (`residual_test`)

`ResidualTestConfig`, in training and stream configs (`docs/evaluation.md`).

| Key | Meaning |
|---|---|
| `folds` | Cross-fitting folds, split by design point (stream records: by event) (5). |
| `min_positives` | Fewer positives: not run, metrics `None` (50). |
| `num_leaves` | Leaves per tree (7). |
| `learning_rate` | LightGBM learning rate (0.05). |
| `min_data_in_leaf` | Minimum events per leaf (200). |
| `lambda_l2` | L2 penalty on leaf values (1.0). |
| `max_trees` | Upper bound on trees; the count is set by inner early stopping (500). |
| `patience` | Early-stopping rounds without improvement (20). |
| `threads` | LightGBM threads (1). |
| `max_positives` | Stream validation events only: keep a seeded uniform fraction `min(1, max_positives / positives)` of all events, so about this many positives remain; same fraction for hits and non-hits, so no weights; `null` = all (20000). A changed value is rejected in training configs. |

### Model (`model`)

`kind` selects the model; the remaining keys depend on it.

| `kind` | Keys |
|---|---|
| `cnp` | `encoder`: `latent_dim`, `hidden_dims`, `dropout` (64, `[128, 128]`, 0). Uses context events. |
| `mlp` | `architecture`: `hidden_dims`, `dropout` (`[128, 128]`, 0). |
| `field` | Neural field for point-cloud data (3-D direction). `architecture` as mlp; `direction.phi_columns` + `degree` (4), `encoding`: `kind` (fourier / none), `columns` (`theta` or φ columns, taken as given; θ then unused), `n_frequencies`, `max_frequency` (8, 8.0). See [models.md](models.md#neural-field-kind-field). |

`mlp`, `cnp` and `field` take an optional `last_layer`: `prior_precision` (`evidence` or a number), `draws` (1000), `seed` (0): a Laplace posterior over the final layer, fitted after training ([last-layer.md](last-layer.md)).
| `transformer` | `architecture`: `architecture` (`legacy` or `ft_transformer`), `token_dim`, `n_heads`, `n_layers`, `feedforward_dim`, `dropout`, `inference_chunk_size`. |
| `bdt` | `architecture`: `learning_rate`, `max_iter`, `eval_every`, `max_leaf_nodes`, `max_depth`, `min_samples_leaf`, `l2_regularization`, `max_bins`, `seed`. Needs `training.backend: bdt`. |
| `legacy_cnp` | Original two-output CNP; needs `training.loss: theory-truth` or `practice-truth`. |

### Training (`training`, neural models)

| Key | Meaning |
|---|---|
| `backend` | `neural` (or `bdt`, see below). |
| `n_steps` / `n_passes` | Run length: steps, or passes over the training events. Set one (10000 steps). |
| `eval_every` | Steps between validation passes (250). |
| `learning_rate` | Adam learning rate (0.001). |
| `lr_schedule` | Learning rate over the steps: `kind: constant`, or `kind: cosine` from `learning_rate` at the first step to `final_fraction` × it at the last (0.01); each stage restarts it over its own steps. `history.json` records each evaluation step's `learning_rate` (`constant`). |
| `weight_decay` | Decoupled weight decay (AdamW) on the weight matrices (parameters with ≥ 2 dimensions); biases, norm scales and the null embeddings are not decayed. `0` = plain Adam, as before (0). Fine-tuning stages inherit it. Also in stream configs. |
| `batch_size` | Design points per step (16). |
| `n_events` | Events drawn per design point per step (128). |
| `seed` | Training seed (0). |
| `device` | `cpu` or `cuda` (`cpu`). |
| `grad_clip` | Gradient-norm clip, `null` to disable (1.0). |
| `loss` | `bernoulli`; `theory-truth`/`practice-truth` only for `legacy_cnp` (`bernoulli`). |
| `focal_gamma` | Focal-loss exponent; 0 is plain cross-entropy (0). |
| `targets` | Context models: `disjoint` scores only non-context events, `joint` also the context (`disjoint`). Context-free models reject it; they score all `n_events`. |
| `context` | Context models: context size per step. `size: random`: drawn uniformly from `n_min` to `max_fraction` × `n_events` (16, 0.5), or up to an absolute `n_max` instead. `size: fixed`: always `n`. Context-free models reject it. |
| `sampling` | `strategy`: `natural`, `positive_quota` (with `positive_fraction`) or `class_aware_mixup` (with `mixup`: `alpha`, `mix_context`) (`natural`). Only `natural` keeps the outputs calibrated probabilities. |
| `weighting` | `strategy`: `none`, `sampling_correction` (required with `positive_quota`) or `class_weights` (with `positive`, `negative`) (`none`). |
| `objective` | `strategy: single`, or `strategy: real_plus_mixup` with `mixup_loss_weight` and `real_target_ratio` (`single`). |
| `fine_tuning` | Second stage on the output layer: `n_steps`, `learning_rate`, `eval_every`, `n_events` (none). |

With `backend: bdt` only `weighting` applies (`none` or `class_weights`).

### Stages (`stages`)

Optional list of training stages run in order, instead of `training`'s single run. Each has
`name`, `start_from` (`initial` or `<earlier stage>/best|final`), `trainable` (`all` or
`output_layer`), `training` and `selection`. `initial_checkpoint` starts the first stage
from a saved model.

### GP after training (`mfgp`)

A GP block (see [GP config](#gp-config)) fitted right after training with the checkpoint
`mfgp_checkpoint` (`best`); none by default.

## GP config

`MFGPRunConfig` (standalone) or the `mfgp:` block of a training config (`MFGPStageConfig`;
there `mfgp_checkpoint` picks the event model, `best` by default).

### Levels (`levels`)

Ordered from the lowest to the highest fidelity; the last level is the target. At least two.

| Key | Meaning |
|---|---|
| `source` | `model_mean`: mean predicted p per design point of an event model. `observed_fraction`: simulated hit fraction m/N. |
| `partition` | Provider partition of the level's design points. |
| `fidelity` | `lf` or `hf` (`lf` for `model_mean`, `hf` for `observed_fraction`). |
| `inference` | `model_mean` only: file from `core.surrogates predict`; without it the event model predicts at fit time. |
| `max_design_points` | Fit on a seeded subset of this many design points (all). |

### Evaluation and fit

| Key | Meaning |
|---|---|
| `evaluation` | List of `{partition, fidelity, level}` scored after fitting; `level` defaults to the target. |
| `output_transform` | `identity` (rate) or `log` (`identity`). |
| `raw_pseudocount` | Log mode: observed fractions become (m + a)/(N + 2a) (0.5). |
| `coverage_ylim` | Fixed y range `[low, high]` of the coverage plots (observed fraction); unset = from the data. |
| `cnp_log_floor` | Log mode: floor for model means (1e-12). |
| `max_refits` | Largest number of refits at the rate the previous fit predicts: log mode corrects observed-fraction targets for the pseudocount and Jensen bias, `binomial` noise is updated; stops once nothing changes by more than 0.01 (None = 8 when there is something to refit, else 0; 0 turns the log correction off; identity mode with `learned` noise: only 0). |
| `observation_noise` | `learned` (one constant noise per level) or `binomial`: observed-fraction points also get their count noise at the predicted rate (log: Var[log y]; identity: p(1 − p)/N), held-out points scored against an observed-fraction level at their own N. Needs an observed-fraction level and `max_refits` > 0; points with a predicted rate outside (0, 1) keep the learned noise only and are counted (`rates_outside_unit_interval`). |
| `kernel` | `rbf` or `matern52` (`rbf`). |
| `n_restarts` | Hyperparameter optimizer restarts (5). |
| `seed` | Seed of fits, design point subsets and context splits (0). |
| `n_context` | Context events when a context model computes a level (64). |
| `unblind_test` | Allow test partitions in `evaluation` (`false`). |
| `projections` | Spatial projections of the target level: `enabled`, `plots`, `quantity`, `domain`, `bounds`, `grid_steps`, `n_draws`, … (disabled). |

### Standalone only

| Key | Meaning |
|---|---|
| `data_directory`, `data_provider`, `data_config` | As in the training config. |
| `checkpoint` | Event model for `model_mean` levels without `inference`. |
| `output_directory` | GP run directory; must be new. Required. |

## Binomial GP config

`BinomialGPRunConfig`: one latent hit probability fitted directly to per-design-point hit counts,
m ~ Binomial(N, sigmoid(f(θ))) with a Laplace posterior. No event model is involved.

| Key | Meaning |
|---|---|
| `observations` | List of count sets, each `partition`, `fidelity` and `max_design_points` (all). All sets share one latent probability; N enters the likelihood exactly. |
| `evaluation` | List of `{partition, fidelity}` scored with the observation-predictive distribution (`fidelity` defaults to `hf`). |
| `kernel` | `matern52` or `rbf`, plus a constant kernel (`matern52`). |
| `n_restarts` | Hyperparameter optimizer restarts (2). |
| `max_iters` | Optimizer iterations per restart (300). |
| `seed` | Seed of fits, design point subsets and predictive draws (42). |
| `prediction_draws` | Monte Carlo draws of the predictive counts per evaluation set (32768). |
| `coverage_ylim` | Fixed y range `[low, high]` of the coverage plots (observed fraction); unset = from the data. |
| `covariate` | Optional `{inference: {"partition/fidelity": file}}` of `python -m core.surrogates predict`, one per observation and evaluation set: logit p = b logit(p_model) + c + delta(theta), b and c marginalized as linear/bias kernel terms. The event model must not be trained or selected on these sets. |
| `unblind_test` | Allow test partitions in `evaluation` (`false`). |
| `data_directory`, `data_provider`, `data_config` | As in the training config. |
| `output_directory` | Run directory; must be new. Required. |

## Residual test config

`ResidualRunConfig`: the residual learnability test on a finished training or stream run,
from the logits and labels it saved (`docs/evaluation.md`). The inputs are reloaded with
the run's resolved config; a set whose provenance (e.g. file hash) or labels differ from
the run's record is refused. Uses the run's evaluation seed, so the result equals the
read-out of the same run trained with these `residual_test` settings. The run directory is
not written to.

| Key | Meaning |
|---|---|
| `run` | Run directory (training or stream run). Required. |
| `checkpoints` | Checkpoints whose saved arrays are tested (`[best]`). |
| `sets` | Held-out sets as `split/fidelity`, e.g. `validation/hf`, `validation/stream` (stream validation events) (all held-out sets the run evaluated). |
| `residual_test` | Test settings, as in the training config (defaults). |
| `output_directory` | Output directory; must be new or empty. Required. |

## Within-design-point config

`WithinPointRunConfig`: the within-design-point metrics of the read-out (`within_point_*`, their
68/95 % bootstrap intervals, `within_point_gain_coverage`; `docs/evaluation.md`) on a finished
training or stream run, from the logits and labels it saved; for runs trained before the
read-out had them. Inputs are reloaded and checked as for the residual test, with the run's
evaluation seed, so the values equal the read-out of the same run trained with the current
toolkit. An added evaluation of the run, written into the run directory beside the read-out:
`within_point.json` (one row per checkpoint and set) and per set
`{fidelity}_{split}_{checkpoint}_within_point.npz` and `_within_point_gain.png`. The run's own
files are not changed; a run with a `within_point.json` is refused.

| Key | Meaning |
|---|---|
| `run` | Run directory (training or stream run). Required. |
| `checkpoints` | Checkpoints whose saved arrays are scored (`[best]`). |
| `sets` | Design-point sets as `split/fidelity`, e.g. `validation/lf`; no stream events (all design-point sets the run evaluated). |
| `within_point_null_draws` | Label draws per design point for the null (1000, ≥ 100), as in training configs. |

## Score config

`ScoreRunConfig`: count-level predictive scores of a finished context-free event model with a
Bayesian last layer (mlp, field, ...) on prepared design-point sets, with the measures of the
binomial GP (predictive count NLL, `plugin_count_nll` from the mean p alone, MAE, RMSE, CRPS,
Pearson r, 1/2/3σ coverage) and coverage and z-score plots, so event models and GPs are scored
alike, also on sets the run never evaluated (e.g. a GP benchmark set). The sets are predicted
anew (`core/surrogates/inference.py`); the hits come from the provider's labels. Each design
point is predicted from its own event inputs unless `donors` asks for the inputs of other design
points (a fresh event sample, so nothing of its own simulation enters; never its own), which
needs the provider's `transfer_events` rule (`core/surrogates/datasets.py`); without it a donor
request fails. Sets the run trained on are refused, and so is the set it chose its checkpoints
on (`partitions.validation` at `selection_fidelity`); every test partition (`test`, `evt_test`,
`rate_test`) and the run's own test partition need `unblind_test`, also for stream runs.
Writes into a new `output_directory` (e.g. a folder in the run): `score.json` (one row per
checkpoint and set: scores, event inputs, provenance), `compute.json` and per set
`<partition>_<fidelity>_<checkpoint>_prediction.npz` (ids, coordinates, mean p, last-layer
draws, donor rows), `_predictive.npz`, `_coverage.png`, `_zscore*.png`.

`run` may also be an MFGP output directory (`model.pkl` + `model.json`: a standalone `mfgp`
run or `<run>/mfgp`). Its target level is scored with the same count measures from latent
rate draws, observation noise excluded (`count_predictive` in [gp.md](gp.md)); files are
`<partition>_<fidelity>_gp_*` (`_prediction.npz`: ids, coordinates, θ, mean rate, latent
mean/variance), rows have `model: mfgp`. Provider and data default to the MFGP config's
(combined mode: the training run's) and must have the same θ normalization. Sets of any GP
level are refused, `test`/`evt_test`/`rate_test` need `unblind_test`; `donors` and
`checkpoints` don't apply. With rate draws outside (0, 1) the row's count scores are null
and no predictive file or plots are written.

| Key | Meaning |
|---|---|
| `run` | Run directory (training, stream or MFGP run). Required. |
| `checkpoints` | Checkpoints to score (`[best]`). |
| `sets` | Provider partitions as `partition/fidelity`, e.g. `validation/hf`. Required. |
| `donors` | None: own event inputs (default). `scored`: donors from each scored set itself; `partition/fidelity`: donors from that set. Needs the provider's `transfer_events`. |
| `seed` | Donor draw seed (0); `--run-seed` keeps it, so every run seed is scored with the same donors. |
| `threads` | Evaluation threads (1). |
| `data_provider` | Provider `module:Class` (`run`: the run's). |
| `data_directory` | Prepared data (the run's), e.g. another set of the same normalization. |
| `plot_ylim` | Coverage plot y-range `[low, high]` (from the data). |
| `unblind_test` | Allow the run's test partition (false). |
| `output_directory` | Output directory; must not exist. Required. |

