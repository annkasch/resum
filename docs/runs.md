# Runs and outputs

CLI stages, what a run writes, compute accounting and context-free inference.

## One experiment entry point

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# 1. Train an event model (data preparation runs automatically from data_config)
.venv/bin/python -m core.surrogates train TRAINING.yaml [--run-seed N]
# 2. Mean predicted p per design point of a partition (context-free models; labels not needed)
.venv/bin/python -m core.surrogates predict RUN/checkpoints/best DATA_DIR PARTITION
# 3. Fit the multi-fidelity GP on its configured levels
.venv/bin/python -m core.surrogates mfgp GP.yaml
```

Data come from a dataset provider ([data.md](data.md#datasets-and-providers)).
Change model and training settings using the API
options in [models.md](models.md) and [training.md](training.md); BDT fits natural events. `selection` picks the checkpoint metric
(`bernoulli_log_loss` for natural-event runs, `average_precision` for mixup ablations).
Change `output_directory` for every new run: existing nonempty runs are never
overwritten. `--run-seed N` (neural training, no `stages`) trains the same config with seed N:
`training.seed`, `model.last_layer.seed` and `mfgp.seed` become N and the one `seed<k>` directory
of `output_directory` becomes `seed<N>`; data splits and `validation_seed` stay. The copied
YAML stays verbatim; `experiment.json` and the recorded command line hold the override.
`score --run-seed N` scores that run: `seed<k>` in `run` and `output_directory` becomes `seed<N>`. Data/output paths resolve relative to the YAML file.

The runner loads prepared LF training and LF/HF validation batches. Inputs must
already have the training-only normalization applied. It never reads test data.
`train_sets` replaces the LF training partition by several sets, e.g. LF2 + HF train
for a model that is benchmarked against the GPs on their own training data; their design points
form one zero-padded batch, and the training split is labelled by their common fidelity
(`mixed` otherwise). LF validation selects the model by default; HF is then scored after
selection (`selection_fidelity` changes this). Training PR is in-sample. Files under the output directory are uniform across model families:

- `experiment.json`: resolved configuration, input-file hashes, normalization,
  feature metadata, split manifest when available and `evaluation_targets` (`all_events`
  for context-free models, `after_context_pool` for context models; `docs/evaluation.md`).
- `checkpoints/{best,final}/`: versioned model manifest and backend weights.
- `history.json`, `sampling_audit.json`, `metrics.json`.
- `{lf,hf}_{train,validation}_{best,final}.npz` where evaluated: logits, labels,
  design point means, residuals, PR arrays and the per-design-point within-point gain terms;
  held-out splits add the gain null bands, the feature-calibration bins and, with
  `residual_test:`, the residual-test arrays (`docs/evaluation.md`). Only LF training is evaluated.
- Added later by `python -m core.surrogates within_point` (runs from before the within-point
  metrics): `within_point.json`, `{fidelity}_{split}_{checkpoint}_within_point.npz` and
  `_within_point_gain.png`; the run's own files stay unchanged.
- Scored later by `python -m core.surrogates score` (predictive scores on prepared sets, own
  or donor event inputs; also MFGP output directories; `docs/configs.md`): `score.json`, `compute.json` and per set the
  prediction, predictive arrays, coverage and z-score plots, in the config's new
  `output_directory`.
- Shared PNG/PDF validation-history, mean/residual and PR plots; per held-out split the
  within-design-point gain and the feature-calibration plots, with `residual_test:` the
  residual-test correction plot.

The Python entry point is `core.surrogates.experiment.run_experiment(config)`.
Notebooks can call it and display artifacts, without duplicating a training loop.
The CLI limits Torch threads to one; BDT fitting limits its thread pools to one.
CUDA is opt-in through `training.device`; default examples run on CPU.

## Compute accounting

Every run records what it cost (`core.compute`): a training run, the binomial GP and the
MFGP write `compute.json` into their output directory, and context-free inference adds a
`compute` entry to its `.json` provenance. A combined run's `mfgp/` folder has its own file;
the parent also lists it as stage `mfgp`.

- `stages`: one record per stage. Training runs: `data_preparation`, `data_loading`,
  `training`, `last_layer_fit` (if configured), `evaluation`, `mfgp` (combined runs). GP
  runs: `data_preparation` (standalone), `data_loading`, `fit`, `evaluation`. Inference:
  `data_loading`, `prediction`.
- `total`: the whole run, including anything between stages.
- `environment`: host, Slurm job id, allocated logical CPUs and physical cores, GPUs and the
  thread variables.

Each record has `wall_seconds`, `cpu_seconds` (CPU time used, summed over threads),
`allocated_cores` (physical cores of the process's CPU affinity, i.e. the Slurm allocation),
`core_hours = wall_seconds × allocated_cores / 3600` (what the allocation costs, used or
not), `cpu_utilization = cpu_seconds / (wall_seconds × allocated_cores)` and the Torch
threads. The cost of a pipeline is the sum over its runs, e.g. event-model training +
inference + GP fit for NN + GP.

## Code provenance

Every output records which resum_flex code wrote it (`core.provenance`): a `code` block in
`compute.json` (and so in the inference `.json`), in each checkpoint's `model.json`, in
`residual_test.json` and in `within_point.json`. It holds the resum_flex `commit`, `branch`
(None on a detached HEAD), `dirty` (tracked files differ from the commit; untracked files don't
count), `git_error` if git failed (e.g. an installed copy outside a checkout), the Python
version, the installed `packages` (resum_flex and the libraries it uses, None if absent) and
`torch_cuda` (CUDA build of Torch, None for CPU) and `command` (the command line). Git is asked in the resum_flex source
directory, not the working directory; the state is taken once per process, at the start of
the run.

Code named in a config (`data_provider`, `event_source`, loaded by `load_object`) is listed in
`modules` when it lies outside resum_flex: `module`, `source` (its folder), `commit`, `branch`,
`dirty` (or `git_error`) of the checkout containing it, and the installed `distribution` and
`version` owning it (None if not installed, e.g. a script folder on `sys.path`). So a run
records the application's provider along with resum_flex, for any application; its git state
is taken when the module is first loaded. `code_provenance(source, packages)` describes any
repository and package list the same way, for an application to write into its own outputs.

Every CLI stage also copies its input YAML unchanged into its output directory when it
finishes, as `<stage>.yaml` (`train`, `stream`, `mfgp`, `binomial`, `score`, `residual`;
`within_point.yaml` in the run directory), never overwriting. The copy keeps comments and
shows which settings were set explicitly, unlike the resolved config; relative paths in it
still refer to the original file's directory. `predict` takes no YAML; its arguments are in
`command`. Runs started from Python (`run_experiment(config)`) have no YAML to copy.

## Context-free inference

```bash
.venv/bin/python -m core.surrogates predict RUN/checkpoints/best DATA_DIR PARTITION --threads 8
```

writes `RUN/inference/best/<partition>_<fidelity>.{npz,json}`: per design point the provider's design point
id and coordinates, normalized theta (the provider's, also for event-only models without theta
input, as the GP stages check it), event count and `mean_probability` (mean predicted p
over the design point's events), plus provenance. It uses the provider the checkpoint was trained
with (`--data-provider` overrides it). Only context-free models (mlp, field, transformer, bdt)
are accepted, and the provider normalization must equal the checkpoint's. Results are never
overwritten. Use design points the model was not trained on, so no labels can be memorized.
With a Bayesian last layer the file also holds `probability_draws` [S, B] and their
`probability_mean` / `probability_sd` per design point.

`--events-from PARTITION/FIDELITY` (with `--seed`) predicts each design point from the event
inputs of a seeded random donor design point of that partition instead of its own: a fresh
event sample, so nothing of the design point's own simulation enters (written as
`<partition>_<fidelity>_events-<donor partition>_<donor fidelity>`). A design point never
draws itself (same design point id), so the scored partition can be its own donor pool; a pool
of other design points keeps the plain seeded draw. How events move to another design point
depends on what phi means, so donors need the provider's `transfer_events`
(`core/surrogates/datasets.py`; identity for inputs relative to the design point); without it
`--events-from` fails and predictions use each design point's own events (the default). The
`.json` records the donor indices and the exclusion.

`--event-logits` (off by default) also writes every event's logit to
`RUN/inference/best/<partition>_<fidelity>_events/`: float32, padding dropped, in the
provider's event order (design point by design point, each design point's events in load order). Shards
`shard_NNNNN.npz` (`logits` [E], `event_counts` [b], `design_point_ids` [b]) hold whole design points, up to
2²² events each unless one design point alone has more; `index.json` lists each shard's design point range
and event count. `core.surrogates.inference.read_event_logits(directory, design_points=(start, stop))`
reads them back, opening only the shards it needs. With a Bayesian last layer these are the
MAP logits. Not combinable with `--events-from`.
