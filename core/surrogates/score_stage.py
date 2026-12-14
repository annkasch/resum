"""Predictive scores of a finished event model on design-point sets (``core.surrogates score``).

A context-free checkpoint with a Bayesian last layer predicts each set anew (own event inputs,
or donors with the provider's ``transfer_events``) and is scored on the sets' outcome counts
with the measures of the binomial GP (``readout.predictive_scores``). For sets the run did not
evaluate, e.g. a GP benchmark set, so event models and GPs are scored alike. Writes into its
own new ``output_directory``; the run's files are not modified.

An MFGP output directory (``model.pkl`` + ``model.json``, standalone or ``<run>/mfgp``) is
scored the same way from latent rate draws at its target level, observation noise excluded
(``core.gp_metrics.mfgp_count_scores``); files are named ``<partition>_<fidelity>_gp_*``::

    score.json                                     rows per (checkpoint, set) and the record
    compute.json                                   stages of this scoring run
    <partition>_<fidelity>_<checkpoint>_prediction.npz   ids, coordinates, mean p, draws, donors
    <partition>_<fidelity>_<checkpoint>_predictive.npz   predictive arrays (count_predictive_scores)
    <partition>_<fidelity>_<checkpoint>_coverage.png     observation-predictive coverage
    <partition>_<fidelity>_<checkpoint>_zscore*.png      z = (observed - mean) / sd
"""

import json
from pathlib import Path

import numpy as np

from core.compute import ComputeLog
from core.surrogates.finished_run import is_stream_run
from core.surrogates.inference import (
    event_inputs_record,
    normalization_record,
    open_for_prediction,
    predict_design_points,
    uncertainty_record,
)
from core.surrogates.readout import plot_predictive_coverage, predictive_scores
from schemas.surrogates import TEST_PARTITIONS, ScoreRunConfig, SurrogateRunConfig


def run_sets(resolved) -> tuple[set[tuple[str, str]], str | None, tuple[str, str] | None]:
    """(training sets as (partition, fidelity), test partition, checkpoint-selection set) of a
    run's resolved config; the selection set is None when the run validated nothing."""
    if "evaluation" in resolved:  # stream run: trained on an event store, no partitions
        return set(), None, None
    fields = SurrogateRunConfig.model_fields
    partitions = resolved.get("partitions") or fields["partitions"].get_default(
        call_default_factory=True
    )
    train_sets = resolved.get("train_sets")
    training = (
        {(partitions["train"], "lf")}
        if train_sets is None
        else {(t["partition"], t["fidelity"]) for t in train_sets}
    )
    fidelity = resolved.get("selection_fidelity") or fields["selection_fidelity"].default
    validated = resolved.get(f"{fidelity}_validation", fields[f"{fidelity}_validation"].default)
    selection = (partitions["validation"], fidelity) if validated else None
    return training, partitions.get("test"), selection


def is_mfgp_run(run: Path) -> bool:
    """True for an MFGP output directory (standalone run or ``<run>/mfgp``)."""
    return (run / "model.pkl").exists() and (run / "model.json").exists()


def _write_predictive(output, name, arrays, title, plot_ylim, method):
    """Predictive arrays, coverage and z-score plots of one scored set."""
    from viz.zscore import plot_zscores

    np.savez_compressed(output / f"{name}_predictive.npz", **arrays)
    plot_predictive_coverage(
        arrays,
        output / f"{name}_coverage.png",
        f"{title}: observation-predictive coverage ({method})",
        ylim=plot_ylim,
    )
    plot_zscores(
        (arrays["observed"] - arrays["mean"]) / arrays["sigma"],
        arrays["mean"],
        output / f"{name}_zscore",
        title=f"{title}: z = (observed - predictive mean) / predictive sd",
        rate_label="Predicted rate",
    )


def run_score(config: ScoreRunConfig) -> Path:
    """Score every (checkpoint, set) of ``config``; returns the output directory."""
    run, output = config.run, config.output_directory
    if output.exists():
        raise FileExistsError(f"{output} exists; scores are never overwritten")
    if is_mfgp_run(run):
        return _run_score_mfgp(config)
    experiment = json.loads((run / "experiment.json").read_text())
    resolved = experiment["resolved_config"]
    training, test, selection = run_sets(resolved)
    sets = [tuple(name.split("/")) for name in config.sets]
    trained = [f"{p}/{f}" for p, f in sets if (p, f) in training]
    if trained:
        raise ValueError(f"{run} was trained on {trained}; score held-out sets only")
    if selection in sets:
        raise ValueError(
            f"{run} chose its checkpoints on {'/'.join(selection)}; score held-out sets only"
        )
    # Every test partition is blinded, also for runs without partitions (stream runs) or with
    # another test partition than the one scored.
    blinded = [f"{p}/{f}" for p, f in sets if p in TEST_PARTITIONS or p == test]
    if blinded and not config.unblind_test:
        raise ValueError(f"{blinded} is a blinded test partition; set unblind_test: true")
    data_provider = (
        resolved.get("data_provider") if config.data_provider == "run" else config.data_provider
    )
    data_directory = config.data_directory or Path(resolved["data_directory"])
    compute = ComputeLog()
    output.mkdir(parents=True)
    rows = []
    for checkpoint in config.checkpoints:
        path = run / "checkpoints" / checkpoint
        for partition, fidelity in sets:
            donors = (
                None
                if config.donors is None
                else (partition, fidelity)
                if config.donors == "scored"
                else tuple(config.donors.split("/"))
            )
            model, provider, spec = open_for_prediction(
                path, data_directory, data_provider, events_from=donors
            )
            if getattr(model, "last_layer", None) is None:
                raise ValueError(f"{path} has no Bayesian last layer; nothing to score")
            result = predict_design_points(
                model,
                provider,
                partition,
                fidelity,
                events_from=donors,
                seed=config.seed,
                threads=config.threads,
                compute=compute,
            )
            with compute.stage("scoring"):
                target, provenance = provider.load(partition, fidelity)
                hits = np.where(target.event_mask, target.labels, 0).sum(axis=1)  # [B]
                trials = target.events_per_design_point  # [B] the scored set's own counts
                draws = result["uncertainty"]["probability_draws"].astype(float)  # [S, B]
                mean = result["prediction"].mean  # [B] mean p with the trained weights
                scores, arrays = predictive_scores(
                    hits, trials, draws, seed=model.config.last_layer.seed, plugin=mean
                )
            name = f"{partition}_{fidelity}_{checkpoint}"
            np.savez_compressed(
                output / f"{name}_prediction.npz",
                design_point_ids=np.array(result["ids"]),  # [B]
                coordinates=provider.coordinates(partition, fidelity),  # [B, D] physical
                mean_probability=mean,  # [B]
                donor_index=(
                    np.full(len(mean), -1) if result["donors"] is None else result["donors"]
                ),  # [B] row of the donor set, -1: own events
                **result["uncertainty"],
            )
            with compute.stage("plots"):
                title = f"{run.name}/{checkpoint}, {partition}/{fidelity}"
                _write_predictive(
                    output, name, arrays, title, config.plot_ylim, "Bayesian last layer"
                )
            rows.append(
                dict(
                    checkpoint=checkpoint,
                    step=model.metadata.get("step"),
                    partition=partition,
                    fidelity=fidelity,
                    events=int(trials.sum()),
                    data=provenance,
                    event_inputs=event_inputs_record(donors, config.seed, result["donors"]),
                    normalization_check=normalization_record(model),
                    uncertainty=uncertainty_record(model, result["uncertainty"]),
                    data_provider=spec,
                )
                | dict(design_points=int(len(hits)), hits=int(hits.sum()))
                | scores
            )
    compute.write(output)
    report = dict(
        run=str(run),
        stream_run=is_stream_run(experiment),
        resolved_config=config.model_dump(mode="json"),
        data_directory=str(data_directory),
        rows=rows,
    )
    # Arrays and plots first: score.json marks a finished scoring run.
    (output / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return output


def _mfgp_data_source(run: Path, metadata: dict) -> dict:
    """Config holding the MFGP's data_provider and data_directory: its own (standalone) or
    the training run's (combined mode, ``<run>/mfgp``)."""
    config = metadata["config"]
    if "data_directory" in config:
        return config
    parent = run.parent / "experiment.json"
    if not parent.exists():
        raise ValueError(f"{run}: no data_directory in model.json and no {parent}")
    return json.loads(parent.read_text())["resolved_config"]


def _run_score_mfgp(config: ScoreRunConfig) -> Path:
    """Count-mass scores of a finished MFGP's target level on held-out sets."""
    from core.gp_metrics import mfgp_count_scores
    from core.surrogate_mfgp import load_mfgp
    from core.surrogates.datasets import load_provider
    run, output = config.run, config.output_directory
    if config.donors is not None:
        raise ValueError("An MFGP predicts from theta only; donors don't apply")
    if config.checkpoints != ["best"]:
        raise ValueError("An MFGP run has one fitted GP; leave checkpoints at its default")
    metadata = json.loads((run / "model.json").read_text())
    levels = metadata["config"]["levels"]
    sets = [tuple(name.split("/")) for name in config.sets]
    fitted = {(level["partition"], level["fidelity"]) for level in levels}
    used = [f"{p}/{f}" for p, f in sets if (p, f) in fitted]
    if used:
        raise ValueError(f"{run} was fitted on {used}; score held-out sets only")
    blinded = [f"{p}/{f}" for p, f in sets if p in TEST_PARTITIONS]
    if blinded and not config.unblind_test:
        raise ValueError(f"{blinded} is a blinded test partition; set unblind_test: true")
    source = _mfgp_data_source(run, metadata)
    data_provider = (
        source.get("data_provider") if config.data_provider == "run" else config.data_provider
    )
    data_directory = config.data_directory or Path(source["data_directory"])
    provider = load_provider(data_provider, data_directory)
    saved_path = run / "normalization.json"
    saved = json.loads(saved_path.read_text()) if saved_path.exists() else None
    current = provider.normalization()
    if (saved or {}).get("theta") != (current or {}).get("theta"):
        raise ValueError(
            f"theta normalization of {data_directory} differs from the one {run} was fitted with"
        )
    gp, level = load_mfgp(run / "model.pkl"), metadata["target_level"]
    compute = ComputeLog()
    output.mkdir(parents=True)
    rows = []
    for partition, fidelity in sets:
        with compute.stage("scoring"):
            target, provenance = provider.load(partition, fidelity)
            if target.theta is None:
                raise ValueError(f"{partition}/{fidelity} has no design coordinates theta")
            hits = np.where(target.event_mask, target.labels, 0).sum(axis=1)  # [B]
            trials = target.events_per_design_point  # [B]
            scores, arrays = mfgp_count_scores(
                gp, target.theta, hits, trials, fidelity=level, seed=config.seed
            )
            mu, latent = gp.predict_transformed(target.theta, fidelity=level, include_noise=False)
            rate, _ = gp.predict(target.theta, fidelity=level)
        name = f"{partition}_{fidelity}_gp"
        np.savez_compressed(
            output / f"{name}_prediction.npz",
            design_point_ids=np.array(provider.theta(partition, fidelity)[1]),  # [B]
            coordinates=provider.coordinates(partition, fidelity),  # [B, D] physical
            theta=target.theta,  # [B, D] prepared (normalized) coordinates
            rate_mean=rate,  # [B] posterior mean rate
            latent_mean=mu,  # [B] fitted units (log mode: log rate)
            latent_variance=latent,  # [B] without observation noise
        )
        if arrays is not None:
            with compute.stage("plots"):
                title = f"{run.name}, {partition}/{fidelity}"
                _write_predictive(output, name, arrays, title, config.plot_ylim, "MFGP latent")
        rows.append(
            dict(
                checkpoint=None,
                model="mfgp",
                level=level,
                output_transform=metadata["config"].get("output_transform", "identity"),
                partition=partition,
                fidelity=fidelity,
                events=int(trials.sum()),
                data=provenance,
                data_provider=data_provider,
                design_points=int(len(hits)),
                hits=int(hits.sum()),
            )
            | scores
        )
    compute.write(output)
    report = dict(
        run=str(run),
        mfgp_run=True,
        stream_run=False,
        resolved_config=config.model_dump(mode="json"),
        data_directory=str(data_directory),
        rows=rows,
    )
    (output / "score.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return output
