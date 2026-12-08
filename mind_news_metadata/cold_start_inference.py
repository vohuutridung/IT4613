"""Score cold-start dev cohorts with existing TensorFlow checkpoints."""
from __future__ import annotations

import argparse
import fcntl
import json
import time
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import tensorflow as tf

from deployment.kaggle.runner import EventLog

from .ablations import normalize_ablation
from .cold_start import (
    Dataset, HISTORY_CAPS, HISTORY_MODELS, MODELS, SelectedDev, add_selection_args, affected_sample,
    load_scores, score_metadata, score_path, select_baseline_scores, sha256_file, write_json,
)
from .prediction import ParallelPredictor, checkpoint_digest, load_run, prediction_devices
from .training_runtime import iter_compact_scores


def infer(args, dataset, selection, cap, store, models, devices, resources, predictor, log):
    selected_dev = SelectedDev(store, selection, dataset, cap)
    rows = selection.rows
    result = np.empty(rows, dtype=np.float32)
    started = next_progress = time.monotonic()
    done = 0

    def score(shards):
        nonlocal next_progress, done
        features = [x for x, labels, _ in shards if labels["labeled"].all()]
        if len(features) != len(shards):
            raise ValueError("Cold-start dev prediction encountered an unlabeled candidate")
        if not predictor:
            predictor.append(resources.enter_context(ParallelPredictor(models, devices, features[0])))
        probabilities = predictor[0].score_shards(features)
        expected = sum(len(x["uid"]) for x in features)
        if probabilities.shape != (expected,) or not np.isfinite(probabilities).all():
            raise ValueError("Cold-start model returned non-finite or misaligned scores")
        done += expected
        now = time.monotonic()
        if now >= next_progress or done == rows:
            elapsed = max(now - started, 1e-9)
            log.emit("PROGRESS", stage="cold-inference", model=args.model, history_cap=cap,
                     candidates=done, total=rows, elapsed_seconds=round(elapsed, 2),
                     candidates_per_second=round(done / elapsed, 2),
                     eta_seconds=round((rows - done) * elapsed / done, 2))
            predictor[0].memory_snapshot(done)
            next_progress = now + 30
        return probabilities

    try:
        cursor = 0
        iterator = iter_compact_scores(selected_dev, "dev", args.batch_size, None, score,
                                       replicas=len(devices))
        with closing(iterator):
            for _, _, probabilities in iterator:
                result[cursor:cursor + len(probabilities)] = probabilities
                cursor += len(probabilities)
        if cursor != rows:
            raise ValueError(f"Predicted {cursor} candidates, expected {rows}")
        return result
    finally:
        selected_dev.close()


def save_scores(path, scores, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".npy.tmp")
    with scratch.open("wb") as stream:
        np.save(stream, scores, allow_pickle=False)
    metadata["scores_sha256"] = sha256_file(scratch)
    scratch.replace(path)
    write_json(path.with_suffix(".json"), metadata)
    return metadata


def predict_model(args, log):
    dataset = Dataset(args.prepared_root)
    dev, sample = dataset.dev_selections(args)
    if not dev.rows:
        raise ValueError("No candidates in the selected dev impressions")
    checkpoint = tf.train.latest_checkpoint(str(args.run_dir / "checkpoints"))
    if checkpoint is None:
        raise FileNotFoundError(f"No TensorFlow checkpoint in {args.run_dir}")
    run_config = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    config = run_config["config"]
    progress = json.loads((args.run_dir / "training_progress.json").read_text(encoding="utf-8"))
    if normalize_ablation(config.get("ablation")) != args.model or not progress.get("full_epoch"):
        raise ValueError(f"{args.run_dir} is not a completed {args.model} checkpoint")
    if config.get("max_impressions") is not None:
        raise ValueError("Expected a checkpoint trained on the full train split")
    if config["inputs"]["database"]["sha256"] != dataset.identity:
        raise ValueError("Checkpoint and prepared dataset differ")
    output = args.output_dir
    roots = [output, *args.reuse_dir]
    ckpt_hash = checkpoint_digest(checkpoint)["sha256"]
    base_expected = score_metadata(dataset, dev, args.model, None)
    base_artifact = load_scores(roots, base_expected, checkpoint_sha256=ckpt_hash, required=False)
    history_jobs = []
    if args.phase in ("history", "both") and args.model in HISTORY_MODELS:
        for cap in args.history_caps:
            expected = score_metadata(dataset, sample, args.model, cap)
            cached = load_scores(roots, expected, checkpoint_sha256=ckpt_hash, required=False)
            if cached is not None:
                if base_artifact is None or cached[1]["base_scores_sha256"] != base_artifact[1]["scores_sha256"]:
                    raise ValueError(f"Cached E4 cap {cap} does not match its full-history scores")
                log.emit("CACHE_HIT", stage="E4", model=args.model, history_cap=cap)
            else:
                history_jobs.append((cap, expected))
    if args.phase == "history" and base_artifact is None:
        raise FileNotFoundError(f"Run base dev scoring first for {args.model}")
    if base_artifact is not None:
        log.emit("CACHE_HIT", stage="dev-base", model=args.model, rows=dev.rows)
        if not history_jobs:
            return

    common = {"checkpoint_sha256": ckpt_hash, "checkpoint": str(checkpoint),
              "run_config_sha256": run_config["config_sha256"], "partition": config["partition"],
              "training_seed": config["seed"], "input_limits": config.get("input_limits"),
              "precision": config["precision"], "batch_size": args.batch_size,
              "replicas": args.replicas}
    devices = prediction_devices(args.replicas)
    models, predictor = [], []
    store = None

    def run_score(selection, cap, resources):
        nonlocal store
        if not models:
            with log.stage("restore-checkpoint", model=args.model, devices=devices):
                for device in devices:
                    with tf.device(device):
                        model, loaded_store, prefix, _ = load_run(args.run_dir, args.prepared_root)
                    if prefix != checkpoint:
                        raise ValueError("Checkpoint changed during restore")
                    models.append(model)
                    if store is None:
                        store = loaded_store
        return infer(args, dataset, selection, cap, store, models, devices, resources, predictor, log)

    with ExitStack() as resources:
        if base_artifact is None:
            with log.stage("dev-base", model=args.model, impressions=len(dev.impressions), candidates=dev.rows):
                started = time.monotonic()
                scores = run_score(dev, None, resources)
                path = score_path(output, args.model, None)
                metadata = save_scores(path, scores, {
                    **base_expected, **common, "scored_rows": dev.rows,
                    "elapsed_seconds": time.monotonic() - started,
                })
                base_artifact = scores, metadata
        if history_jobs:
            baseline, baseline_meta = base_artifact
            baseline = select_baseline_scores(dev, sample, baseline)
            for cap, expected in history_jobs:
                affected, changed = affected_sample(sample, cap, common["input_limits"])
                with log.stage("E4", model=args.model, history_cap=cap, impressions=len(sample.impressions),
                               candidates=sample.rows, scored_impressions=len(affected.impressions),
                               scored_candidates=affected.rows):
                    started = time.monotonic()
                    scores = np.array(baseline, copy=True)
                    # For unchanged histories reuse the exact stored base score.
                    if affected.rows:
                        updated = run_score(affected, cap, resources)
                        scores[np.repeat(changed, sample.lengths)] = updated
                    save_scores(score_path(output, args.model, cap), scores, {
                        **expected, **common, "scored_rows": affected.rows,
                        "base_scores_sha256": baseline_meta["scores_sha256"],
                        "elapsed_seconds": time.monotonic() - started,
                    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--phase", choices=("base", "history", "both"), default="both")
    parser.add_argument("--history-caps", nargs="+", type=int, choices=HISTORY_CAPS, default=HISTORY_CAPS)
    parser.add_argument("--reuse-dir", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--replicas", type=int, default=2)
    add_selection_args(parser)
    args = parser.parse_args()
    args.history_caps = sorted(set(args.history_caps))
    if args.phase == "history" and args.model not in HISTORY_MODELS:
        parser.error("Choose an E4 model for --phase history")
    if min(args.batch_size, args.replicas) < 1:
        parser.error("batch size and replicas must be positive")
    if min(args.dev_impressions, args.history_impressions, args.history_min_length, args.seed) < 0:
        parser.error("selection sizes and seed must be nonnegative")
    log = EventLog(args.output_dir)
    lock_path = args.output_dir / "scores" / f"{args.model}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock, log.stage("cold-start-model", model=args.model, phase=args.phase):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        predict_model(args, log)


if __name__ == "__main__":
    main()
