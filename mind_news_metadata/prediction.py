"""Local-only candidate prediction and keyed mean-probability ensemble."""
import csv
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import tensorflow as tf
from tqdm.auto import tqdm

from .ablations import REMOVED_FIELDS, normalize_ablation
from .batch_data import make_batch_store
from .compact_data import CompactNewsBatchStore, normalize_input_limits
from .full_pipeline import (DEFAULT_DB, ROOT, TRAINING_CONFIG, EXECUTION_CONFIG,
                            _candidate_mask, _json_hash, _to_tensors,
                            implementation_fingerprint, iter_ordered_batches,
                            locked_artifacts, make_model, matches_pre_packed_inference,
                            pre_ablation_fingerprint, _PRE_INPUT_LIMITS)
from .submission_format import format_impression_line, write_submission_zip
from .training_runtime import iter_compact_scores


# The pre-graph prediction implementation used by existing trained runs. Only
# this execution-file change is compatible; model/data/protocol hashes must
# still match byte-for-byte. Retain both fingerprints in prediction provenance.
_LEGACY_PREDICTION_SHA256 = "b6c74236027f9afdec8675926a22035cc589400b88cc6d885669d7fe6a5b836e"
_GRAPH_PREDICTION_SHA256 = "22ec58646aae4891bcce7ac2d613b5b90df2a7d48592789c4e8c6053225e67db"
_PRE_PARALLEL_PIPELINE_SHA256 = "ea9f2d613dee0975e0fcb21a7760c94a985457fcc2cedb3231eeedb1f6e12172"
_PRE_MICROBATCH_PADDING = {
    "mind_news_metadata/compact_data.py":
        "e733d3019eb269f36f34f1134f184d7b1a434441c7f167cc081024f985baef82",
    "mind_news_metadata/training_runtime.py":
        "bec6c19464715410093fc074348fec30f14fcbef2a29eb2333d414a0a7e7fb79",
    "mind_news_metadata/distributed_training.py":
        "64c7d5b3c74d89787283b2684648c80e81dc9c6487f3b41f37b88ada16fe8d08",
    "mind_news_metadata/full_pipeline.py":
        "6078cf8ee2341cfdb21dc3b686a5c625a4b21c172e57a5b9b6170e384e1ae58e",
    "mind_news_metadata/prediction.py":
        "1ba999047d89ab81f584482143503682b3df617ff1ca3f9111b7b8bc9e143eef",
    "mind_news_metadata/field_encoder.py":
        "38564e207fcde301a18978b894afd057e83ed7e04767b33ad07030d9a9b7dd15",
    "mind_news_metadata/recommendation_model.py":
        "22219a5f831ec2631009349fa4061bc41fbd577c6adfc14c2efccdbf3985544b",
}
_PRE_PACKED_TEXT = {
    "mind_news_metadata/compact_data.py":
        "23a0aba546840388c48c092e39cf10c63a2c08a12195179a885d73c3f4dafd1b",
    "mind_news_metadata/training_runtime.py":
        "95b08ce057a9f4496a12f48ab37d1c9218b8bd171a5d17a4e9f3e533b88da8c7",
    "mind_news_metadata/distributed_training.py":
        "1a76ca04a866d3be0b209ab175f4dd0a06f852ce27d573d2b500de9e7d4c0e88",
    "mind_news_metadata/full_pipeline.py":
        "701520ee6d172778f531406193cf2a6209f853198deac2252d162c324b7cf865",
    "mind_news_metadata/prediction.py":
        "79dd50a4acd0fc97aa9bdc052693a58213e3a86a71bc33a11c8db5687eeaa652",
    "mind_news_metadata/field_encoder.py": _PRE_MICROBATCH_PADDING["mind_news_metadata/field_encoder.py"],
    "mind_news_metadata/recommendation_model.py":
        _PRE_MICROBATCH_PADDING["mind_news_metadata/recommendation_model.py"],
}


def _matches_full_input_inference(saved, current):
    if saved == current or matches_pre_packed_inference(saved, current):
        return True
    path = "mind_news_metadata/prediction.py"
    if isinstance(saved, dict) and saved.get(path) in (
            _LEGACY_PREDICTION_SHA256, _GRAPH_PREDICTION_SHA256):
        compatible = dict(saved)
        compatible[path] = current.get(path)
        pipeline = "mind_news_metadata/full_pipeline.py"
        # This known pipeline revision differs only in the prediction CLI.
        if saved.get(pipeline) == _PRE_PARALLEL_PIPELINE_SHA256:
            compatible[pipeline] = current.get(pipeline)
        if compatible == current:
            return True
    if isinstance(saved, dict):
        # These v3 revisions share the same inference fields and weight
        # layout. The current dot-product kernel can round differently.
        for previous in (_PRE_MICROBATCH_PADDING, _PRE_PACKED_TEXT):
            if all(saved.get(path) == old_hash for path, old_hash in previous.items()):
                compatible = dict(saved)
                compatible.update({path: current.get(path) for path in previous})
                if compatible == current:
                    return True
    return False


def validate_inference_implementation(saved, current, *, input_limits=None, ablation=None):
    if saved == current:
        return
    if normalize_ablation(ablation) == "full":
        previous = pre_ablation_fingerprint(current)
        if saved == previous:
            return
        if input_limits is None and any(_matches_full_input_inference(saved, fingerprint)
                for fingerprint in (current, {**current, **_PRE_INPUT_LIMITS},
                                    previous, {**previous, **_PRE_INPUT_LIMITS})):
            return
    raise ValueError("checkpoint source code fingerprint differs from current implementation")


def make_predict_step(model, sample):
    """One graph for varying batch, history, entity and token lengths."""
    signature = {}
    for key, value in sample.items():
        dimensions = list(value.shape[1:])
        if key.startswith("his_") or key.endswith(("_tokens", "_entities", "_entity_types")):
            dimensions = [None] * len(dimensions)
        signature[key] = tf.TensorSpec([None, *dimensions], tf.int32)

    @tf.function(input_signature=[signature])
    def predict_step(features):
        return model(features, training=False)["probabilities"]

    predict_step.get_concrete_function()
    # Encoder inspection attributes hold the most recent query/attention
    # tensors. After tracing, the graph owns their lifetimes. Drop the Python
    # references, including the eager tensors left by checkpoint warmup.
    for layer in model.submodules:
        if hasattr(layer, "last_queries"):
            layer.last_queries.clear()
        if hasattr(layer, "last_query"):
            layer.last_query = None
        if hasattr(layer, "last_weights"):
            layer.last_weights = None
    return predict_step


def gpu_memory_snapshot(candidates, predict_step, device="GPU:0"):
    try:
        memory = tf.config.experimental.get_memory_info(device)
    except (ValueError, RuntimeError):
        return None
    snapshot = {"device": device, "candidates": candidates,
                "current_mib": round(memory["current"] / (1024 ** 2), 1),
                "peak_mib": round(memory["peak"] / (1024 ** 2), 1),
                "graph_traces": predict_step.experimental_get_tracing_count()}
    print("[predict-memory] " + json.dumps(snapshot), flush=True)
    return snapshot


def prediction_devices(replicas):
    if replicas < 1:
        raise ValueError("prediction replica count must be positive")
    gpus = tf.config.list_physical_devices("GPU")
    if replicas == 1 and not gpus:
        return ["/CPU:0"]
    if len(gpus) < replicas:
        raise ValueError("predict requested {} GPUs, TensorFlow sees {}; check "
                         "CUDA_VISIBLE_DEVICES and the Kaggle accelerator".format(replicas, len(gpus)))
    return ["/GPU:{}".format(index) for index in range(replicas)]


class ParallelPredictor:
    """Persistent graphs and workers, with one independent model per device.

    NumPy features are split on the host. Workers transfer only their shard to
    their device and synchronize their own probabilities. Results are joined
    in input order, regardless of worker completion order.
    """
    def __init__(self, models, devices, sample):
        if not models or len(models) != len(devices):
            raise ValueError("each prediction device must have its own model")
        self.devices = list(devices)
        self.steps = []
        for model, device in zip(models, devices):
            with tf.device(device):
                self.steps.append(make_predict_step(model, sample))
        self.pool = (ThreadPoolExecutor(max_workers=len(devices), thread_name_prefix="mind-predict")
                     if len(devices) > 1 else None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _forward(step, device, features):
        with tf.device(device):
            return step(_to_tensors(features)).numpy()

    def __call__(self, features):
        if self.pool is None:
            return self._forward(self.steps[0], self.devices[0], features)
        count = len(next(iter(features.values())))
        width, extra = divmod(count, len(self.devices))
        shards = []
        start = 0
        for index in range(len(self.devices)):
            stop = start + width + int(index < extra)
            if stop > start:
                shards.append({key: value[start:stop] for key, value in features.items()})
            start = stop
        return self.score_shards(shards)

    def score_shards(self, shards):
        """Score independently packed inputs without slicing their token tables."""
        if self.pool is None:
            return self._forward(self.steps[0], self.devices[0], shards[0])
        futures = [self.pool.submit(self._forward, step, device, shard)
                   for step, device, shard in zip(self.steps, self.devices, shards)]
        return np.concatenate([future.result() for future in futures])

    def memory_snapshot(self, candidates):
        snapshots = {device.lstrip("/"): gpu_memory_snapshot(candidates, step, device.lstrip("/"))
                     for device, step in zip(self.devices, self.steps)}
        if len(self.devices) == 1:
            return next(iter(snapshots.values()))
        return snapshots


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checkpoint_digest(prefix):
    prefix = str(prefix)
    files = sorted(Path(prefix).parent.glob(Path(prefix).name + ".*"))
    h = hashlib.sha256()
    items = []
    for path in files:
        part_hash = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                part_hash.update(block)
        part = part_hash.hexdigest()
        items.append({"path": str(path), "sha256": part, "bytes": path.stat().st_size})
        h.update(path.name.encode()); h.update(bytes.fromhex(part))
    return {"sha256": h.hexdigest(), "files": items}


def load_run(run_dir, db_path=DEFAULT_DB):
    run_dir = Path(run_dir)
    requested_db_path = Path(db_path).expanduser()
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    current_identity = locked_artifacts(requested_db_path)
    current_inputs = current_identity["fingerprint"]
    if config.get("config", {}).get("inputs") != current_inputs:
        raise ValueError("checkpoint input DB/mapping/artifact fingerprint differs from current files")
    current_implementation = implementation_fingerprint()
    input_limits = normalize_input_limits(config["config"].get("input_limits"))
    ablation = normalize_ablation(config["config"].get("ablation"))
    validate_inference_implementation(
        config["config"].get("implementation_fingerprint"), current_implementation,
        input_limits=input_limits, ablation=ablation)
    dynamic = {"effective_batch_size", "microbatch_size", "replicas", "precision", "train_step_xla"}
    for key, value in TRAINING_CONFIG.items():
        if key in dynamic:
            continue
        if config.get("config", {}).get(key) != value:
            raise ValueError("checkpoint model/protocol contract differs at {}".format(key))
    tf.keras.mixed_precision.set_global_policy(config["config"].get("precision", "float32"))
    db_path = requested_db_path.resolve(strict=True)
    model, store, word_manifest = make_model(db_path, input_limits, ablation=ablation)
    if Path(store.db_path).resolve(strict=True) != db_path:
        raise ValueError("inference loader opened a different database than the fingerprinted DB")
    sample, _, _ = store.batch("dev", limit=1)
    model(_to_tensors(sample), training=False)
    prefix = tf.train.latest_checkpoint(str(run_dir / "checkpoints"))
    if prefix is None:
        raise ValueError("no TensorFlow checkpoint found")
    ckpt = tf.train.Checkpoint(model=model)
    status = ckpt.restore(prefix)
    status.assert_existing_objects_matched()
    status.expect_partial()  # optimizer slots are intentionally unused for inference
    config["current_database_location"] = current_identity["location"]
    config["inference_implementation_fingerprint"] = current_implementation
    return model, store, prefix, config


def train_did_set(path, expected_database):
    path = Path(path)
    manifest_path = Path(str(path) + ".manifest.json")
    if not manifest_path.is_file():
        raise ValueError("train DID membership provenance manifest is missing: {}".format(manifest_path))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "TRAIN_BEHAVIOR_DID_MEMBERSHIP_BUILT":
        raise ValueError("train DID membership was not built from the full train behaviors stream")
    if int(manifest.get("schema_version", -1)) != 2:
        raise ValueError("train DID membership artifact uses a legacy/incompatible schema")
    if manifest.get("membership_definition") != "unique raw DIDs appearing in train behavior history or impression candidates; no labels used":
        raise ValueError("train DID membership definition is incompatible")
    identity = manifest.get("database_identity", {})
    for key in ("bytes", "sha256", "schema_sha256", "mapping_sha256", "did_mapping_sha256"):
        if identity.get(key) != expected_database.get(key):
            raise ValueError("train DID membership DB identity differs at {}".format(key))
    if manifest.get("did_mapping_sha256") != expected_database.get("did_mapping_sha256"):
        raise ValueError("train DID membership DID mapping checksum differs from the active DB")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim != 1 or arr.dtype != np.int32:
        raise ValueError("train DID membership artifact must be sorted int32 vector")
    if len(arr) and (np.any(arr[1:] <= arr[:-1]) or int(arr[0]) < 2):
        raise ValueError("train DID membership IDs must be sorted, unique, and exclude PAD/UNK")
    if manifest.get("matrix_sha256") != file_sha256(path):
        raise ValueError("train DID membership checksum differs from its provenance manifest")
    return set(map(int, arr))


def predict(run_dir, split="test", profile="test", train_dids_path=None,
            output=None, db_path=DEFAULT_DB,
            batch_size=EXECUTION_CONFIG.evaluation_batch_size, max_candidates=None, replicas=1):
    if batch_size < 1:
        raise ValueError("prediction batch size must be positive")
    if max_candidates is not None and max_candidates < 1:
        raise ValueError("prediction candidate limit must be positive")
    devices = prediction_devices(replicas)
    models = []
    for device in devices:
        with tf.device(device):
            model, replica_store, replica_prefix, replica_config = load_run(run_dir, db_path)
        if not models:
            store, prefix, run_config = replica_store, replica_prefix, replica_config
        elif (replica_prefix != prefix or replica_config["config_sha256"] != run_config["config_sha256"]):
            raise ValueError("checkpoint changed while loading prediction replicas")
        models.append(model)
    compact = isinstance(store, CompactNewsBatchStore)
    text_encoding = "packed_by_did" if compact else "dense"
    print(json.dumps({"prediction_devices": devices, "replicas": replicas,
                      "global_batch_size": batch_size,
                      "text_encoding": text_encoding,
                      "max_batch_size_per_device": (batch_size + replicas - 1) // replicas}), flush=True)
    train_dids = (train_did_set(train_dids_path, run_config["config"]["inputs"]["database"])
                  if train_dids_path else None)
    if split == "test" and profile == "test" and train_dids is None:
        raise ValueError("test candidate masking requires membership built from raw train behavior history and candidates")
    out_path = Path(output or Path(run_dir) / "predictions-{}.csv.gz".format(split))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    count = 0
    batches = 0
    scored = 0
    predictor = None
    first_memory = last_memory = None
    total_candidates = store.count_candidates(split)
    if max_candidates is not None:
        total_candidates = min(total_candidates, int(max_candidates))
    progress = tqdm(total=total_candidates, unit="candidate",
                    desc="predict {}".format(split), dynamic_ncols=True, mininterval=1.0)
    with progress, ExitStack() as resources, gzip.open(tmp, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "impression_id", "candidate_position", "news_id", "probability"])

        def score(shards):
            nonlocal predictor, batches, scored, first_memory, last_memory
            masked = []
            take = 0
            for features, labels, meta in shards:
                if split == "test" and bool(labels["labeled"].any()):
                    raise ValueError("test labels must remain null")
                if split != "test" and not bool(labels["labeled"].all()):
                    raise ValueError("labeled split contains unlabeled rows")
                masked.append(_candidate_mask(features, meta, profile, train_dids))
                take += len(meta)
            if predictor is None:
                predictor = resources.enter_context(ParallelPredictor(models, devices, masked[0]))
            probs = predictor.score_shards(masked) if compact else predictor(masked[0])
            if probs.shape != (take,):
                raise ValueError("prediction returned {} probabilities for {} candidates".format(
                    probs.shape, take))
            if not np.isfinite(probs).all():
                raise ValueError("non-finite probability")
            scored += take
            batches += 1
            progress.update(take)
            if batches == 1 or batches % 500 == 0:
                last_memory = predictor.memory_snapshot(scored)
                if batches == 1:
                    first_memory = last_memory
            return probs

        def dense_scores():
            for features, labels, meta in iter_ordered_batches(store, split, batch_size):
                remaining = total_candidates - scored
                if remaining < len(meta):
                    features = {k: v[:remaining] for k, v in features.items()}
                    labels = {k: v[:remaining] for k, v in labels.items()}
                    meta = meta[:remaining]
                yield meta, labels["click"], score(((features, labels, meta),))
                if scored >= total_candidates:
                    break

        results = (iter_compact_scores(store, split, batch_size, max_candidates, score, replicas=replicas)
                   if compact else dense_scores())
        resources.callback(results.close)
        for meta, _, probs in results:
            writer.writerows(
                (split, row["impression_id"], row["position"], row["news_id"], "{:.9g}".format(float(prob)))
                for row, prob in zip(meta, probs))
            count += len(meta)
    if count != total_candidates:
        raise ValueError("prediction wrote {} candidates, expected {}".format(count, total_candidates))
    os.replace(tmp, out_path)
    ablation = normalize_ablation(run_config["config"].get("ablation"))
    contract = TRAINING_CONFIG if ablation == "full" else {**TRAINING_CONFIG, "ablation": ablation}
    fields = [field for field in TRAINING_CONFIG["field_order"] if field not in REMOVED_FIELDS[ablation]]
    manifest = {"status": "LOCAL_PREDICTIONS_WRITTEN" if max_candidates is None else "PILOT_ONLY_PARTIAL_PREDICTIONS",
                "full_split": max_candidates is None, "split": split,
                "mask_profile": profile, "rows": count, "output": str(out_path),
                "checkpoint_prefix": prefix, "checkpoint": checkpoint_digest(prefix),
                "run_config_sha256": run_config["config_sha256"],
                "input_limits": run_config["config"].get("input_limits"),
                "ablation": ablation,
                "model_contract_sha256": _json_hash(contract),
                "input_artifact_fingerprint": run_config["config"]["inputs"],
                "database_location": run_config.get("current_database_location"),
                "implementation_fingerprint": run_config["config"]["implementation_fingerprint"],
                "inference_implementation_fingerprint": run_config["inference_implementation_fingerprint"],
                "inference_execution": {"mode": "tf.function", "batch_size": batch_size,
                                        "replicas": replicas, "devices": devices,
                                        "text_encoding": text_encoding,
                                        "batch_size_semantics": "global across prediction devices",
                                        "first_memory": first_memory, "last_memory": last_memory},
                "field_order": fields,
                "output_bytes": out_path.stat().st_size,
                "output_sha256": file_sha256(out_path),
                "test_metrics": "unavailable; labels are null" if split == "test" else None,
                "candidate_subsampling": False, "uploaded": False}
    manpath = Path(str(out_path) + ".manifest.json")
    manpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _read_prediction(path):
    stream = gzip.open(path, "rt", encoding="utf-8", newline="")
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["split", "impression_id", "candidate_position", "news_id", "probability"]:
        stream.close()
        raise ValueError("prediction schema mismatch: {}".format(path))
    return stream, reader


def ensemble(inputs, output):
    if len(inputs) < 2:
        raise ValueError("ensemble requires at least two separately trained model outputs")
    sidecars = []
    for path in inputs:
        manifest_path = Path(str(path) + ".manifest.json")
        if not manifest_path.is_file():
            raise ValueError("ensemble input missing prediction manifest: {}".format(manifest_path))
        sidecars.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    if any(m.get("status") != "LOCAL_PREDICTIONS_WRITTEN" or not m.get("full_split") for m in sidecars):
        raise ValueError("ensemble input is not a completed local prediction artifact")
    if len({m.get("checkpoint", {}).get("sha256") for m in sidecars}) != len(sidecars):
        raise ValueError("ensemble inputs must come from distinct model checkpoints")
    if len({json.dumps(m.get("input_artifact_fingerprint"), sort_keys=True) for m in sidecars}) != 1:
        raise ValueError("ensemble input data/mapping fingerprints differ")
    if len({m.get("model_contract_sha256") for m in sidecars}) != 1:
        raise ValueError("ensemble model contracts differ")
    if len({json.dumps(m.get("implementation_fingerprint"), sort_keys=True) for m in sidecars}) != 1:
        raise ValueError("ensemble implementations differ")
    readers = [_read_prediction(p) for p in inputs]
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    rows = 0
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["split", "impression_id", "candidate_position", "news_id", "mean_probability", "rank"])
        current_imp = None
        bucket = []
        sentinels = [object() for _ in readers]
        iterators = [iter(r) for _, r in readers]
        while True:
            records = [next(it, sentinel) for it, sentinel in zip(iterators, sentinels)]
            if all(rec is sentinel for rec, sentinel in zip(records, sentinels)):
                break
            if any(rec is sentinel for rec, sentinel in zip(records, sentinels)):
                raise ValueError("prediction key-set length mismatch")
            keys = [(r["split"], r["impression_id"], int(r["candidate_position"]), r["news_id"]) for r in records]
            if any(key != keys[0] for key in keys[1:]):
                raise ValueError("prediction candidate key mismatch: {}".format(keys))
            probs = [float(r["probability"]) for r in records]
            if not all(np.isfinite(probs)):
                raise ValueError("non-finite ensemble component")
            imp_key = keys[0][:2]
            if current_imp is not None and imp_key != current_imp:
                bucket.sort(key=lambda x: x[0])
                rank_order = sorted(bucket, key=lambda x: (-x[1], x[0]))
                rank_by_pos = {x[0]: rank + 1 for rank, x in enumerate(rank_order)}
                for pos, prob, key in bucket:
                    writer.writerow([key[0], key[1], pos, key[3], "{:.9g}".format(prob), rank_by_pos[pos]])
                rows += len(bucket); bucket = []
            current_imp = imp_key
            bucket.append((keys[0][2], float(np.mean(probs)), keys[0]))
        if bucket:
            bucket.sort(key=lambda x: x[0])
            rank_order = sorted(bucket, key=lambda x: (-x[1], x[0]))
            rank_by_pos = {x[0]: rank + 1 for rank, x in enumerate(rank_order)}
            for pos, prob, key in bucket:
                writer.writerow([key[0], key[1], pos, key[3], "{:.9g}".format(prob), rank_by_pos[pos]])
            rows += len(bucket)
    for stream, _ in readers:
        stream.close()
    os.replace(tmp, out)
    manifest = {"status": "LOCAL_MEAN_PROBABILITY_ENSEMBLE", "model_count": len(inputs),
                "inputs": [str(x) for x in inputs], "rows": rows,
                "input_checkpoints": [m["checkpoint"]["sha256"] for m in sidecars],
                "model_contract_sha256": sidecars[0]["model_contract_sha256"],
                "implementation_fingerprint": sidecars[0]["implementation_fingerprint"],
                "input_artifact_fingerprint": sidecars[0]["input_artifact_fingerprint"],
                "key": ["split", "impression_id", "candidate_position", "news_id"],
                "rank_tie_break": "candidate_position ascending", "output": str(out), "uploaded": False}
    manifest["output_bytes"] = out.stat().st_size
    manifest["output_sha256"] = file_sha256(out)
    Path(str(out) + ".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _prediction_sidecars(inputs):
    sidecars = []
    for value in inputs:
        path = Path(value)
        manifest_path = Path(str(path) + ".manifest.json")
        if not path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError("prediction or manifest is missing: {}".format(path))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "LOCAL_PREDICTIONS_WRITTEN"
                or not manifest.get("full_split")
                or manifest.get("split") != "test"):
            raise ValueError("submission requires completed full-test predictions: {}".format(path))
        if manifest.get("output_sha256") != file_sha256(path):
            raise ValueError("prediction checksum differs from its manifest: {}".format(path))
        sidecars.append(manifest)
    if len({m["checkpoint"]["sha256"] for m in sidecars}) != len(sidecars):
        raise ValueError("submission inputs must use distinct checkpoints")
    for key in ("model_contract_sha256", "input_artifact_fingerprint", "implementation_fingerprint"):
        values = {json.dumps(m.get(key), sort_keys=True) for m in sidecars}
        if len(values) != 1:
            raise ValueError("submission inputs differ at {}".format(key))
    return sidecars


def submission(inputs, output, db_path=DEFAULT_DB):
    """Create a deterministic CodaLab ZIP from one or more full-test predictions."""
    if not inputs:
        raise ValueError("submission requires at least one prediction input")
    inputs = [Path(value) for value in inputs]
    sidecars = _prediction_sidecars(inputs)
    database = locked_artifacts(db_path)
    expected_inputs = sidecars[0]["input_artifact_fingerprint"]
    if database["fingerprint"] != expected_inputs:
        raise ValueError("submission database/artifact fingerprint differs from prediction inputs")

    readers = [_read_prediction(path) for path in inputs]
    streams = [stream for stream, _ in readers]
    iterators = [iter(reader) for _, reader in readers]
    sentinels = [object() for _ in iterators]
    store = make_batch_store(db_path)
    expected_rows = store.iter_submission_keys("test")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text_path = output.parent / (output.name + ".prediction.txt.tmp")
    impression_count = candidate_count = 0
    current_impression = None
    bucket = []

    def write_bucket(stream, impression_id, rows):
        nonlocal impression_count
        if not rows:
            return
        stream.write(format_impression_line(impression_id, rows))
        impression_count += 1

    try:
        with text_path.open("w", encoding="utf-8", newline="\n") as target:
            for expected in expected_rows:
                records = [next(iterator, sentinel)
                           for iterator, sentinel in zip(iterators, sentinels)]
                if any(record is sentinel for record, sentinel in zip(records, sentinels)):
                    raise ValueError("prediction stream ended before the test candidate stream")
                keys = [
                    (record["split"], record["impression_id"],
                     int(record["candidate_position"]), record["news_id"] or None)
                    for record in records
                ]
                if any(key != keys[0] for key in keys[1:]):
                    raise ValueError("prediction candidate key mismatch: {}".format(keys))
                expected_key = ("test", str(expected[0]), int(expected[1]), expected[2])
                if keys[0] != expected_key:
                    raise ValueError("prediction order/key differs from raw test order: {} != {}".format(
                        keys[0], expected_key))
                probabilities = [float(record["probability"]) for record in records]
                if not all(np.isfinite(probabilities)):
                    raise ValueError("submission prediction contains non-finite probability")
                impression_id = str(expected[0])
                if current_impression is not None and impression_id != current_impression:
                    write_bucket(target, current_impression, bucket)
                    bucket = []
                current_impression = impression_id
                bucket.append((int(expected[1]), float(np.mean(probabilities))))
                candidate_count += 1
            if current_impression is not None:
                write_bucket(target, current_impression, bucket)
            leftovers = [next(iterator, sentinel)
                         for iterator, sentinel in zip(iterators, sentinels)]
            if any(record is not sentinel for record, sentinel in zip(leftovers, sentinels)):
                raise ValueError("prediction stream contains rows beyond the test candidate stream")

        write_submission_zip(text_path, output)
    finally:
        for stream in streams:
            stream.close()
        text_path.unlink(missing_ok=True)

    manifest = {
        "status": "CODALAB_MIND_SUBMISSION_READY",
        "output": str(output),
        "output_bytes": output.stat().st_size,
        "output_sha256": file_sha256(output),
        "archive_members": ["prediction.txt"],
        "model_count": len(inputs),
        "prediction_inputs": [str(path) for path in inputs],
        "prediction_sha256": [file_sha256(path) for path in inputs],
        "checkpoint_sha256": [manifest["checkpoint"]["sha256"] for manifest in sidecars],
        "impressions": impression_count,
        "candidates": candidate_count,
        "rank_start": 1,
        "rank_tie_break": "candidate_position ascending",
        "database_identity": database["fingerprint"]["database"],
    }
    Path(str(output) + ".manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
