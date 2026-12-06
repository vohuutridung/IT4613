#!/usr/bin/env python3
"""Build MIND test submission ZIPs from five cached predictions."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from contextlib import ExitStack
from itertools import combinations, zip_longest
from pathlib import Path, PurePosixPath


PARTITIONS = tuple(range(5))
COMBINATIONS = tuple(
    combo for size in range(1, len(PARTITIONS) + 1) for combo in combinations(PARTITIONS, size)
)
PREDICTIONS = tuple(f"model-{part}-test.csv.gz" for part in PARTITIONS)
KEYS = ["split", "impression_id", "candidate_position", "news_id"]


def combination_id(combo):
    return "-".join(f"p{part}" for part in combo)


def download_predictions(repo, folder, revision, cache_dir):
    from huggingface_hub import HfApi, snapshot_download

    folder = PurePosixPath(folder)
    if folder.is_absolute() or ".." in folder.parts or str(folder) == "." or any(
            char in str(folder) for char in "*?[]"):
        raise ValueError("--hf-folder must be a relative Hub folder without globs")
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    commit = api.model_info(repo, revision=revision).sha
    if not commit:
        raise ValueError(f"Cannot resolve {repo}@{revision}")
    files = [f"{folder}/{name}{suffix}" for name in PREDICTIONS
             for suffix in ("", ".manifest.json")]
    missing = set(files) - set(api.list_repo_files(repo, revision=commit, repo_type="model"))
    if missing:
        raise ValueError(f"Files missing from {repo}/{folder}@{commit}. Verify the upload is committed: "
                         + ", ".join(sorted(missing)))
    print(f"Downloading {len(files)} files from {repo}/{folder}@{commit}", flush=True)
    root = snapshot_download(repo, repo_type="model", revision=commit, token=token,
                             allow_patterns=files, local_dir=cache_dir, max_workers=3)
    return Path(root).joinpath(folder)


def verify_predictions(paths):
    sidecars = [path.with_name(path.name + ".manifest.json") for path in paths]
    missing = [str(path) for path in [*paths, *sidecars] if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing prediction files: " + ", ".join(missing))

    manifests = []
    for part, path, sidecar in zip(PARTITIONS, paths, sidecars, strict=True):
        manifest = json.loads(sidecar.read_text(encoding="utf-8"))
        if (manifest.get("status") != "LOCAL_PREDICTIONS_WRITTEN"
                or manifest.get("full_split") is not True or manifest.get("split") != "test"
                or manifest.get("mask_profile") != "test" or manifest.get("candidate_subsampling")):
            raise ValueError(f"{path.name} is not a complete official-test prediction")
        prefix = manifest["checkpoint_prefix"]
        saved_partitions = re.findall(r"(?:^|/)partition-(\d+)(?=/|$)", prefix)
        if saved_partitions and int(saved_partitions[-1]) != part:
            raise ValueError(f"{path.name} points to the wrong partition: {prefix}")
        if path.stat().st_size != manifest["output_bytes"]:
            raise ValueError(f"File size mismatch: {path.name}")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["output_sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path.name}")
        manifests.append(manifest)
        print(f"Verified {path.name} ({manifest['rows']:,} rows)", flush=True)

    if len({manifest["checkpoint"]["sha256"] for manifest in manifests}) != len(PARTITIONS):
        raise ValueError("The five predictions must come from distinct checkpoints")
    for key in ("rows", "input_artifact_fingerprint", "model_contract_sha256",
                "implementation_fingerprint", "input_limits"):
        if any(manifest.get(key) != manifests[0].get(key) for manifest in manifests[1:]):
            raise ValueError(f"Prediction manifests disagree on {key}")
    if manifests[0]["rows"] <= 0:
        raise ValueError("The prediction manifests declare an empty test split")
    return manifests


def read_blocks(paths, chunk_rows):
    import numpy as np
    import pandas as pd

    dtypes = dict.fromkeys(KEYS, str)
    dtypes.update(candidate_position=np.int64, probability=np.float64)
    carry = None
    with ExitStack() as stack:
        readers = [stack.enter_context(pd.read_csv(
            path, dtype=dtypes, keep_default_na=False, float_precision="round_trip",
            chunksize=chunk_rows)) for path in paths]
        for batches in zip_longest(*readers):
            if any(batch is None for batch in batches):
                raise ValueError("Prediction streams contain different numbers of rows")
            if any(list(batch.columns) != [*KEYS, "probability"] for batch in batches):
                raise ValueError("Unexpected prediction CSV header")
            first = batches[0]
            first_keys = first[KEYS]
            if any(not first_keys.equals(batch[KEYS]) for batch in batches[1:]):
                raise ValueError("Predictions disagree on candidate order or keys")
            if first.empty:
                continue
            if not first["split"].eq("test").all() or first["impression_id"].eq("").any():
                raise ValueError("Expected test rows with nonempty impression IDs")
            scores = np.column_stack([batch["probability"].to_numpy() for batch in batches])
            if not (np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1):
                raise ValueError("Invalid test probabilities")
            block = (first["impression_id"].to_numpy(), first["candidate_position"].to_numpy(), scores)
            if carry is not None:
                block = tuple(np.concatenate((previous, current))
                              for previous, current in zip(carry, block, strict=True))
            ids = block[0]
            changes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
            stop = int(changes[-1]) if changes.size else 0
            if stop:
                yield tuple(values[:stop] for values in block)
            carry = tuple(values[stop:].copy() for values in block)
    if carry is not None:
        yield carry


def impression_layout(ids, positions):
    import numpy as np

    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(ids)]
    lengths = ends - starts
    offsets = np.repeat(starts, lengths)
    if not np.array_equal(positions, np.arange(len(ids)) - offsets):
        raise ValueError("Prediction candidate positions must be contiguous within each impression")
    return starts, ends, offsets


def prediction_text(ids, starts, ends, offsets, scores):
    import numpy as np

    # Stable sorting preserves ascending candidate position when probabilities tie.
    order = np.lexsort((-scores, offsets))
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(order)) - offsets + 1
    return "".join(f"{ids[start]} [{','.join(map(str, ranks[start:end].tolist()))}]\n"
                   for start, end in zip(starts, ends, strict=True)).encode("utf-8")


def build_submissions(prediction_dir, output_dir, chunk_rows):
    paths = [prediction_dir / name for name in PREDICTIONS]
    manifests = verify_predictions(paths)
    rows_expected = manifests[0]["rows"]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = 0
    next_log = 0
    seen_impressions = set()
    names = [combination_id(combo) + ".zip" for combo in COMBINATIONS]
    print(f"Creating {len(names)} submissions in one pass over the test CSVs", flush=True)
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".submissions-") as tmp:
        tmp_path = Path(tmp)
        with ExitStack() as stack:
            streams = []
            for name in names:
                archive = stack.enter_context(zipfile.ZipFile(
                    tmp_path / name, "w", zipfile.ZIP_DEFLATED, compresslevel=3))
                streams.append(stack.enter_context(archive.open("prediction.txt", "w", force_zip64=True)))
            for ids, positions, probabilities in read_blocks(paths, chunk_rows):
                rows += len(ids)
                if rows > rows_expected:
                    raise ValueError(f"Test candidates exceed the {rows_expected:,} rows declared in manifests")
                starts, ends, offsets = impression_layout(ids, positions)
                previous_count = len(seen_impressions)
                seen_impressions.update(ids[starts].tolist())
                if len(seen_impressions) != previous_count + len(starts):
                    raise ValueError("An impression appears in more than one prediction group")
                for combo, stream in zip(COMBINATIONS, streams, strict=True):
                    if len(combo) == 1:
                        scores = probabilities[:, combo[0]]
                    else:
                        scores = probabilities[:, combo].mean(axis=1)
                    stream.write(prediction_text(ids, starts, ends, offsets, scores))
                if rows >= next_log or rows == rows_expected:
                    print(f"Ranked {rows:,}/{rows_expected:,} candidates, "
                          f"{len(seen_impressions):,} impressions", flush=True)
                    next_log = rows + 1_000_000
        if rows != rows_expected:
            raise ValueError(f"Read {rows:,} test candidates but manifests declare {rows_expected:,}")
        for name in names:
            (tmp_path / name).replace(output_dir / name)
    print(f"Wrote {len(names)} ZIPs to {output_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-repo")
    source.add_argument("--prediction-dir", type=Path)
    parser.add_argument("--hf-folder", default="pred_tf0412")
    parser.add_argument("--hf-revision", default="main")
    parser.add_argument("--cache-dir", type=Path, default=Path(tempfile.gettempdir()) / "mind15-predictions")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=250_000)
    args = parser.parse_args()
    if args.chunk_rows <= 0:
        parser.error("--chunk-rows must be positive")
    directory = args.prediction_dir
    if args.hf_repo:
        directory = download_predictions(args.hf_repo, args.hf_folder, args.hf_revision, args.cache_dir)
    build_submissions(directory, args.output_dir, args.chunk_rows)


if __name__ == "__main__":
    main()
