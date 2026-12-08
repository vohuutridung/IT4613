#!/usr/bin/env python3
"""Run the full MIND cold-start analysis in one or several Kaggle notebooks."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PREPARED = "/kaggle/input/datasets/vhutrdng/microsoft-news-dataset/prepared_v3"
DEFAULT_OUTPUT = "/kaggle/working/it4613-cold-start"
DEFAULT_RUNTIME = "/kaggle/temp/it4613-cold-start-runtime"
PART_MARKER = "it4613-cold-start-part.json"
# Spread the four E4 models across shards. Preserve order within each shard.
MODELS = (
    "full", "wo-user-id", "wo-din", "wo-pairwise", "wo-news-id",
    "wo-entity", "wo-abstract", "wo-title", "wo-category",
)


def part_name(part, shards):
    return f"part-{part:02d}-of-{shards:02d}"


def part_models(part, shards):
    return list(MODELS[part - 1::shards])


def descriptor(args, part):
    return {"part": part, "shards": args.shards, "models": part_models(part, args.shards),
            "partition": args.partition, "seed": args.seed,
            "dev_impressions": args.dev_impressions, "history_impressions": args.history_impressions,
            "history_min_length": args.history_min_length}


def run(command, log_path, *, dry_run):
    command = [str(arg) for arg in command]
    printable = shlex.join(command)
    print(f"[COMMAND] {printable}", flush=True)
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"[COMMAND] {printable}\n")
        with subprocess.Popen(command, cwd=ROOT, env=env, text=True, bufsize=1,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            status = process.wait()
        if status != 0:
            raise SystemExit(f"Command exited with status {status}. Log: {log_path}")


def discovered_parts(args, part=None):
    """Find matching completed shards in notebook outputs or attached datasets."""
    if not args.input_root.is_dir():
        return []
    found = []
    for marker in sorted(args.input_root.rglob(PART_MARKER)):
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        index = metadata.get("part")
        if isinstance(index, int) and 1 <= index <= args.shards and (part is None or index == part):
            if metadata == descriptor(args, index):
                found.append((index, marker.parent.resolve()))
    return found


def copy_cached_scores(roots, target, models):
    """Make the new notebook output self-contained when resuming elsewhere."""
    for model in models:
        destination = target / "scores" / model
        for root in roots:
            source = root / "scores" / model
            if not source.is_dir() or source.resolve() == destination.resolve():
                continue
            for score in sorted(source.glob("dev-*.npy")):
                manifest = score.with_suffix(".json")
                if not manifest.is_file():
                    continue
                copy = destination / score.name
                copied_manifest = copy.with_suffix(".json")
                if copy.is_file() and copied_manifest.is_file():
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                for src, dst in ((score, copy), (manifest, copied_manifest)):
                    temporary = dst.with_suffix(dst.suffix + ".copying")
                    shutil.copyfile(src, temporary)
                    temporary.replace(dst)
                print(f"[REUSED] {model}/{score.name} from {root}", flush=True)


def predict(args, part):
    name = part_name(part, args.shards)
    output = args.output_dir / name
    models = part_models(part, args.shards)
    if args.run_root:
        source = ["--cold-run-root", args.run_root]
    else:
        source = ["--hf-repo", args.hf_repo, "--hf-folder", args.hf_folder,
                  "--cold-full-hf-folder", args.full_folder, "--hf-revision", args.hf_revision]
    cmd = ["bash", ROOT / "deployment/kaggle/run.sh", "--mode", "cold-start-predict", *source,
           "--prepared-root", args.prepared_root, "--work-root", args.runtime_dir / name,
           "--output", output, "--partition", args.partition, "--seed", args.seed,
           "--cold-phase", "both", "--cold-dev-impressions", args.dev_impressions,
           "--cold-history-impressions", args.history_impressions,
           "--cold-history-min-length", args.history_min_length,
           "--predict-batch-size", args.batch_size, "--predict-replicas", args.replicas]
    for model in models:
        cmd.extend(("--cold-variant", model))
    print(f"[PART] {name} {' '.join(models)}", flush=True)
    if args.dry_run:
        run([*cmd, "--dry-run"], output / "predict.log", dry_run=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".part.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        discovered = [root for _, root in discovered_parts(args, part)]
        copy_cached_scores([*args.reuse_dir, *discovered], output, models)
        run(cmd, output / "predict.log", dry_run=False)
        marker = output / PART_MARKER
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(descriptor(args, part), indent=2) + "\n", encoding="utf-8")
        temporary.replace(marker)
    print(f"[PART COMPLETE] {output}", flush=True)


def stats(args):
    output = args.output_dir / "report"
    run([sys.executable, "-u", "-m", "mind_news_metadata.cold_start", "stats",
         "--prepared-root", args.prepared_root, "--output-dir", output],
        output / "stats.log", dry_run=args.dry_run)


def analyze(args):
    output = args.output_dir / "report"
    if not (output / "E0-dataset-statistics.json").is_file():
        stats(args)
    roots = list(args.reuse_dir)
    present = set()
    for index in range(1, args.shards + 1):
        candidate = args.output_dir / part_name(index, args.shards)
        if (candidate / "scores").is_dir():
            roots.append(candidate)
            present.add(index)
    for index, root in discovered_parts(args):
        roots.append(root)
        present.add(index)
    missing = [part_name(i, args.shards) for i in range(1, args.shards + 1) if i not in present]
    if missing and not args.dry_run:
        print(f"[PARTS NOT LOCATED] {', '.join(missing)}. Attach notebook outputs or pass --reuse-dir.",
              flush=True)
    cmd = [sys.executable, "-u", "-m", "mind_news_metadata.cold_start", "analyze",
           "--prepared-root", args.prepared_root, "--output-dir", output,
           "--seed", args.seed, "--dev-impressions", args.dev_impressions,
           "--history-impressions", args.history_impressions, "--history-min-length", args.history_min_length]
    for root in dict.fromkeys(roots):
        print(f"[SCORE SOURCE] {root}", flush=True)
        cmd.extend(("--reuse-dir", root))
    if args.allow_incomplete:
        cmd.append("--allow-incomplete")
    run(cmd, output / "analysis.log", dry_run=args.dry_run)
    if not args.dry_run:
        print(f"[REPORT] {output / 'metrics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "stats", "predict", "analyze", "all"))
    parser.add_argument("--shards", type=int, help="number of GPU notebooks (default: 3; 1 for all)")
    parser.add_argument("--part", type=int, help="1-based GPU notebook index for predict")
    parser.add_argument("--prepared-root", type=Path, default=Path(DEFAULT_PREPARED))
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--runtime-dir", type=Path, default=Path(DEFAULT_RUNTIME))
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"),
                        help="search attached outputs here for completed parts")
    parser.add_argument("--reuse-dir", type=Path, action="append", default=[],
                        help="directory containing scores/ from an earlier notebook or launch")
    parser.add_argument("--hf-repo", default="vohuutridung/IT4613-HGY")
    parser.add_argument("--hf-folder", default="tf_0412/ablations")
    parser.add_argument("--full-folder", default="tf_0412/partition-0")
    parser.add_argument("--hf-revision", default="main")
    parser.add_argument("--run-root", type=Path, help="use completed local recommendation_runs")
    parser.add_argument("--partition", type=int, choices=range(5), default=0)
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--dev-impressions", type=int, default=0)
    parser.add_argument("--history-impressions", type=int, default=20_000)
    parser.add_argument("--history-min-length", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2048, help="global batch over both GPUs")
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--allow-incomplete", action="store_true", help="analyze available results")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    args = parser.parse_args()

    if args.shards is None:
        args.shards = 1 if args.stage == "all" else 3
    if not 1 <= args.shards <= len(MODELS):
        parser.error(f"--shards must be between 1 and {len(MODELS)}")
    if args.stage == "predict":
        if args.part is None or not 1 <= args.part <= args.shards:
            parser.error("predict requires 1 <= --part <= --shards")
    elif args.part is not None:
        parser.error("--part is only used with predict")
    if args.stage == "all" and args.shards != 1:
        parser.error("all uses one notebook; run predict separately for each part to distribute work")
    if min(args.replicas, args.batch_size) < 1 or args.batch_size < args.replicas:
        parser.error("prediction batch size must be at least the positive replica count")
    if min(args.dev_impressions, args.history_impressions, args.history_min_length, args.seed) < 0:
        parser.error("selection sizes and seed must be nonnegative")
    for key in ("prepared_root", "output_dir", "runtime_dir", "input_root", "run_root"):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.expanduser().resolve())
    args.reuse_dir = [path.expanduser().resolve() for path in args.reuse_dir]

    if args.stage == "plan":
        for index in range(1, args.shards + 1):
            print(f"{part_name(index, args.shards)}  {' '.join(part_models(index, args.shards))}")
    elif args.stage == "predict":
        predict(args, args.part)
    elif args.stage == "stats":
        stats(args)
    elif args.stage == "analyze":
        analyze(args)
    else:
        stats(args)
        predict(args, 1)
        analyze(args)


if __name__ == "__main__":
    main()
