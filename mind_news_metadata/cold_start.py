"""CPU statistics and Codabench-compatible cohort metrics for prepared MIND v3."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .ablations import REMOVED_FIELDS
from .batch_data import UNK_ID
from .compact_data import CompactNewsBatchStore


SPLITS = ("train", "dev", "test")
MODELS = tuple(REMOVED_FIELDS)
NEWS_MODELS = ("full", "wo-news-id", "wo-title", "wo-abstract", "wo-entity", "wo-category", "wo-din")
HISTORY_MODELS = ("full", "wo-user-id", "wo-din", "wo-pairwise")
HISTORY_CAPS = (0, 1, 5, 10, 20, 50, 100)
HISTORY_EDGES = (0, 5, 10, 20, 50, 100)
HISTORY_GROUPS = ("0", "1-5", "6-10", "11-20", "21-50", "51-100", ">100")
USER_GROUPS = ("warm", "cold")
JOINT_GROUPS = ("warm", "user_cold", "news_cold", "double_cold")
METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))
IDEAL_DCG = np.r_[0.0, np.cumsum(DISCOUNTS)]
CHUNK_IMPRESSIONS = 4096
PROTOCOL = "mind-cold-start-v1"


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_name(path.name + ".tmp")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@dataclass
class Selection:
    """Complete impressions in source order, with offsets into their score array."""

    data: dict
    impressions: np.ndarray

    def __post_init__(self):
        offsets = self.data["candidate_offsets"]
        self.starts = offsets[self.impressions]
        self.lengths = offsets[self.impressions + 1] - self.starts
        self.offsets = np.r_[0, np.cumsum(self.lengths, dtype=np.int64)]
        self.history_lengths = (
            self.data["history_offsets"][self.impressions + 1]
            - self.data["history_offsets"][self.impressions]
        )

    @property
    def rows(self):
        return int(self.offsets[-1])

    @property
    def fingerprint(self):
        return hashlib.sha256(self.impressions.astype("<i8", copy=False).tobytes()).hexdigest()

    def indexes(self, start, stop):
        indexes = np.arange(start, stop)
        groups = np.searchsorted(self.offsets, indexes, side="right") - 1
        candidates = indexes - self.offsets[groups] + self.starts[groups]
        return candidates, self.impressions[groups]

    def sample(self, count, seed, min_history=0):
        eligible = self.impressions[self.history_lengths >= min_history]
        if count and count < len(eligible):
            eligible = np.sort(np.random.default_rng(seed).choice(eligible, count, replace=False))
        if not len(eligible):
            raise ValueError(f"No eligible impressions with history length >= {min_history}")
        return Selection(self.data, eligible)


class Dataset:
    def __init__(self, root):
        self.store = CompactNewsBatchStore(root)
        self.root = self.store.root
        self.identity = self.store.manifest["identity"]["sha256"]
        sizes = self.store.layout["vocab"]["sizes"]
        membership = self.root / "membership/train_did_membership.npy"
        provenance = json.loads(Path(str(membership) + ".manifest.json").read_text(encoding="utf-8"))
        train_news = np.load(membership, allow_pickle=False)
        if (provenance["database_identity"]["sha256"] != self.identity
                or provenance["did_mapping_sha256"] != self.store.manifest["identity"]["did_mapping_sha256"]
                or provenance["matrix_sha256"] != sha256_file(membership)
                or train_news.ndim != 1 or train_news.dtype != np.int32
                or np.any((train_news < 2) | (train_news >= sizes["did"]))
                or np.any(train_news[1:] <= train_news[:-1])):
            raise ValueError("Train News ID membership does not match the prepared bundle")
        self.seen_news = np.zeros(sizes["did"], dtype=bool)
        self.seen_news[train_news] = True
        self.seen_users = np.zeros(sizes["uid"], dtype=bool)
        self.seen_users[self.store._split("train")["uid"]] = True
        self.seen_users[:2] = False

    def split(self, name):
        data = self.store._split(name)
        return Selection(data, np.arange(len(data["uid"]), dtype=np.int64))

    def dev_selections(self, args):
        dev = self.split("dev").sample(args.dev_impressions, args.seed)
        return dev, dev.sample(args.history_impressions, args.seed, args.history_min_length)


class SelectedDev:
    """Present a whole-impression selection to the existing packed score iterator."""

    def __init__(self, store, selection, dataset, cap):
        self.store = store
        self.selection = selection
        self.dataset = dataset
        self.trained_cap = store._history_limit
        # Cap before building history DIDs, categories, text and entities.
        limits = (self.trained_cap, cap)
        store._history_limit = min((limit for limit in limits if limit is not None), default=None)

    def count_candidates(self, split):
        return self.selection.rows

    def select_candidates(self, split, limit, offset):
        return self.selection.indexes(offset, offset + limit)

    def history_lengths(self, split, impressions):
        return self.store.history_lengths(split, impressions)

    def batch_selection(self, split, candidates, impressions, *, packed_text):
        features, labels, _ = self.store.batch_selection(
            split, candidates, impressions, include_metadata=False, packed_text=packed_text)
        # The packed content lookup already used the original DID.
        did = features["did"]
        uid = features["uid"]
        features["did"] = np.where(self.dataset.seen_news[did], did, UNK_ID)
        features["uid"] = np.where(self.dataset.seen_users[uid], uid, UNK_ID)
        return features, labels, [None] * len(candidates)

    def close(self):
        self.store._history_limit = self.trained_cap


def affected_sample(sample, cap, input_limits):
    trained_cap = (input_limits or {}).get("max_history")
    changed = sample.history_lengths > cap
    if trained_cap is not None and trained_cap <= cap:
        changed[:] = False
    return Selection(sample.data, sample.impressions[changed]), changed


def grouped_ranks(labels, scores, groups, size):
    """Group-local ranks, with canonical candidate order breaking score ties."""
    order = np.lexsort((-scores, groups))
    group = groups[order]
    total = np.bincount(group, minlength=size)
    starts = np.cumsum(total) - total
    ranks = np.arange(len(order)) - starts[group] + 1
    positive = labels[order] == 1
    p_group = group[positive]
    p_rank = ranks[positive]
    positives = np.bincount(p_group, minlength=size)
    negatives = total - positives
    valid = (positives > 0) & (negatives > 0)
    metrics = np.zeros((size, len(METRICS)), dtype=np.float64)
    p, n = positives[valid], negatives[valid]
    sum_positive_ranks = np.bincount(p_group, weights=p_rank, minlength=size)
    metrics[valid, 0] = (p * n + p * (p + 1) / 2 - sum_positive_ranks[valid]) / (p * n)
    reciprocal = np.bincount(p_group, weights=1 / p_rank, minlength=size)
    metrics[valid, 1] = reciprocal[valid] / p
    for col, k in enumerate((5, 10), start=2):
        top = p_rank <= k
        dcg = np.bincount(p_group[top], weights=DISCOUNTS[p_rank[top] - 1], minlength=size)
        metrics[valid, col] = dcg[valid] / IDEAL_DCG[np.minimum(p, k)]
    return total, positives, valid, metrics


class Cohorts:
    def __init__(self):
        self.totals = {}

    def add(self, name, result, keep=None):
        total, positives, valid, metrics = result
        if keep is not None:
            total, positives, valid, metrics = total[keep], positives[keep], valid[keep], metrics[keep]
        counts, sums = self.totals.setdefault(name, (np.zeros(5, dtype=np.int64), np.zeros(4)))
        counts += (len(total), np.count_nonzero(total), total.sum(), positives.sum(), valid.sum())
        sums += metrics.sum(axis=0)

    def rows(self, **fields):
        for name, (counts, sums) in self.totals.items():
            impressions, present, candidates, positives, valid = map(int, counts)
            yield {**fields, "group": name, "impressions": impressions,
                   "impressions_with_candidates": present, "candidates": candidates,
                   "positives": positives, "negatives": candidates - positives,
                   "valid_impressions": valid, "excluded_single_label_impressions": present - valid,
                   **{key: float(v / valid) if valid else None for key, v in zip(METRICS, sums)}}


def iter_eval_chunks(dataset, selection):
    data = selection.data
    for start in range(0, len(selection.impressions), CHUNK_IMPRESSIONS):
        stop = min(start + CHUNK_IMPRESSIONS, len(selection.impressions))
        score_slice = slice(int(selection.offsets[start]), int(selection.offsets[stop]))
        impression_slice = slice(start, stop)
        candidates, _ = selection.indexes(score_slice.start, score_slice.stop)
        users = data["uid"][selection.impressions[impression_slice]]
        labels = data["click"][candidates]
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("Metric calculation needs binary labels on all selected candidates")
        yield (impression_slice, score_slice, labels,
               np.repeat(np.arange(stop - start), selection.lengths[impression_slice]),
               ~dataset.seen_users[users], ~dataset.seen_news[data["candidate_did"][candidates]])


def measure_base(dataset, dev, scores, model, log):
    outputs = {name: Cohorts() for name in ("dev", "E1", "E2", "E3", "E5")}
    durations = dict.fromkeys(("shared", "E1", "E2", "E3", "E5"), 0.0)
    started = next_progress = time.monotonic()
    for impressions, rows, labels, groups, user_cold, news_cold in iter_eval_chunks(dataset, dev):
        size = len(user_cold)
        tick = time.monotonic()
        result = grouped_ranks(labels, scores[rows], groups, size)
        outputs["dev"].add("all", result)
        durations["shared"] += time.monotonic() - tick

        tick = time.monotonic()
        for cold, name in enumerate(USER_GROUPS):
            outputs["E2"].add(name, result, user_cold == cold)
        durations["E2"] += time.monotonic() - tick

        tick = time.monotonic()
        bins = np.searchsorted(HISTORY_EDGES, dev.history_lengths[impressions])
        for index, name in enumerate(HISTORY_GROUPS):
            outputs["E3"].add(name, result, bins == index)
        durations["E3"] += time.monotonic() - tick

        for cold, name in enumerate(USER_GROUPS):
            tick = time.monotonic()
            keep = news_cold == cold
            cohort = grouped_ranks(labels[keep], scores[rows][keep], groups[keep], size)
            outputs["E1"].add(name, cohort)
            durations["E1"] += time.monotonic() - tick
            joint_tick = time.monotonic()
            for user in range(2):
                outputs["E5"].add(JOINT_GROUPS[2 * cold + user], cohort, user_cold == user)
            durations["E5"] += time.monotonic() - joint_tick
        now = time.monotonic()
        if now >= next_progress or rows.stop == dev.rows:
            log.emit("PROGRESS", stage="base-analysis", model=model,
                     candidates=rows.stop, total=dev.rows, elapsed_seconds=round(now - started, 1))
            next_progress = now + 30
    return {name: list(values.rows(model=model)) for name, values in outputs.items()}, durations


def measure_history(dataset, selection, scores, model, cap, trained_history_cap):
    cohorts = Cohorts()
    lengths = selection.history_lengths
    effective = lengths if trained_history_cap is None else np.minimum(lengths, trained_history_cap)
    if cap is not None:
        effective = np.minimum(effective, cap)
    clipped = effective < (lengths if trained_history_cap is None else np.minimum(lengths, trained_history_cap))
    support = {}
    for impressions, rows, labels, groups, user_cold, _ in iter_eval_chunks(dataset, selection):
        result = grouped_ranks(labels, scores[rows], groups, len(user_cold))
        local_lengths = lengths[impressions]
        all_rows = np.ones(len(user_cold), dtype=bool)
        for name, keep in (("all", all_rows), ("warm_user", ~user_cold), ("cold_user", user_cold),
                           ("history_ge_100", local_lengths >= 100), ("history_gt_100", local_lengths > 100)):
            cohorts.add(name, result, keep)
            count, total = support.get(name, (0, 0))
            support[name] = (count + int(clipped[impressions][keep].sum()),
                             total + int(effective[impressions][keep].sum()))
    result = list(cohorts.rows(model=model, history_cap="Full" if cap is None else cap))
    for row in result:
        clipped_count, effective_sum = support[row["group"]]
        row["impressions_shortened"] = clipped_count
        row["mean_history_supplied"] = effective_sum / row["impressions"] if row["impressions"] else None
    return result


def counts_by_group(groups, select, size):
    return np.bincount(groups[select], minlength=size)


def dataset_stats(dataset, output, log):
    split_rows, groups_rows = [], []
    for split in SPLITS:
        with log.stage("E0", split=split):
            selection = dataset.split(split)
            data = selection.data
            uids = data["uid"]
            candidate_dids = data["candidate_did"]
            unique_users = np.unique(uids)
            unique_candidate_news = np.unique(candidate_dids)
            # Union of candidate and history news without sorting the full history stream.
            all_news = np.zeros_like(dataset.seen_news)
            all_news[unique_candidate_news] = True
            all_news[data["history_did"]] = True
            n_impressions = len(uids)
            cold_users = ~dataset.seen_users[uids]
            cold_counts = dict.fromkeys(JOINT_GROUPS, 0)
            stats = {}
            next_progress = time.monotonic()
            for start in range(0, n_impressions, CHUNK_IMPRESSIONS):
                stop = min(start + CHUNK_IMPRESSIONS, n_impressions)
                size = stop - start
                sl = slice(selection.offsets[start], selection.offsets[stop])
                groups = np.repeat(np.arange(size), selection.lengths[start:stop])
                labels = data["click"][sl]
                news_cold = ~dataset.seen_news[candidate_dids[sl]]
                users_cold = cold_users[start:stop]
                history_bins = np.searchsorted(HISTORY_EDGES, selection.history_lengths[start:stop])
                for name, keep in (("all", np.ones(len(labels), dtype=bool)),
                                   ("warm_news", ~news_cold), ("cold_news", news_cold)):
                    total = counts_by_group(groups, keep, size)
                    pos = counts_by_group(groups, keep & (labels == 1), size)
                    neg = counts_by_group(groups, keep & (labels == 0), size)
                    eligible = np.ones(size, dtype=bool)
                    scopes = [(name, eligible)]
                    if name == "all":
                        scopes += [(f"user_{key}", users_cold == c) for c, key in enumerate(USER_GROUPS)]
                        scopes += [(f"history_{key}", history_bins == i)
                                   for i, key in enumerate(HISTORY_GROUPS)]
                    else:
                        offset = 2 if name == "cold_news" else 0
                        scopes += [(JOINT_GROUPS[offset + c] + "_joint", users_cold == c) for c in range(2)]
                    for scope, group_keep in scopes:
                        acc = stats.setdefault(scope, np.zeros(6, dtype=np.int64))
                        acc += (group_keep.sum(), np.count_nonzero(total[group_keep]),
                                total[group_keep].sum(), pos[group_keep].sum(), neg[group_keep].sum(),
                                np.count_nonzero((pos[group_keep] > 0) & (neg[group_keep] > 0)))
                if time.monotonic() >= next_progress or stop == n_impressions:
                    log.emit("PROGRESS", stage="E0", split=split, impressions=stop, total=n_impressions)
                    next_progress = time.monotonic() + 30
            split_groups = []
            for group, values in stats.items():
                impressions, present, candidates, pos, neg, valid = map(int, values)
                split_groups.append({"split": split, "group": group, "impressions": impressions,
                                     "impressions_with_candidates": present, "candidates": candidates,
                                     "positives": pos if split != "test" else None,
                                     "negatives": neg if split != "test" else None,
                                     "valid_impressions": valid if split != "test" else None})
            groups_rows += split_groups
            for row in split_groups:
                if row["group"].endswith("_joint"):
                    cold_counts[row["group"][:-6]] = row["candidates"]
            cold_news_occurrences = cold_counts["news_cold"] + cold_counts["double_cold"]
            cold_uid_count = int(np.count_nonzero(~dataset.seen_users[unique_users]))
            cold_did_count = int(np.count_nonzero(~dataset.seen_news[unique_candidate_news]))
            raw_unk = (uids < 2) | (uids >= dataset.store.uid_embedding_rows())
            row = {
                "split": split, "impressions": n_impressions, "candidates": selection.rows,
                "unique_users": len(unique_users), "unique_candidate_news": len(unique_candidate_news),
                "unique_behavior_news": int(all_news.sum()), "cold_users_unique": cold_uid_count,
                "cold_news_unique": cold_did_count, "cold_user_impressions": int(cold_users.sum()),
                "cold_news_candidate_occurrences": cold_news_occurrences,
                "cold_user_unique_rate": ratio(cold_uid_count, len(unique_users)),
                "cold_news_unique_rate": ratio(cold_did_count, len(unique_candidate_news)),
                "cold_user_impression_rate": ratio(int(cold_users.sum()), n_impressions),
                "cold_news_occurrence_rate": ratio(cold_news_occurrences, selection.rows),
                "warm_user_native_unk_rate": ratio(int((raw_unk & ~cold_users).sum()), int((~cold_users).sum())),
                "cold_user_native_unk_rate": ratio(int((raw_unk & cold_users).sum()), int(cold_users.sum())),
                "empty_history_impressions": int(np.count_nonzero(selection.history_lengths == 0)),
                "mean_history_length": ratio(int(selection.history_lengths.sum()), n_impressions),
                "max_history_length": int(selection.history_lengths.max(initial=0)),
                "labels_public": split != "test",
            }
            split_rows.append(row)
            log.emit("STATS", stage="E0", **row)
    write_csv(output / "E0-splits.csv", split_rows)
    write_csv(output / "E0-cohort-support.csv", groups_rows)
    payload = {"prepared_sha256": dataset.identity, "train_news_definition": "train candidates or history",
               "eval_unique_news_definition": "unique candidate News IDs",
               "uid_mask_at_analysis_inference": "train-unseen UID mapped to UNK",
               "splits": split_rows, "cohorts": groups_rows}
    write_json(output / "E0-dataset-statistics.json", payload)
    return payload


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def score_path(root, model, cap):
    return root / "scores" / model / ("dev-full.npy" if cap is None else f"dev-history-k{cap}.npy")


def score_metadata(dataset, selection, model, cap):
    return {"protocol": PROTOCOL, "prepared_sha256": dataset.identity,
            "split": "dev", "ablation": model, "history_cap": cap,
            "uid_policy": "train-unseen-to-unk", "did_policy": "test",
            "selection_sha256": selection.fingerprint, "impressions": len(selection.impressions),
            "rows": selection.rows}


def load_scores(roots, expected, *, checkpoint_sha256=None, required=True):
    model, cap = expected["ablation"], expected["history_cap"]
    mismatches = []
    for root in roots:
        path = score_path(root, model, cap)
        manifest = path.with_suffix(".json")
        if not (path.is_file() and manifest.is_file()):
            continue
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if (any(meta.get(k) != v for k, v in expected.items())
                or (checkpoint_sha256 is not None and meta.get("checkpoint_sha256") != checkpoint_sha256)):
            mismatches.append(str(path))
            continue
        scores = np.load(path, mmap_mode="r", allow_pickle=False)
        if (scores.shape != (expected["rows"],) or scores.dtype != np.float32
                or sha256_file(path) != meta["scores_sha256"]):
            raise ValueError(f"Score artifact is invalid: {path}")
        return scores, meta
    if mismatches:
        raise ValueError(f"Score artifacts use a different configuration or checkpoint: {mismatches}")
    if required:
        raise FileNotFoundError(f"Missing scores for {model}, history cap {cap}")
    return None


def select_baseline_scores(dev, sample, scores):
    """Project a full-dev score vector onto an ordered impression subset."""
    if np.array_equal(dev.impressions, sample.impressions):
        return scores
    matches = np.searchsorted(dev.impressions, sample.impressions)
    if np.any(matches >= len(dev.impressions)) or not np.array_equal(dev.impressions[matches], sample.impressions):
        raise ValueError("Controlled-history sample is not contained in the base dev selection")
    groups = np.repeat(np.arange(len(matches)), sample.lengths)
    indexes = np.arange(sample.rows) - sample.offsets[groups] + dev.offsets[matches[groups]]
    return scores[indexes]


def add_e1_gap(rows):
    lookup = {(row["model"], row["group"]): row["auc"] for row in rows}
    for row in rows:
        warm, cold = (lookup[(row["model"], group)] for group in USER_GROUPS)
        row["warm_minus_cold_auc_pp"] = 100 * (warm - cold) if warm is not None and cold is not None else None


def add_history_deltas(rows):
    baseline = {(row["model"], row["group"]): row for row in rows if row["history_cap"] == "Full"}
    for row in rows:
        full = baseline[(row["model"], row["group"])]
        for key in METRICS:
            row[f"full_minus_cap_{key}_pp"] = (
                100 * (full[key] - row[key]) if full[key] is not None and row[key] is not None else None)


def joint_drops(rows):
    full = {row["group"]: row["auc"] for row in rows if row["model"] == "full"}
    return [{"model": row["model"], "group": row["group"], "valid_impressions": row["valid_impressions"],
             "full_auc": full.get(row["group"]), "ablation_auc": row["auc"],
             "full_minus_ablation_auc_pp": 100 * (full[row["group"]] - row["auc"])
             if row["auc"] is not None and full.get(row["group"]) is not None else None}
            for row in rows if row["model"] != "full"]


def analyze(args, dataset, output, log):
    dev, sample = dataset.dev_selections(args)
    roots = [output, *args.reuse_dir]
    tables = {name: [] for name in ("dev", "E1", "E2", "E3", "E4", "E5")}
    timings, missing, sources = [], [], []
    common_config = None
    for model in MODELS:
        base = load_scores(roots, score_metadata(dataset, dev, model, None), required=False)
        if base is None:
            missing.append({"model": model, "history_cap": "Full"})
            continue
        scores, manifest = base
        experiment_config = (manifest["partition"], manifest["input_limits"])
        if common_config is not None and experiment_config != common_config:
            raise ValueError("All models must use the same train partition and input limits")
        common_config = experiment_config
        sources.append(manifest)
        with log.stage("E1-E2-E3-E5", model=model):
            measured, durations = measure_base(dataset, dev, scores, model, log)
            for name, rows in measured.items():
                if name in ("dev", "E5") or (name == "E1" and model in NEWS_MODELS) or (
                        name in ("E2", "E3") and model in HISTORY_MODELS):
                    tables[name].extend(rows)
            timings.extend({"stage": key, "model": model, "kind": "cpu_metrics", "seconds": val}
                           for key, val in durations.items())

        if model in HISTORY_MODELS:
            baseline_scores = select_baseline_scores(dev, sample, scores)
            trained_cap = (manifest["input_limits"] or {}).get("max_history")
            for cap in (None, *HISTORY_CAPS):
                if cap is None:
                    history_scores = baseline_scores
                else:
                    artifact = load_scores(roots, score_metadata(dataset, sample, model, cap),
                                           checkpoint_sha256=manifest["checkpoint_sha256"], required=False)
                    if artifact is None:
                        missing.append({"model": model, "history_cap": cap})
                        continue
                    history_scores, history_manifest = artifact
                    if history_manifest["base_scores_sha256"] != manifest["scores_sha256"]:
                        raise ValueError(f"{model} cap={cap}: artifact was built from different full-history scores")
                    sources.append(history_manifest)
                with log.stage("E4", model=model, history_cap="Full" if cap is None else cap):
                    started = time.monotonic()
                    tables["E4"].extend(measure_history(dataset, sample, history_scores, model, cap, trained_cap))
                    timings.append({"stage": "E4", "model": model, "history_cap": cap,
                                    "kind": "cpu_metrics", "seconds": time.monotonic() - started})

    for manifest in sources:
        timings.append({"stage": "dev-base" if manifest["history_cap"] is None else "E4",
                        "model": manifest["ablation"], "history_cap": manifest["history_cap"],
                        "kind": "inference", "seconds": manifest["elapsed_seconds"],
                        "scored_candidates": manifest["scored_rows"], "rows": manifest["rows"]})
    e0 = None
    for root in roots:
        stats_path = root / "E0-dataset-statistics.json"
        if not stats_path.is_file():
            continue
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        if stats["prepared_sha256"] != dataset.identity:
            raise ValueError(f"E0 statistics use a different prepared dataset: {stats_path}")
        e0 = stats
        timing_path = root / "E0-timing.csv"
        if timing_path.is_file():
            with timing_path.open(newline="", encoding="utf-8") as stream:
                timings.extend({**row, "seconds": float(row["seconds"])} for row in csv.DictReader(stream))
        break
    add_e1_gap(tables["E1"])
    add_history_deltas(tables["E4"])
    drops = joint_drops(tables["E5"])
    names = {"dev": "dev-all", "E1": "E1-news", "E2": "E2-users", "E3": "E3-natural-history",
             "E4": "E4-controlled-history", "E5": "E5-joint"}
    for key, name in names.items():
        write_csv(output / f"{name}.csv", tables[key])
    write_csv(output / "E5-auc-drop.csv", drops)
    write_csv(output / "timings.csv", timings)
    payload = {
        "status": "COMPLETE" if not missing else "INCOMPLETE", "prepared_sha256": dataset.identity,
        "scorer": "MIND Codabench rank semantics; macro over impressions with both labels",
        "tie_break": "canonical candidate position ascending, then evaluate distinct ranks",
        "metrics_scale": "0–1; columns ending in _pp use percentage points",
        "cohort_ranking": "E1 and E5 metrics rank candidates within the matching news group",
        "dev_impressions": len(dev.impressions), "dev_candidates": dev.rows,
        "dev_is_full_split": len(dev.impressions) == len(dev.data["uid"]),
        "history_impressions": len(sample.impressions), "history_candidates": sample.rows,
        "history_min_length": args.history_min_length, "seed": args.seed,
        "checkpoint_sources": [e for e in sources if e["history_cap"] is None],
        "dataset_statistics": e0, "tables": tables, "joint_auc_drops": drops,
        "missing": missing, "timings": timings,
    }
    write_json(output / "metrics.json", payload)
    log.emit("ANALYSIS_RESULT", status=payload["status"], output=str(output), missing=missing)
    if missing and not args.allow_incomplete:
        raise ValueError("Missing predictions: see metrics.json or use --allow-incomplete for a partial report")


def add_selection_args(parser, prefix=""):
    parser.add_argument(f"--{prefix}dev-impressions", dest="dev_impressions", type=int, default=0,
                        help="0 uses the full dev split")
    parser.add_argument(f"--{prefix}history-impressions", dest="history_impressions", type=int, default=20_000,
                        help="size of the fixed E4 impression sample; 0 uses all eligible impressions")
    parser.add_argument(f"--{prefix}history-min-length", dest="history_min_length", type=int, default=0)


def main():
    from deployment.kaggle.runner import EventLog

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stats", "analyze"))
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-dir", type=Path, action="append", default=[])
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--seed", type=int, default=20261110)
    add_selection_args(parser)
    args = parser.parse_args()
    if min(args.dev_impressions, args.history_impressions, args.history_min_length, args.seed) < 0:
        parser.error("selection sizes and seed must be nonnegative")
    output = args.output_dir.expanduser().resolve()
    log = EventLog(output)
    with log.stage(args.stage, prepared_root=str(args.prepared_root)):
        dataset = Dataset(args.prepared_root)
        if args.stage == "stats":
            started = time.monotonic()
            dataset_stats(dataset, output, log)
            write_csv(output / "E0-timing.csv", [{"stage": "E0", "kind": "cpu_statistics",
                                                  "seconds": time.monotonic() - started}])
        else:
            analyze(args, dataset, output, log)


if __name__ == "__main__":
    main()
