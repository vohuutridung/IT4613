"""Batch assembly and bounded, ordered CPU prefetch (no TensorFlow dependency)."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from itertools import groupby

import numpy as np

def batch_layout(effective_batch, batch_size, replicas):
    """batch_size is per replica; accumulation is derived, never a CLI input."""
    if min(effective_batch, batch_size, replicas) < 1:
        raise ValueError("effective batch, batch size and replica count must be positive")
    global_microbatch = batch_size * replicas
    if effective_batch % global_microbatch:
        raise ValueError("effective batch must be divisible by batch-size * replicas")
    return {"effective_batch_size": int(effective_batch),
            "microbatch_size": int(batch_size), "replicas": int(replicas),
            "global_microbatch_size": int(global_microbatch),
            "gradient_accumulation_steps": int(effective_batch // global_microbatch)}


def prefetch_batches(iterable, depth=2):
    """One producer owns the iterator; exceptions propagate and early exit joins it.

    Futures hold at most `depth` pending batches. No producer thread can block on
    a full queue when training stops early. Keep depth=0 for SQLite connections
    created on the main thread.
    """
    if depth < 0:
        raise ValueError("prefetch depth cannot be negative")
    if depth == 0:
        yield from iterable
        return
    iterator = iter(iterable)
    sentinel = object()
    def fetch():
        return next(iterator, sentinel)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mind-prefetch") as pool:
        pending = deque(pool.submit(fetch) for _ in range(depth))
        try:
            while pending:
                result = pending.popleft().result()
                if result is sentinel:
                    return
                pending.append(pool.submit(fetch))
                yield result
        finally:
            for future in pending:
                future.cancel()


def _join_features(parts, count):
    features = {}
    for key in parts[0]:
        values = [part[key] for part in parts]
        shape = tuple(max(sizes) for sizes in zip(*(v.shape[1:] for v in values)))
        if all(v.shape[1:] == shape for v in values):
            features[key] = np.concatenate(values)
            continue
        # Compact inputs use PAD ID 0. Pad variable axes when groups meet at
        # an effective-batch boundary, without dropping any token or news item.
        joined = np.zeros((count, *shape), dtype=values[0].dtype)
        start = 0
        for value in values:
            stop = start + len(value)
            joined[(slice(start, stop), *(slice(n) for n in value.shape[1:]))] = value
            start = stop
        features[key] = joined
    return features


def effective_batches(groups, size):
    """Join impression-group tails without changing order or losing candidates."""
    parts, labels, metadata = [], [], []
    count = 0
    for features, y, rows in groups:
        if not bool(y["labeled"].all()):
            raise ValueError("train iterator returned unlabeled rows")
        start = 0
        while start < len(rows):
            stop = min(len(rows), start + size - count)
            parts.append({key: value[start:stop] for key, value in features.items()})
            labels.append(y["click"][start:stop])
            metadata.extend(rows[start:stop])
            count += stop - start
            start = stop
            if count == size:
                yield (_join_features(parts, count),
                       np.concatenate(labels).astype(np.float32), metadata)
                parts, labels, metadata, count = [], [], [], 0
    if count:
        yield (_join_features(parts, count),
               np.concatenate(labels).astype(np.float32), metadata)


def microbatch_selections(selections, size):
    """Pack ordered candidate/impression indices before reading any features."""
    candidates = np.empty(size, dtype=np.int64)
    impressions = np.empty(size, dtype=np.int64)
    count = 0
    for candidate_ids, impression_ids in selections:
        start = 0
        while start < len(candidate_ids):
            take = min(len(candidate_ids) - start, size - count)
            candidates[count:count + take] = candidate_ids[start:start + take]
            impressions[count:count + take] = impression_ids[start:start + take]
            count += take
            start += take
            if count == size:
                yield candidates.copy(), impressions.copy()
                count = 0
    if count:
        yield candidates[:count].copy(), impressions[:count].copy()


def bucketed_training_update(store, candidates, impressions, microbatch_size):
    """Group similar history lengths inside one already-selected Adam update."""
    order = np.argsort(store.history_lengths("train", impressions), kind="stable")
    features, labels = [], []
    for start in range(0, len(order), microbatch_size):
        rows = order[start:start + microbatch_size]
        batch, y, _ = store.batch_selection(
            "train", candidates[rows], impressions[rows],
            include_metadata=False, packed_text=True)
        if not y["labeled"].all():
            raise ValueError("train iterator returned unlabeled rows")
        features.append(batch)
        labels.append(y["click"])
    return tuple(features), np.concatenate(labels).astype(np.float32)


def iter_compact_scores(store, split, batch_size, max_candidates, score_shards, replicas=1):
    """Build packed batches per replica and restore canonical candidate order."""
    count = store.count_candidates(split)
    if max_candidates is not None:
        count = min(count, int(max_candidates))
    window_size = 4 * batch_size

    def build_batches():
        for offset in range(0, count, window_size):
            limit = min(window_size, count - offset)
            candidates, impressions = store.select_candidates(split, limit=limit, offset=offset)
            order = np.argsort(store.history_lengths(split, impressions), kind="stable")
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                shards = [rows] if replicas == 1 else np.array_split(rows, min(replicas, len(rows)))
                batches = tuple(store.batch_selection(
                    split, candidates[shard], impressions[shard], packed_text=True)
                                for shard in shards)
                yield (offset, len(candidates)), rows, batches

    batches = prefetch_batches(build_batches(), depth=1)
    try:
        for (_, size), window in groupby(batches, key=lambda batch: batch[0]):
            labels = np.empty(size, dtype=np.int32)
            scores = np.empty(size, dtype=np.float64)
            metadata = [None] * size
            for _, rows, shards in window:
                scores[rows] = score_shards(shards)
                labels[rows] = np.concatenate([y["click"] for _, y, _ in shards])
                items = (item for _, _, shard_metadata in shards for item in shard_metadata)
                for row, item in zip(rows, items):
                    metadata[row] = item
            yield metadata, labels, scores
    finally:
        batches.close()
