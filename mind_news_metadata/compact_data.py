"""Memmap-backed batch store for compact MIND prepared bundles."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from mind_data_pipeline.config import COMPACT_SCHEMA_VERSION
from mind_config import EXECUTION_CONFIG, TRAINING_CONFIG
from .batch_data import (
    PAD_ID,
    UNK_ID,
)

_BRANCHES = ("title", "abstract")
_INPUT_LIMIT_KEYS = {"max_history"} | {
    key for branch in _BRANCHES for key in (
        f"max_{branch}_tokens", f"max_history_{branch}s",
        f"max_{branch}_entities", f"max_history_{branch}_entities_per_news")
}


def normalize_input_limits(limits):
    if limits is None:
        return None
    if not isinstance(limits, dict):
        raise ValueError("input limits must be a JSON object")
    for key, value in limits.items():
        if key not in _INPUT_LIMIT_KEYS:
            raise ValueError(f"unknown input limit: {key}")
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    return dict(limits) or None


def read_input_limits(path):
    return normalize_input_limits(json.loads(Path(path).expanduser().read_text(encoding="utf-8")))


def _limit_lengths(lengths, limit):
    return lengths if limit is None else np.minimum(lengths, limit)


def _read_binary(path, dtype, count):
    if count == 0 and path.stat().st_size == 0:
        return np.empty(0, dtype=dtype)
    return np.memmap(path, mode="r", dtype=dtype, shape=(count,))


def load_news_sequences(root, field, item_width=1):
    spans = np.load(root / (field + "_spans.npy"), mmap_mode="r")
    path = root / (field + ".i32")
    count, remainder = divmod(path.stat().st_size, item_width * np.dtype("<i4").itemsize)
    if remainder:
        raise ValueError("invalid compact news sequence file: {}".format(path))
    values = _read_binary(path, "<i4", count * item_width)
    return spans, values if item_width == 1 else values.reshape(count, item_width)


def _pad_news_tokens(spans, tokens, dids, limit=None):
    unique, inverse = np.unique(dids, return_inverse=True)
    starts, stops = spans[unique].T
    lengths = _limit_lengths(stops - starts, limit)
    positions = np.arange(max(1, int(lengths.max(initial=0))))
    padded = np.full((len(unique), len(positions)), PAD_ID, dtype=np.int32)
    rows, cols = np.nonzero(positions < lengths[:, None])
    padded[rows, cols] = tokens[starts[rows] + cols]
    return padded[inverse.reshape(dids.shape)]


def _pack_news_tokens(spans, tokens, news, limit=None):
    starts, stops = spans[news].T
    lengths = _limit_lengths(stops - starts, limit)
    offsets = np.cumsum(lengths) - lengths
    indices = np.arange(int(lengths.sum())) + np.repeat(starts - offsets, lengths)
    words = tokens[indices]
    rows = np.repeat(np.arange(len(news), dtype=np.int32), lengths)
    present = words != PAD_ID
    return words[present], rows[present]


def _merge_news_entities(spans, pairs, dids, limit=None):
    """Flatten each row's entity/type pairs in news order, then pad the batch."""
    starts, stops = np.moveaxis(spans[dids], -1, 0)
    lengths = _limit_lengths(stops - starts, limit)
    row_lengths = lengths.sum(axis=1)
    width = max(1, int(row_lengths.max(initial=0)))
    padded = np.full((len(dids), width, 2), PAD_ID, dtype=np.int32)
    # Convert positions in the concatenated stream to offsets in the news file.
    flat_lengths = lengths.ravel()
    packed_ends = np.cumsum(flat_lengths)
    source_shifts = starts.ravel() - (packed_ends - flat_lengths)
    source = np.arange(int(row_lengths.sum())) + np.repeat(source_shifts, flat_lengths)
    padded[np.arange(width) < row_lengths[:, None]] = pairs[source]
    return padded


class CompactNewsBatchStore:
    def __init__(self, prepared_root, *, input_limits=None, **_):
        self.root = Path(prepared_root).resolve(strict=True)
        self.db_path = str(self.root)
        compact = self.root / "compact"
        self.manifest = json.loads(
            (compact / "compact_manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("schema_version") != COMPACT_SCHEMA_VERSION:
            raise ValueError("compact bundle uses an old schema; run --mode prepare "
                             "from raw MIND with a new --work-root")
        self.layout = json.loads(
            (compact / "layout.json").read_text(encoding="utf-8"))
        self.compact = compact
        limits = normalize_input_limits(input_limits) or {}
        self._history_limit = limits.get("max_history")
        self._history_text_limits = {branch: limits.get(f"max_history_{branch}s")
                                     for branch in _BRANCHES}
        history_limits = tuple(self._history_text_limits.values())
        self._packed_history_limit = max(history_limits) if None not in history_limits else None
        self._token_limits = {branch: limits.get(f"max_{branch}_tokens") for branch in _BRANCHES}
        self._entity_limits = {branch: limits.get(f"max_{branch}_entities") for branch in _BRANCHES}
        self._history_entity_limits = {}
        for branch in _BRANCHES:
            caps = (self._entity_limits[branch],
                    limits.get(f"max_history_{branch}_entities_per_news"))
            self._history_entity_limits[branch] = min(
                (cap for cap in caps if cap is not None), default=None)
        self._behaviors = {}
        self._load_news()
        self._load_did_tokens()

    def _load_news(self):
        root = self.compact / "news"
        names = ("present", "source_split", "cat", "sub_cat")
        self.news = {
            name: np.load(root / (name + ".npy"), mmap_mode="r")
            for name in names
        }
        self.text = {branch: load_news_sequences(root, branch)
                     for branch in _BRANCHES}
        self.entities = {branch: load_news_sequences(root, branch + "_entities", item_width=2)
                         for branch in _BRANCHES}

    def _load_did_tokens(self):
        tokens = []
        with (self.root / "vocab/did.tsv").open(encoding="utf-8") as stream:
            for line in stream:
                index, token, *_ = line.rstrip("\n").split("\t")
                if int(index) != len(tokens):
                    raise ValueError("DID vocabulary IDs are not contiguous")
                tokens.append(token)
        self.did_tokens = tokens

    def _split(self, split):
        if split not in self._behaviors:
            meta = self.layout["splits"][split]
            root = self.compact / "behaviors" / split
            histories = int(meta["history_values"])
            candidates = int(meta["candidates"])
            self._behaviors[split] = {
                "meta": meta,
                "uid": np.load(root / "uid.npy", mmap_mode="r"),
                "impression_id": np.load(
                    root / "impression_id.npy", mmap_mode="r"),
                "history_offsets": np.load(
                    root / "history_offsets.npy", mmap_mode="r"),
                "candidate_offsets": np.load(
                    root / "candidate_offsets.npy", mmap_mode="r"),
                "history_did": _read_binary(root / "history_did.i32", "<i4", histories),
                "candidate_did": _read_binary(root / "candidate_did.i32", "<i4", candidates),
                "click": _read_binary(root / "click.i8", "i1", candidates),
            }
        return self._behaviors[split]

    def uid_embedding_rows(self):
        return int(self.layout["vocab"]["uid_embedding_rows"])

    def vocab_sizes(self):
        result = {
            key: int(value)
            for key, value in self.layout["vocab"]["sizes"].items()
        }
        result["uid"] = self.uid_embedding_rows()
        return result

    def impression_ids(self, split):
        data = self._split(split)
        base = int(data["meta"]["impression_base"])
        return np.arange(
            base, base + int(data["meta"]["impressions"]), dtype=np.int64)

    def count_candidates(self, split):
        return int(self._split(split)["meta"]["candidates"])

    def candidate_groups(self, split, impression_ids):
        data = self._split(split)
        base = int(data["meta"]["impression_base"])
        result = {}
        for global_id in map(int, impression_ids):
            local = global_id - base
            if not 0 <= local < int(data["meta"]["impressions"]):
                raise ValueError("impression ID is outside {} compact split".format(split))
            start = int(data["candidate_offsets"][local])
            stop = int(data["candidate_offsets"][local + 1])
            result[global_id] = {
                "impression_id": self._decode_impression(data, local),
                "positions": np.arange(stop - start, dtype=np.int64),
                "click": np.asarray(data["click"][start:stop], dtype=np.int32),
                "labeled": np.asarray(data["click"][start:stop] >= 0, dtype=np.bool_),
            }
        return result

    def count_selected_partition(self, impression_ids, partition, seed, split="train"):
        """Exact selected-candidate totals for one train negative partition."""
        if split != "train":
            raise ValueError("negative partition sampling is train-only")
        from .recommendation_protocol import count_partition_from_offsets

        data = self._split(split)
        base = int(data["meta"]["impression_base"])
        n_impressions = int(data["meta"]["impressions"])
        selected = np.asarray(impression_ids, dtype=np.int64) - base
        if selected.size and (int(selected.min()) < 0 or int(selected.max()) >= n_impressions):
            raise ValueError("impression ID is outside {} compact split".format(split))
        offsets = np.array(data["candidate_offsets"], dtype=np.int64, copy=True)
        clicks = np.array(data["click"], dtype=np.int8, copy=True)
        return count_partition_from_offsets(
            clicks, offsets, data["impression_id"], selected, partition, seed, split=split)

    def iter_submission_keys(self, split="test"):
        data = self._split(split)
        for local in range(int(data["meta"]["impressions"])):
            impression = self._decode_impression(data, local)
            start = int(data["candidate_offsets"][local])
            stop = int(data["candidate_offsets"][local + 1])
            for position, index in enumerate(range(start, stop)):
                did = int(data["candidate_did"][index])
                news_id = (self.did_tokens[did]
                           if 0 <= did < len(self.did_tokens)
                           and bool(self.news["present"][did]) else None)
                yield impression, position, news_id

    @staticmethod
    def _decode_impression(data, local):
        return bytes(data["impression_id"][local]).rstrip(b"\0").decode("utf-8")

    def _candidate_selection(self, split, limit, offset, after_key, impression_ids):
        data = self._split(split)
        offsets = data["candidate_offsets"]
        if impression_ids is not None:
            base = int(data["meta"]["impression_base"])
            candidate_parts, impression_parts = [], []
            for global_id in map(int, impression_ids):
                local = global_id - base
                if not 0 <= local < int(data["meta"]["impressions"]):
                    raise ValueError("impression ID outside compact split")
                start, stop = int(offsets[local]), int(offsets[local + 1])
                candidate_parts.append(np.arange(start, stop, dtype=np.int64))
                impression_parts.append(
                    np.full(stop - start, local, dtype=np.int64))
            if not candidate_parts:
                return np.empty(0, np.int64), np.empty(0, np.int64)
            return np.concatenate(candidate_parts), np.concatenate(impression_parts)
        if after_key is not None:
            line_no, position = map(int, after_key)
            if line_no <= 0:
                start = 0
            else:
                local = line_no - 1
                if local >= int(data["meta"]["impressions"]):
                    return np.empty(0, np.int64), np.empty(0, np.int64)
                start = int(offsets[local]) + position + 1
        else:
            start = int(offset)
        stop = min(start + int(limit), int(data["meta"]["candidates"]))
        candidate_indices = np.arange(start, stop, dtype=np.int64)
        impression_indices = np.searchsorted(
            offsets, candidate_indices, side="right") - 1
        return candidate_indices, impression_indices.astype(np.int64)

    def select_candidates(self, split, limit=EXECUTION_CONFIG.default_candidate_batch_size,
                          offset=0, after_key=None, impression_ids=None, partition=None,
                          partition_seed=TRAINING_CONFIG["partition_base_seed"]):
        data = self._split(split)
        candidate_indices, impression_indices = self._candidate_selection(
            split, limit, offset, after_key, impression_ids)
        if partition is not None and len(candidate_indices):
            from .recommendation_protocol import partition_for_impression
            keep_all = np.zeros(len(candidate_indices), dtype=np.bool_)
            cursor = 0
            while cursor < len(candidate_indices):
                local = int(impression_indices[cursor])
                end = cursor + 1
                while (end < len(candidate_indices)
                       and int(impression_indices[end]) == local):
                    end += 1
                clicks = np.asarray(
                    data["click"][candidate_indices[cursor:end]], dtype=np.int32)
                if np.any(clicks < 0):
                    raise ValueError("training partition encountered an unlabeled candidate")
                positions = candidate_indices[cursor:end] - int(
                    data["candidate_offsets"][local])
                mask = partition_for_impression(
                    clicks, positions, self._decode_impression(data, local),
                    partition, base_seed=partition_seed, split=split)
                keep_all[cursor:end] = mask
                cursor = end
            candidate_indices = candidate_indices[keep_all]
            impression_indices = impression_indices[keep_all]
        return candidate_indices, impression_indices

    def batch(self, split, limit=EXECUTION_CONFIG.default_candidate_batch_size,
              offset=0, after_key=None, impression_ids=None, partition=None,
              partition_seed=TRAINING_CONFIG["partition_base_seed"],
              profile_timings=None, include_metadata=True):
        started = time.perf_counter()
        selection = self.select_candidates(
            split, limit, offset, after_key, impression_ids, partition, partition_seed)
        result = self.batch_selection(split, *selection, include_metadata=include_metadata)
        if profile_timings is not None and len(selection[0]):
            profile_timings.update({
                "storage_format": "compact_memmap",
                "candidate_rows_selected": len(selection[0]),
                "impressions_selected": len(np.unique(selection[1])),
                "total_seconds": time.perf_counter() - started,
            })
        return result

    def history_lengths(self, split, impression_indices):
        offsets = self._split(split)["history_offsets"]
        return _limit_lengths(offsets[impression_indices + 1] - offsets[impression_indices],
                              self._history_limit)

    def candidate_cursor(self, split, candidate_index, impression_index):
        """Get the checkpoint key without building training features."""
        data = self._split(split)
        return {
            "candidate_id": int(data["meta"]["candidate_base"]) + int(candidate_index),
            "impression_id": self._decode_impression(data, impression_index),
            "position": int(candidate_index - data["candidate_offsets"][impression_index]),
            "line_no": int(impression_index) + 1,
            "split": split,
        }

    def batch_selection(self, split, candidate_indices, impression_indices, *,
                        include_metadata=True, packed_text=False):
        """Materialize sequence tensors padded only over the selected candidates."""
        if not len(candidate_indices):
            return None, None, None

        data = self._split(split)
        count = len(candidate_indices)
        dids = np.asarray(data["candidate_did"][candidate_indices], dtype=np.int32)
        raw_uids = np.asarray(data["uid"][impression_indices], dtype=np.int32)
        uid_rows = self.uid_embedding_rows()
        f = {"uid": np.where((raw_uids >= 0) & (raw_uids < uid_rows), raw_uids, UNK_ID),
             "did": dids}
        n_news = len(self.news["present"])
        safe = np.clip(dids, 0, n_news - 1)
        valid = (dids >= 0) & (dids < n_news) & self.news["present"][safe]
        for field in ("cat", "sub_cat"):
            values = np.array(self.news[field][safe], dtype=np.int32, copy=True)
            values[values == PAD_ID] = UNK_ID
            values[~valid] = PAD_ID
            f[field] = values

        # Gather each impression's history once, then expand to its candidates.
        # No Python loop over candidates, history items or feature slots.
        unique, inverse = np.unique(impression_indices, return_inverse=True)
        starts = np.asarray(data["history_offsets"][unique])
        lengths = np.asarray(data["history_offsets"][unique + 1]) - starts
        lengths = _limit_lengths(lengths, self._history_limit)
        width = max(1, int(lengths.max()))
        positions = np.arange(width)
        history = np.full((len(unique), width), PAD_ID, dtype=np.int32)
        rows, cols = np.nonzero(positions < lengths[:, None])
        history[rows, cols] = data["history_did"][starts[rows] + cols]
        f["his_id"] = history[inverse]
        safe_history = np.clip(history, 0, n_news - 1)
        present = ((history != PAD_ID) & (history >= 0) & (history < n_news)
                   & self.news["present"][safe_history])
        for target, source in (("his_cats", "cat"), ("his_sub_cats", "sub_cat")):
            values = np.array(self.news[source][safe_history], dtype=np.int32, copy=True)
            values[~present] = PAD_ID
            f[target] = values[inverse]
        current_dids = np.where(valid, safe, PAD_ID)
        history_dids = np.where(present, safe_history, PAD_ID)
        if packed_text:
            # Include row zero for missing news and padded history slots.
            text_history_dids = history_dids[:, :self._packed_history_limit]
            news, text_rows = np.unique(
                np.concatenate((current_dids, text_history_dids.ravel(), [PAD_ID])),
                return_inverse=True)
            f["text_news"] = news.astype(np.int32)
            current_rows = text_rows[:count].astype(np.int32)
            history_rows = text_rows[count:-1].reshape(text_history_dids.shape)
            f["cur_text_rows"] = current_rows
            if None in self._history_text_limits.values():
                f["his_text_rows"] = history_rows[inverse].astype(np.int32)
        for branch in _BRANCHES:
            history_limit = self._history_text_limits[branch]
            token_limit = self._token_limits[branch]
            branch_history = history_dids[:, :history_limit]
            spans, tokens = self.text[branch]
            if packed_text:
                branch_rows = history_rows[:, :history_limit]
                if history_limit is not None:
                    f[f"his_{branch}_text_rows"] = branch_rows[inverse].astype(np.int32)
                if history_limit == self._packed_history_limit:
                    words, rows = _pack_news_tokens(spans, tokens, news, token_limit)
                else:
                    used_rows = np.unique(np.concatenate((current_rows, branch_rows.ravel())))
                    words, rows = _pack_news_tokens(spans, tokens, news[used_rows], token_limit)
                    rows = used_rows[rows].astype(np.int32)
                f["text_" + branch + "_word_ids"] = words
                f["text_" + branch + "_word_rows"] = rows
            else:
                f["cur_" + branch + "_tokens"] = _pad_news_tokens(
                    spans, tokens, current_dids, token_limit)
                f["his_" + branch + "_tokens"] = _pad_news_tokens(
                    spans, tokens, branch_history, token_limit)[inverse]
            spans, pairs = self.entities[branch]
            current = _merge_news_entities(spans, pairs, current_dids[:, None],
                                           self._entity_limits[branch])
            merged = _merge_news_entities(spans, pairs, branch_history,
                                          self._history_entity_limits[branch])[inverse]
            f[branch + "_entities"], f[branch + "_entity_types"] = current[:, :, 0], current[:, :, 1]
            f["his_" + branch + "_merge_entities"] = merged[:, :, 0]
            f["his_" + branch + "_merge_entity_types"] = merged[:, :, 1]

        raw_click = np.asarray(data["click"][candidate_indices], dtype=np.int32)
        labels = np.maximum(raw_click, 0)
        labeled = raw_click >= 0
        metadata = None
        if include_metadata:
            impression_base = int(data["meta"]["impression_base"])
            candidate_base = int(data["meta"]["candidate_base"])
            tokens = {int(local): self._decode_impression(data, int(local)) for local in unique}
            positions = candidate_indices - data["candidate_offsets"][impression_indices]
            metadata = [{
                "candidate_id": candidate_base + int(candidate_indices[i]),
                "impression_id": tokens[int(impression_indices[i])],
                "position": int(positions[i]), "line_no": int(impression_indices[i]) + 1,
                "split": split, "news_id": self.did_tokens[int(dids[i])] if valid[i] else None,
                "uid_vocab_id": int(raw_uids[i]), "uid_embedding_id": int(f["uid"][i]),
            } for i in range(count)]
        return f, {"click": labels, "labeled": labeled}, metadata
