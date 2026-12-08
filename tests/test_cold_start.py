import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from deployment.kaggle import cold_start as kaggle
from mind_news_metadata.cold_start import (
    Dataset, HISTORY_CAPS, HISTORY_MODELS, MODELS, SelectedDev, affected_sample,
    grouped_ranks, score_metadata, score_path, select_baseline_scores,
    sha256_file, write_json,
)
from tests import test_kaggle_workflow


class ColdStartTest(unittest.TestCase):
    def fixture(self, root):
        prepared = test_kaggle_workflow.CompactStoreTest()._fixture(root)
        compact = prepared / "compact"
        data = compact / "behaviors"
        layout_file = compact / "layout.json"
        layout = json.loads(layout_file.read_text())
        layout["vocab"]["sizes"]["uid"] = 5
        layout["vocab"]["uid_embedding_rows"] = 5
        np.asarray([3, 3, 2], dtype="<i4").tofile(data / "train/candidate_did.i32")
        for split in ("dev", "test"):
            behavior = data / split
            shutil.copytree(data / "train", behavior)
            np.save(behavior / "uid.npy", np.asarray([2, 4], np.int32))
            np.save(behavior / "history_offsets.npy", np.asarray([0, 2, 3], np.int64))
            np.save(behavior / "candidate_offsets.npy", np.asarray([0, 4, 8], np.int64))
            np.asarray([2, 3, 2, 4] * 2, dtype="<i4").tofile(behavior / "candidate_did.i32")
            labels = [1, 0, 0, 1, 0, 1, 0, 1] if split == "dev" else [-1] * 8
            np.asarray(labels, dtype="i1").tofile(behavior / "click.i8")
            layout["splits"][split] = {**layout["splits"]["train"], "candidates": 8}
        write_json(layout_file, layout)
        manifest_path = compact / "compact_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["identity"]["did_mapping_sha256"] = "fixture-dids"
        write_json(manifest_path, manifest)
        membership = prepared / "membership/train_did_membership.npy"
        membership.parent.mkdir()
        np.save(membership, np.asarray([2, 3], dtype=np.int32), allow_pickle=False)
        write_json(membership.with_name(membership.name + ".manifest.json"), {
            "database_identity": manifest["identity"],
            "did_mapping_sha256": "fixture-dids", "matrix_sha256": sha256_file(membership),
        })
        return prepared

    def test_rank_metrics_use_candidate_order_for_ties_and_exclude_single_label(self):
        labels = np.array([1, 0, 0, 1, 0, 1, 1])
        scores = np.array([0.5, 0.5, 0.8, 0.3, 0.1, 0.0, 0.1])
        groups = np.array([0, 0, 0, 0, 0, 1, 1])
        _, _, valid, values = grouped_ranks(labels, scores, groups, 3)
        np.testing.assert_array_equal(valid, [True, False, False])
        expected_ndcg = (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
        np.testing.assert_allclose(values[0], [0.5, 0.375, expected_ndcg, expected_ndcg])

    def test_cap_and_mask_preserve_candidate_content_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            dataset = Dataset(self.fixture(Path(temp)))
            dev = dataset.split("dev")
            affected, changed = affected_sample(dev, 1, None)
            np.testing.assert_array_equal(changed, [True, False])
            np.testing.assert_array_equal(select_baseline_scores(dev, affected, np.arange(8)), np.arange(4))
            selected_store = SelectedDev(dataset.store, dev, dataset, 0)
            candidates, impressions = selected_store.select_candidates("dev", 8, 0)
            features, labels, _ = selected_store.batch_selection("dev", candidates, impressions, packed_text=True)
            np.testing.assert_array_equal(features["uid"], [2] * 4 + [1] * 4)
            np.testing.assert_array_equal(features["did"], [2, 3, 2, 1] * 2)
            np.testing.assert_array_equal(features["text_news"][features["cur_text_rows"]], [2, 3, 2, 4] * 2)
            np.testing.assert_array_equal(labels["click"], [1, 0, 0, 1, 0, 1, 0, 1])
            for key in ("his_id", "his_cats", "his_sub_cats", "his_title_merge_entities",
                        "his_abstract_merge_entities"):
                self.assertTrue(np.all(features[key] == 0), key)
            self.assertTrue(np.all(features["text_news"][features["his_text_rows"]] == 0))
            selected_store.close()
            indexes = np.asarray([0, 1])
            np.testing.assert_array_equal(dataset.store.history_lengths("dev", indexes), [2, 1])

    def test_gpu_shards_cover_every_model_once(self):
        for shards in range(1, len(MODELS) + 1):
            jobs = [model for part in range(1, shards + 1) for model in kaggle.part_models(part, shards)]
            self.assertCountEqual(jobs, MODELS)

    def test_mounted_parts_produce_complete_report_and_mark_unlabeled_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.fixture(root)
            dataset = Dataset(prepared)
            output = root / "results"
            mount = root / "input"
            dev = dataset.split("dev")
            scores = np.asarray([0.8, 0.3, 0.5, 0.1] * 2, dtype=np.float32)
            args = SimpleNamespace(shards=3, partition=0, seed=7, dev_impressions=0,
                                   history_impressions=0, history_min_length=0)
            for part in range(1, 4):
                shard = mount / "notebooks" / "owner" / f"job{part}" / kaggle.part_name(part, 3)
                shard.mkdir(parents=True)
                write_json(shard / kaggle.PART_MARKER, kaggle.descriptor(args, part))
                for model in kaggle.part_models(part, 3):
                    base_hash = None
                    caps = (None, *HISTORY_CAPS) if model in HISTORY_MODELS else (None,)
                    for cap in caps:
                        path = score_path(shard, model, cap)
                        path.parent.mkdir(parents=True, exist_ok=True)
                        np.save(path, scores)
                        checksum = sha256_file(path)
                        if cap is None:
                            base_hash = checksum
                        write_json(path.with_suffix(".json"), {
                            **score_metadata(dataset, dev, model, cap),
                            "checkpoint_sha256": model, "partition": 0, "scores_sha256": checksum,
                            "base_scores_sha256": base_hash, "input_limits": None,
                            "elapsed_seconds": 1.0, "scored_rows": dev.rows,
                        })
            process = subprocess.run([
                sys.executable, str(Path(kaggle.__file__)), "analyze", "--shards", "3",
                "--prepared-root", str(prepared), "--input-root", str(mount), "--output-dir", str(output),
                "--seed", "7", "--history-impressions", "0",
            ], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            report = json.loads((output / "report/metrics.json").read_text())
            self.assertEqual(report["status"], "COMPLETE")
            stats = report["dataset_statistics"]
            self.assertEqual(stats["splits"][2]["cold_news_candidate_occurrences"], 2)
            self.assertIsNone(next(x for x in stats["cohorts"] if x["split"] == "test")["positives"])
            tables = report["tables"]
            self.assertEqual([len(tables[key]) for key in ("dev", "E1", "E2", "E3", "E4", "E5")],
                             [9, 14, 8, 28, 160, 36])
            cold = next(x for x in tables["E1"] if x["model"] == "full" and x["group"] == "cold")
            self.assertIsNone(cold["auc"])
            self.assertEqual(cold["valid_impressions"], 0)


if __name__ == "__main__":
    unittest.main()
