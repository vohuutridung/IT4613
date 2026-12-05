import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from deployment.kaggle.runner import Runner, parser
from mind_data_pipeline.compact_preprocess import build_behaviors, build_news
from mind_data_pipeline.config import COMPACT_SCHEMA_VERSION
from mind_data_pipeline.preprocess import init_db, pack_ids
from mind_news_metadata.batch_data import NewsBatchStore
from mind_config import TRAINING_CONFIG
from mind_news_metadata.compact_data import CompactNewsBatchStore
from mind_news_metadata.recommendation_protocol import (
    count_partition_from_offsets,
    partition_for_impression,
)
from mind_news_metadata.submission_format import (
    format_impression_line,
    write_submission_zip,
)


ROOT = Path(__file__).resolve().parents[1]


class SubmissionFormatTest(unittest.TestCase):
    def test_official_example_shape(self):
        line = format_impression_line(
            "24481", [(0, 0.1), (1, 0.9), (2, 0.2), (3, 0.8)])
        self.assertEqual(line, "24481 [4,1,3,2]\n")

    def test_ties_use_candidate_position(self):
        self.assertEqual(
            format_impression_line("x", [(0, 0.5), (1, 0.5), (2, 0.2)]),
            "x [1,2,3]\n",
        )

    def test_positions_must_be_contiguous(self):
        with self.assertRaises(ValueError):
            format_impression_line("x", [(0, 0.5), (2, 0.4)])

    def test_zip_contains_only_prediction_txt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            text = root / "source.txt"
            output = root / "submission.zip"
            text.write_text("1 [2,1]\n", encoding="utf-8")
            write_submission_zip(text, output)
            with zipfile.ZipFile(output) as archive:
                self.assertEqual(archive.namelist(), ["prediction.txt"])
                self.assertEqual(archive.read("prediction.txt"), b"1 [2,1]\n")


class RunnerCliTest(unittest.TestCase):
    def _hf_run_fixture(self, run, update):
        checkpoints = run / "checkpoints"
        checkpoints.mkdir(parents=True)
        state = checkpoints / "checkpoint"
        state.write_text(
            'model_checkpoint_path: "ckpt-{}"\n'
            'all_model_checkpoint_paths: "ckpt-{}"\n'.format(update, update - 1),
            encoding="utf-8")
        (run / "run_config.json").write_text("{}", encoding="utf-8")
        (run / "training_progress.json").write_text('{"full_epoch": true}', encoding="utf-8")
        (checkpoints / "ckpt-{}.index".format(update)).touch()
        (checkpoints / "ckpt-{}.data-00000-of-00001".format(update)).touch()
        return state

    def test_submit_downloads_current_checkpoint_from_pinned_hf_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            work_root = Path(temporary).resolve()
            folder = "experiments/partition-0"
            snapshot = work_root / "snapshot"
            run = snapshot / folder
            state = self._hf_run_fixture(run, 42)
            checkpoints = state.parent
            shard = checkpoints / "ckpt-42.data-00000-of-00001"
            hub = SimpleNamespace(HfApi=Mock(), hf_hub_download=Mock(return_value=str(state)),
                                  snapshot_download=Mock(return_value=str(snapshot)))
            hub.HfApi.return_value.model_info.return_value.sha = "a" * 40
            args = parser().parse_args(["--mode", "submit", "--work-root", str(work_root),
                                        "--hf-folder", folder, "--hf-revision", "release",
                                        "--predict-max-candidates", "100"])
            runner = Runner(args)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    patch.object(runner, "use_prepared"), patch.object(runner, "module") as module:
                runner.execute()
                hub.HfApi.return_value.model_info.assert_called_once_with(args.hf_repo, revision="release")
                download = hub.snapshot_download.call_args.kwargs
                self.assertEqual(download["cache_dir"], work_root / "hf-cache")
                self.assertEqual(download["revision"], hub.hf_hub_download.call_args.kwargs["revision"])
                self.assertEqual(download["revision"], "a" * 40)
                self.assertEqual(download["allow_patterns"], [
                    folder + "/run_config.json", folder + "/training_progress.json",
                    folder + "/checkpoints/ckpt-42.index", folder + "/checkpoints/ckpt-42.data-*"])
                module.assert_called_once()
                prediction = module.call_args.args
                self.assertEqual(prediction[prediction.index("--run-dir") + 1], run)
                shard.rename(checkpoints / "ckpt-42.data-00000-of-00002")
                with self.assertRaisesRegex(FileNotFoundError, "missing checkpoint files"):
                    runner.execute()

    def test_ensemble_submit_downloads_all_partitions_before_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            work_root = Path(temporary).resolve()
            snapshot = work_root / "snapshot"
            folders = ["tf_2011/partition-{}".format(i) for i in range(5)]
            states = [self._hf_run_fixture(snapshot / folder, i + 42)
                      for i, folder in enumerate(folders)]
            hub = SimpleNamespace(
                HfApi=Mock(),
                hf_hub_download=Mock(side_effect=lambda filename, **_: str(snapshot / filename)),
                snapshot_download=Mock(return_value=str(snapshot)),
            )
            revision = "b" * 40
            hub.HfApi.return_value.model_info.return_value.sha = revision
            args = parser().parse_args(["--mode", "ensemble-submit", "--work-root", str(work_root),
                                        "--hf-folder", "tf_2011/", "--hf-revision", "release"])
            runner = Runner(args)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), \
                    patch.object(runner, "use_prepared"), patch.object(runner, "module") as worker:
                runner.execute()
                hub.HfApi.return_value.model_info.assert_called_once_with(args.hf_repo, revision="release")
                hub.snapshot_download.assert_called_once()
                download = hub.snapshot_download.call_args.kwargs
                self.assertEqual(download["revision"], revision)
                self.assertEqual(
                    [(call.kwargs["filename"], call.kwargs["revision"])
                     for call in hub.hf_hub_download.call_args_list],
                    [(state.relative_to(snapshot).as_posix(), revision) for state in states])
                self.assertEqual(download["allow_patterns"], [
                    f"{folder}/{name}" for i, folder in enumerate(folders)
                    for name in ("run_config.json", "training_progress.json",
                                 f"checkpoints/ckpt-{i + 42}.index",
                                 f"checkpoints/ckpt-{i + 42}.data-*")])
                predictions = [call.args for call in worker.call_args_list[:-1]]
                self.assertTrue(all(command[1] == "predict" for command in predictions))
                self.assertEqual([command[command.index("--run-dir") + 1] for command in predictions],
                                 [snapshot / folder for folder in folders])
                submission = worker.call_args.args
                self.assertEqual(submission[1:3], ("submit", "--inputs"))
                self.assertEqual(list(submission[3:8]), [
                    work_root / "predictions" / f"model-{i}-test.csv.gz" for i in range(5)])
                self.assertEqual(submission[-1], work_root / "submissions/ensemble-submission.zip")

                worker.reset_mock()
                states[-1].unlink()
                with self.assertRaisesRegex(FileNotFoundError, "partition-4/checkpoints/checkpoint"):
                    runner.execute()
                worker.assert_not_called()

    def test_submit_uses_inference_batch_and_existing_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            work_root = Path(temporary)
            run_dir = work_root / "recommendation_runs/partition-0"
            run_dir.mkdir(parents=True)
            progress = run_dir / "training_progress.json"
            progress.write_text('{"full_epoch": true}', encoding="utf-8")
            command = ["bash", str(ROOT / "deployment/kaggle/run.sh"),
                       "--mode", "submit", "--prepared-root", "/not-mounted/prepared",
                       "--work-root", str(work_root), "--dry-run"]
            for override, expected_batch in (([], "128"), (["--predict-batch-size", "64"], "64")):
                result = subprocess.run(command + override, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                stages = [json.loads(line.split(" ", 1)[1]) for line in result.stdout.splitlines()]
                self.assertEqual([stage["stage"] for stage in stages],
                                 ["predict-test-model-0", "create-codalab-submission"])
                predict = stages[0]["command"]
                self.assertEqual(predict[predict.index("--run-dir") + 1], str(run_dir.resolve()))
                self.assertEqual(predict[predict.index("--batch-size") + 1], expected_batch)
                self.assertEqual(predict[predict.index("--replicas") + 1], "1")

            # A bounded smoke prediction accepts a smoke checkpoint and never
            # overwrites the full-test CSV or attempts to package a partial ZIP.
            progress.write_text('{"full_epoch": false}', encoding="utf-8")
            limited = subprocess.run(command + ["--predict-batch-size", "64",
                "--predict-replicas", "2",
                "--predict-max-candidates", "500000"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(limited.returncode, 0, limited.stderr)
            events = [json.loads(line.split(" ", 1)[1]) for line in limited.stdout.splitlines()]
            self.assertEqual(len(events), 2)
            predict = events[0]["command"]
            self.assertEqual(predict[predict.index("--max-candidates") + 1], "500000")
            self.assertEqual(predict[predict.index("--batch-size") + 1], "64")
            self.assertEqual(predict[predict.index("--replicas") + 1], "2")
            self.assertTrue(predict[predict.index("--output") + 1].endswith("model-0-test-smoke.csv.gz"))
            self.assertFalse(events[1]["submission_created"])
            self.assertFalse(events[1]["full_split"])
            invalid = subprocess.run(command + ["--predict-max-candidates", "0"],
                                     cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("must be positive", invalid.stderr)
            invalid_replicas = subprocess.run(command + ["--predict-replicas", "0"],
                                             cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(invalid_replicas.returncode, 0)
            self.assertIn("--predict-replicas must be positive", invalid_replicas.stderr)

    def test_training_defaults_and_overrides_reach_worker(self):
        command = [sys.executable, str(ROOT / "deployment/kaggle/runner.py"),
                   "--mode", "train", "--prepared-root", "/not-mounted/prepared",
                   "--work-root", "/tmp/mind15-dry-train", "--dry-run"]
        default = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(default.returncode, 0, default.stderr)
        self.assertNotIn("--input-limits", default.stdout)
        self.assertIn('"--batch-size", "64"', default.stdout)
        self.assertIn('"--replicas", "2"', default.stdout)
        self.assertIn('"--checkpoint-every", "250"', default.stdout)
        override = subprocess.run(command + ["--effective-batch", "2048", "--batch-size", "128",
            "--max-impressions", "1000", "--max-updates", "5",
            "--precision", "float32", "--prefetch-batches", "0", "--train-step-xla",
            "--input-limits", "configs/input_limits_legacy.json"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(override.returncode, 0, override.stderr)
        self.assertIn('"--effective-batch", "2048"', override.stdout)
        self.assertIn('"--batch-size", "128"', override.stdout)
        self.assertIn('"--max-impressions", "1000"', override.stdout)
        self.assertIn('"--max-updates", "5"', override.stdout)
        self.assertIn('"--train-step-xla"', override.stdout)
        self.assertIn('"--input-limits", "{}"'.format(ROOT / "configs/input_limits_legacy.json"),
                      override.stdout)
        invalid = subprocess.run(command + ["--effective-batch", "1000"],
                                 cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("divisible", invalid.stderr)

    def test_ablation_train_directory_and_checkpoint_driven_evaluation(self):
        command = [sys.executable, str(ROOT / "deployment/kaggle/runner.py"),
                   "--prepared-root", "/not-mounted/prepared", "--dry-run"]
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary).resolve()
            command += ["--work-root", str(work)]
            train = subprocess.run(command + ["--mode", "train", "--ablation", "wo-news-id"],
                                   cwd=ROOT, capture_output=True, text=True, check=True)
            worker = json.loads(train.stdout.splitlines()[-1].split(" ", 1)[1])["command"]
            run = work / "recommendation_runs/ablations/wo-news-id/partition-0"
            self.assertEqual(worker[worker.index("--ablation") + 1], "wo-news-id")
            self.assertEqual(worker[worker.index("--output-dir") + 1], str(run))
            evaluate = subprocess.run(command + ["--mode", "evaluate", "--run-dir", str(run)],
                                      cwd=ROOT, capture_output=True, text=True, check=True)
            worker = json.loads(evaluate.stdout.splitlines()[-1].split(" ", 1)[1])["command"]
            self.assertNotIn("--ablation", worker)
            self.assertIn("--train-dids", worker)
            self.assertEqual(worker[worker.index("--output") + 1],
                             str(run / "metrics-dev_new_did_masked.json"))

    def test_prepare_dry_run_needs_no_dataset(self):
        command = [
            sys.executable,
            str(ROOT / "deployment/kaggle/runner.py"),
            "--mode", "prepare",
            "--data-root", "/not-mounted/raw-mind",
            "--work-root", "/tmp/mind15-runner-test",
            "--dry-run",
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DRY_RUN", result.stdout)

    def test_prepared_bundle_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = root / "prepared"
            prepared.mkdir()
            (prepared / "artifact_manifest.json").write_text(
                '{"artifacts": []}\n', encoding="utf-8")
            compact = prepared / "compact"
            compact.mkdir()
            (compact / "compact_manifest.json").write_text(
                '{"status":"MIND_COMPACT_MEMMAP_READY"}\n', encoding="utf-8")
            args = SimpleNamespace(work_root=str(root / "work"), dry_run=False)
            runner = Runner(args)
            runner._finalize_bundle(prepared)
            manifest = runner.verify_bundle(prepared)
            self.assertEqual(
                manifest["status"], "MIND_15FIELD_PREPARED_BUNDLE_READY")
            self.assertTrue(manifest["payload_sha256"])
            manifest["schema_version"] = COMPACT_SCHEMA_VERSION - 1
            (prepared / "prepared_bundle_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "run --mode prepare"):
                runner.verify_bundle(prepared)


class CompactStoreTest(unittest.TestCase):
    def _fixture(self, root):
        prepared = root / "prepared"
        compact = prepared / "compact"
        news = compact / "news"
        behavior = compact / "behaviors/train"
        vocab = prepared / "vocab"
        news.mkdir(parents=True)
        behavior.mkdir(parents=True)
        vocab.mkdir(parents=True)
        (vocab / "did.tsv").write_text(
            "0\t<PAD>\t0\n1\t<UNK>\t0\n2\tN1\t1\n3\tN2\t1\n4\tN3\t1\n",
            encoding="utf-8")
        dids = 5
        values = {
            "present": np.asarray([0, 0, 1, 1, 1], np.bool_),
            "source_split": np.zeros(dids, np.uint8),
            "cat": np.asarray([1, 1, 2, 2, 2], np.int32),
            "sub_cat": np.asarray([1, 1, 2, 2, 2], np.int32),
            "title_spans": np.asarray([[0, 0], [0, 0], [0, 1], [1, 2], [2, 3]], np.int64),
            "abstract_spans": np.zeros((dids, 2), np.int64),
            "title_entities_spans": np.zeros((dids, 2), np.int64),
            "abstract_entities_spans": np.zeros((dids, 2), np.int64),
        }
        for name, value in values.items():
            np.save(news / (name + ".npy"), value, allow_pickle=False)
        np.asarray([12, 13, 14], dtype="<i4").tofile(news / "title.i32")
        for field in ("abstract", "title_entities", "abstract_entities"):
            (news / (field + ".i32")).touch()
        np.save(behavior / "uid.npy", np.asarray([2, 3], np.int32))
        np.save(behavior / "impression_id.npy", np.asarray([b"10", b"11"], dtype="S32"))
        np.save(behavior / "history_offsets.npy", np.asarray([0, 1, 3], np.int64))
        np.save(behavior / "candidate_offsets.npy", np.asarray([0, 2, 3], np.int64))
        np.asarray([2, 3, 2], dtype="<i4").tofile(behavior / "history_did.i32")
        np.asarray([3, 4, 2], dtype="<i4").tofile(behavior / "candidate_did.i32")
        np.asarray([1, 0, 1], dtype="i1").tofile(behavior / "click.i8")
        layout = {
            "vocab": {
                "uid_embedding_rows": 4,
                "sizes": {
                    "uid": 4, "did": 5, "cat": 3, "sub_cat": 3,
                    "entity": 3, "entity_type": 3, "word": 20,
                },
            },
            "splits": {
                "train": {
                    "impressions": 2, "candidates": 3, "history_values": 3,
                    "impression_base": 1, "candidate_base": 1,
                }
            },
        }
        (compact / "layout.json").write_text(json.dumps(layout), encoding="utf-8")
        (compact / "compact_manifest.json").write_text(
            json.dumps({"status": "MIND_COMPACT_MEMMAP_READY",
                        "identity": {"sha256": "fixture"},
                        "schema_version": COMPACT_SCHEMA_VERSION}), encoding="utf-8")
        return prepared

    def test_packed_evaluation_buckets_then_restores_candidate_order(self):
        from mind_news_metadata.training_runtime import iter_compact_scores

        with tempfile.TemporaryDirectory() as folder:
            prepared = self._fixture(Path(folder))
            behavior = prepared / "compact/behaviors/train"
            np.save(behavior / "history_offsets.npy", np.asarray([0, 2, 3]))
            store = CompactNewsBatchStore(prepared)
            forward_order = []
            shard_sizes = []

            def score(shards):
                scores = []
                shard_sizes.append([len(meta) for _, _, meta in shards])
                for features, _, metadata in shards:
                    self.assertIn("text_news", features)
                    self.assertNotIn("his_title_tokens", features)
                    self.assertEqual(len(features["his_text_rows"]), len(metadata))
                    forward_order.extend(row["candidate_id"] for row in metadata)
                    np.testing.assert_array_equal(features["text_news"][features["cur_text_rows"]],
                                                  features["did"])
                    scores.extend(features["did"] / 10)
                return scores

            ((metadata, labels, scores),) = iter_compact_scores(store, "train", 2, None, score, replicas=2)
            self.assertEqual(forward_order, [3, 1, 2])
            self.assertEqual(shard_sizes, [[1, 1], [1]])
            self.assertEqual([row["candidate_id"] for row in metadata], [1, 2, 3])
            np.testing.assert_array_equal(labels, [1, 0, 1])
            np.testing.assert_allclose(scores, [0.3, 0.4, 0.2])
            forward_order.clear()
            ((metadata, labels, scores),) = iter_compact_scores(store, "train", 1, 1, score)
            self.assertEqual(forward_order, [1])
            self.assertEqual([row["position"] for row in metadata], [0])
            np.testing.assert_array_equal(labels, [1])
            np.testing.assert_allclose(scores, [0.3])

    def _sqlite_fixture(self, root):
        path = root / "stage01.sqlite"
        conn = init_db(path)
        threshold = 1_000_010
        vocab_rows = [
            ("uid", 0, "<PAD>", 0), ("uid", 1, "<UNK>", 0),
            ("uid", 2, "U1", threshold), ("uid", 3, "U2", threshold),
        ]
        conn.executemany("INSERT INTO vocab VALUES(?,?,?,?)", vocab_rows)
        from mind_config import CONFIG_DATA
        shared = CONFIG_DATA["shared_architecture"]
        zeros = {
            "title": [0] * shared["max_title_tokens"],
            "abstract": [0] * shared["max_abstract_tokens"],
            "title_entities": [0] * shared["max_title_entities"],
            "abstract_entities": [0] * shared["max_abstract_entities"],
        }
        for did, news_id, first_token in ((2, "N1", 12), (3, "N2", 13), (4, "N3", 14)):
            title = list(zeros["title"])
            title[0] = first_token
            conn.execute(
                "INSERT INTO news VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (did, news_id, "train", 2, 2, pack_ids(title),
                 pack_ids(zeros["abstract"]), None,
                 pack_ids(zeros["title_entities"]), pack_ids(zeros["title_entities"]),
                 pack_ids(zeros["abstract_entities"]), pack_ids(zeros["abstract_entities"])))
        conn.executemany(
            "INSERT INTO impressions VALUES(?,?,?,?,?,?,?,?)",
            [(1, "train", 1, "10", 2, "T", pack_ids([2]), 1),
             (2, "train", 2, "11", 3, "T", pack_ids([3, 2]), 2)])
        conn.executemany(
            "INSERT INTO candidates VALUES(?,?,?,?)",
            [(1, 1, 3, 0), (2, 1, 4, 1), (3, 2, 2, 0)])
        conn.executemany(
            "INSERT INTO labels VALUES(?,?,?)",
            [(1, 1, 1), (2, 0, 1), (3, 1, 1)])
        conn.commit()
        conn.close()
        return path

    def test_compact_batch_order_and_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CompactNewsBatchStore(self._fixture(Path(temporary)))
            features, labels, metadata = store.batch("train", limit=3)
            self.assertEqual([row["candidate_id"] for row in metadata], [1, 2, 3])
            self.assertEqual([row["position"] for row in metadata], [0, 1, 0])
            np.testing.assert_array_equal(labels["click"], [1, 0, 1])
            np.testing.assert_array_equal(features["cur_title_tokens"][:, 0], [13, 14, 12])
            np.testing.assert_array_equal(features["his_id"][0, :2], [2, 0])

    def test_compact_keyset_and_impression_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CompactNewsBatchStore(self._fixture(Path(temporary)))
            _, _, metadata = store.batch("train", limit=2, after_key=(1, 0))
            self.assertEqual(
                [(row["line_no"], row["position"]) for row in metadata],
                [(1, 1), (2, 0)])
            _, _, shuffled = store.batch("train", impression_ids=[2, 1])
            self.assertEqual([row["impression_id"] for row in shuffled], ["11", "10", "10"])

    def test_vectorized_loader_handles_missing_news_and_empty_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            prepared = self._fixture(Path(temporary))
            behavior = prepared / "compact/behaviors/train"
            np.save(behavior / "history_offsets.npy", np.asarray([0, 0, 3], np.int64))
            np.asarray([1, 99, 2], dtype="<i4").tofile(behavior / "history_did.i32")
            np.asarray([99, 1, 2], dtype="<i4").tofile(behavior / "candidate_did.i32")
            np.save(behavior / "uid.npy", np.asarray([99, 3], np.int32))
            store = CompactNewsBatchStore(prepared)
            features, labels, metadata = store.batch("train", impression_ids=[2, 1])
            np.testing.assert_array_equal(features["uid"], [3, 1, 1])
            np.testing.assert_array_equal(features["his_id"][0, :3], [1, 99, 2])
            np.testing.assert_array_equal(features["his_title_tokens"][0, :3, 0], [0, 0, 12])
            np.testing.assert_array_equal(features["his_title_tokens"][1:], 0)
            np.testing.assert_array_equal(features["cur_title_tokens"][:, 0], [12, 0, 0])
            self.assertEqual([m["news_id"] for m in metadata], ["N1", None, None])
            features2, labels2, metadata2 = store.batch("train", impression_ids=[2, 1], include_metadata=False)
            self.assertIsNone(metadata2)
            for key in features:
                np.testing.assert_array_equal(features[key], features2[key])

    def test_compact_batch_matches_sqlite_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compact = CompactNewsBatchStore(self._fixture(root))
            sqlite = NewsBatchStore(self._sqlite_fixture(root))
            compact_batch = compact.batch("train", limit=3)
            sqlite_batch = sqlite.batch("train", limit=3)
            self.assertEqual(set(compact_batch[0]), set(sqlite_batch[0]))
            for key in compact_batch[0]:
                actual = compact_batch[0][key]
                expected = sqlite_batch[0][key]
                padding = [(0, end - size) for size, end in zip(actual.shape, expected.shape)]
                np.testing.assert_array_equal(
                    np.pad(actual, padding), expected, err_msg=key)
            np.testing.assert_array_equal(
                compact_batch[1]["click"], sqlite_batch[1]["click"])
            np.testing.assert_array_equal(
                compact_batch[1]["labeled"], sqlite_batch[1]["labeled"])
            self.assertEqual(compact_batch[2], sqlite_batch[2])
            for partition in range(5):
                compact_part = compact.batch(
                    "train", impression_ids=[1, 2], partition=partition)
                sqlite_part = sqlite.batch(
                    "train", impression_ids=[1, 2], partition=partition)
                self.assertEqual(compact_part[2], sqlite_part[2])
                np.testing.assert_array_equal(
                    compact_part[1]["click"], sqlite_part[1]["click"])

    def test_compact_behavior_builder_preserves_order_and_null_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            history_text = " ".join(["N1"] + ["N2"] * 201)
            specs = {
                "train": "1\tU1\tT\t{}\tN3-1 N2-0\n".format(history_text),
                "dev": "2\tU1\tT\tN1\tN2-1\n",
                "test": "3\tU1\tT\tN2\tN1\n",
            }
            manifest = {"splits": {}}
            for split, text in specs.items():
                folder = data / ("MINDlarge_" + split)
                folder.mkdir(parents=True)
                (folder / "behaviors.tsv").write_text(text, encoding="utf-8")
                history_count = len(history_text.split()) if split == "train" else 1
                candidate_count = 2 if split == "train" else 1
                manifest["splits"]["MINDlarge_" + split] = {
                    "files": {"behaviors.tsv": {
                        "rows": 1, "history_tokens": history_count,
                        "candidate_tokens": candidate_count,
                    }}
                }
            compact = root / "prepared/compact"
            metadata, membership = build_behaviors(
                data, compact,
                {"uid": {"U1": 2}, "did": {"N1": 2, "N2": 3, "N3": 4}},
                manifest)
            self.assertEqual(metadata["train"]["candidates"], 2)
            history = np.fromfile(
                compact / "behaviors/train/history_did.i32", dtype="<i4")
            candidates = np.fromfile(
                compact / "behaviors/train/candidate_did.i32", dtype="<i4")
            test_click = np.fromfile(
                compact / "behaviors/test/click.i8", dtype="i1")
            np.testing.assert_array_equal(history, [3] * 201 + [2])
            np.testing.assert_array_equal(candidates, [4, 3])
            np.testing.assert_array_equal(test_click, [-1])
            np.testing.assert_array_equal(membership, [2, 3, 4])

    def test_full_text_history_and_entities_reach_all_compact_features(self):
        from mind_news_metadata.training_runtime import bucketed_training_update
        from mind_news_metadata.word_embedding import build_corpus_compact

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prepared = self._fixture(root)
            compact = prepared / "compact"
            data = root / "raw"
            for split in ("train", "dev", "test"):
                folder = data / ("MINDlarge_" + split)
                folder.mkdir(parents=True)
                (folder / "news.tsv").touch()
            title = " ".join(["12"] * 35 + ["13"])
            abstract = " ".join(["14"] * 55 + ["15"])
            entities = [{"WikidataId": f"Q{i}", "Type": "T" if i % 2 else ""}
                        for i in range(33)]
            title_entities = json.dumps(entities[:12])
            abstract_entities = json.dumps(entities)
            short_entities = '[{"WikidataId":"QShort","Type":"U"}]'
            (data / "MINDlarge_train/news.tsv").write_text(
                f"N1\tc\ts\t{title}\t{abstract}\turl\t{title_entities}\t{abstract_entities}\n"
                f"N2\tc\ts\t16\t\turl\t{short_entities}\t{short_entities}\n")
            tokenizer = SimpleNamespace(
                encode=lambda text, **_: [101, *map(int, text.split()), 102])
            maps = {"did": {"N1": 2, "N2": 3}, "cat": {"c": 2}, "sub_cat": {"s": 2},
                    "entity": {**{f"Q{i}": i + 2 for i in range(33)}, "QShort": 35},
                    "entity_type": {"T": 2, "U": 3}}
            build_news(data, compact, maps, tokenizer, 5)

            behavior = compact / "behaviors/train"
            history = [3] * 201 + [2]
            np.asarray(history, dtype="<i4").tofile(behavior / "history_did.i32")
            np.save(behavior / "history_offsets.npy", np.asarray([0, 0, len(history)]))
            layout_path = compact / "layout.json"
            layout = json.loads(layout_path.read_text())
            layout["splits"]["train"]["history_values"] = len(history)
            layout_path.write_text(json.dumps(layout))

            store = CompactNewsBatchStore(prepared)
            features, _, _ = store.batch("train", offset=2)
            np.testing.assert_array_equal(features["his_id"][0], history)
            for branch, last, length, entity_count in (
                    ("title", 13, 36, 12), ("abstract", 15, 56, 33)):
                self.assertEqual(features[f"cur_{branch}_tokens"][0, length - 1], last)
                self.assertEqual(features[f"his_{branch}_tokens"][0, 201, length - 1], last)
                ids = list(range(2, 2 + entity_count))
                types = [2 if i % 2 else 0 for i in range(entity_count)]
                np.testing.assert_array_equal(features[f"{branch}_entities"][0], ids)
                np.testing.assert_array_equal(features[f"{branch}_entity_types"][0], types)
                np.testing.assert_array_equal(
                    features[f"his_{branch}_merge_entities"][0], [35] * 201 + ids)
                np.testing.assert_array_equal(
                    features[f"his_{branch}_merge_entity_types"][0], [3] * 201 + types)
            self.assertEqual(features["his_cats"][0, 201], 2)
            self.assertEqual(features["his_sub_cats"][0, 201], 2)
            empty, _, _ = store.batch("train", limit=1)
            self.assertEqual(empty["his_abstract_tokens"].shape, (1, 1, 1))
            np.testing.assert_array_equal(empty["his_abstract_tokens"], 0)
            np.testing.assert_array_equal(empty["his_abstract_merge_entities"], [[0]])

            candidates, impressions = store.select_candidates("train", impression_ids=[2, 1])
            np.testing.assert_array_equal(candidates, [2, 0, 1])
            microbatches, labels = bucketed_training_update(store, candidates, impressions, 2)
            self.assertEqual([batch["his_text_rows"].shape for batch in microbatches],
                             [(2, 1), (1, 202)])
            self.assertEqual([batch["his_abstract_merge_entities"].shape for batch in microbatches],
                             [(2, 1), (1, 234)])
            np.testing.assert_array_equal(microbatches[0]["did"], [3, 4])
            np.testing.assert_array_equal(microbatches[1]["did"], [2])
            np.testing.assert_array_equal(labels, [1, 0, 1])
            short, long = microbatches
            self.assertEqual(len(short["text_abstract_word_ids"]), 0)
            np.testing.assert_array_equal(long["text_news"], [0, 2, 3])
            np.testing.assert_array_equal(long["his_text_rows"][0], [2] * 201 + [1])
            np.testing.assert_array_equal(long["text_title_word_ids"], [12] * 35 + [13, 16])
            np.testing.assert_array_equal(long["text_abstract_word_ids"], [14] * 55 + [15])
            np.testing.assert_array_equal(long["text_abstract_word_rows"], [1] * 56)

            from mind_news_metadata.compact_data import read_input_limits
            legacy = read_input_limits(ROOT / "configs/input_limits_legacy.json")
            truncated = CompactNewsBatchStore(prepared, input_limits=legacy)
            np.testing.assert_array_equal(truncated.history_lengths("train", impressions), [200, 0, 0])
            dense, _, _ = truncated.batch("train", offset=2)
            np.testing.assert_array_equal(dense["his_id"], [[3] * 200])
            np.testing.assert_array_equal(dense["cur_title_tokens"], [[12] * 30])
            np.testing.assert_array_equal(dense["cur_abstract_tokens"], [[14] * 50])
            np.testing.assert_array_equal(dense["title_entities"], [list(range(2, 11))])
            np.testing.assert_array_equal(dense["abstract_entities"], [list(range(2, 32))])
            np.testing.assert_array_equal(dense["his_title_merge_entities"], [[35] * 50])
            np.testing.assert_array_equal(dense["his_abstract_merge_entity_types"], [[3] * 10])
            batches, y = bucketed_training_update(truncated, candidates, impressions, 2)
            np.testing.assert_array_equal(y, labels)
            short, long = batches
            self.assertEqual(short["his_title_text_rows"].shape, (2, 1))
            self.assertEqual(long["his_title_text_rows"].shape, (1, 50))
            self.assertEqual(long["his_abstract_text_rows"].shape, (1, 10))
            np.testing.assert_array_equal(long["text_title_word_ids"], [12] * 30 + [16])
            np.testing.assert_array_equal(long["text_abstract_word_ids"], [14] * 50)

            # A DID outside the branch-specific history window is not packed
            # for that branch, even when its tokens are used by another branch.
            partial = CompactNewsBatchStore(prepared, input_limits={"max_history_titles": 200})
            packed = partial.batch_selection("train", np.array([0]), np.array([1]), packed_text=True)[0]
            self.assertEqual(packed["his_title_text_rows"].shape, (1, 200))
            self.assertEqual(packed["his_text_rows"].shape, (1, 202))
            np.testing.assert_array_equal(packed["text_title_word_ids"], [16])
            np.testing.assert_array_equal(packed["text_abstract_word_ids"], [14] * 55 + [15])

            words = prepared / "vocab/word.tsv"
            words.write_text("0\t[PAD]\n" + "".join(f"{i}\tw{i}\n" for i in range(1, 20)))
            corpus = root / "corpus.txt"
            build_corpus_compact(prepared, words, corpus)
            docs = [line.split() for line in corpus.read_text().splitlines()]
            self.assertEqual(docs[:2], [["w12"] * 35 + ["w13"], ["w14"] * 55 + ["w15"]])

    def test_compact_partition_count_matches_per_impression_sampling(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = CompactNewsBatchStore(self._fixture(Path(temporary)))
            ids = store.impression_ids("train")
            groups = store.candidate_groups("train", ids)
            seed = TRAINING_CONFIG["partition_base_seed"]
            for partition in range(TRAINING_CONFIG["partition_count"]):
                counted = store.count_selected_partition(ids, partition, seed)
                positives = negatives = impressions = 0
                for impression_id in ids:
                    group = groups[int(impression_id)]
                    keep = partition_for_impression(
                        group["click"], group["positions"], group["impression_id"],
                        partition, base_seed=seed, split="train")
                    selected = group["click"][keep]
                    positives += int(np.count_nonzero(selected == 1))
                    negatives += int(np.count_nonzero(selected == 0))
                    impressions += 1
                self.assertEqual(counted, (positives, negatives, impressions))
            with self.assertRaises(ValueError):
                store.count_selected_partition([99], 0, seed)


class PartitionCountTest(unittest.TestCase):
    def test_offset_count_matches_partition_function(self):
        rng = np.random.RandomState(20261110)
        widths = rng.randint(0, 41, size=400)
        widths[10] = 0
        offsets = np.zeros(len(widths) + 1, np.int64)
        offsets[1:] = np.cumsum(widths)
        clicks = rng.randint(0, 2, size=int(offsets[-1])).astype(np.int8)
        tokens = np.asarray(
            ["imp-{}".format(i).encode("utf-8") for i in range(len(widths))], dtype="S32")
        selected = rng.permutation(len(widths))[:250]
        total_negatives = 0
        for local in selected:
            start, stop = int(offsets[local]), int(offsets[local + 1])
            total_negatives += int(np.count_nonzero(clicks[start:stop] == 0))
        counted_negatives = 0
        positive_counts = []
        for partition in range(5):
            got = count_partition_from_offsets(
                clicks, offsets, tokens, selected, partition, 20261110, progress=False)
            positives = negatives = impressions = 0
            for local in selected:
                start, stop = int(offsets[local]), int(offsets[local + 1])
                if start == stop:
                    continue
                labels = clicks[start:stop].astype(np.int64)
                keep = partition_for_impression(
                    labels, np.arange(stop - start),
                    bytes(tokens[int(local)]).rstrip(b"\0").decode("utf-8"),
                    partition, partitions=5, base_seed=20261110, split="train")
                chosen = labels[keep]
                positives += int(np.count_nonzero(chosen == 1))
                negatives += int(np.count_nonzero(chosen == 0))
                impressions += 1
            self.assertEqual(got, (positives, negatives, impressions))
            counted_negatives += negatives
            positive_counts.append(positives)
        self.assertEqual(counted_negatives, total_negatives)
        self.assertEqual(len(set(positive_counts)), 1)

    def test_offset_count_rejects_bad_inputs(self):
        clicks = np.asarray([1, 0, -1], np.int8)
        offsets = np.asarray([0, 3], np.int64)
        tokens = np.asarray([b"9"], dtype="S32")
        with self.assertRaisesRegex(ValueError, "unlabeled"):
            count_partition_from_offsets(clicks, offsets, tokens, [0], 0, 1, progress=False)
        clicks = np.asarray([1, 2], np.int8)
        offsets = np.asarray([0, 2], np.int64)
        with self.assertRaisesRegex(ValueError, "binary"):
            count_partition_from_offsets(clicks, offsets, tokens, [0], 0, 1, progress=False)
        with self.assertRaisesRegex(ValueError, "outside configured range"):
            count_partition_from_offsets(
                np.asarray([1, 0], np.int8), offsets, tokens, [0], 5, 1, progress=False)


if __name__ == "__main__":
    unittest.main()
