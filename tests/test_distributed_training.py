"""Run with TF 2.15.1; uses two logical CPUs unless MIND_TEST_GPUS=1.

Checks distributed sparse Adam against a single full-batch reference, including
duplicate embedding indices, short batches, mixed precision, and checkpoint
continuation. Run this file in a fresh process so CPU devices can be configured.
"""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HAS_TF = importlib.util.find_spec("tensorflow") is not None
if HAS_TF:
    import tensorflow as tf
    if os.environ.get("MIND_TEST_GPUS") == "1":
        gpus = tf.config.list_physical_devices("GPU")
        if len(gpus) < 2:
            raise RuntimeError("MIND_TEST_GPUS=1 requires two visible GPUs")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        DEVICES = ["/GPU:0", "/GPU:1"]
    else:
        cpu = tf.config.list_physical_devices("CPU")[0]
        tf.config.set_logical_device_configuration(cpu, [
            tf.config.LogicalDeviceConfiguration(), tf.config.LogicalDeviceConfiguration()])
        DEVICES = ["/CPU:0", "/CPU:1"]
    from mind_news_metadata.distributed_training import DistributedTrainer
    from mind_news_metadata.field_encoder import MaskedAttention, DinAttention

    class TinyModel(tf.keras.Model):
        def __init__(self):
            super().__init__()
            self.embedding = tf.keras.layers.Embedding(13, 4,
                embeddings_initializer=tf.keras.initializers.RandomUniform(seed=12))
            self.head = tf.keras.layers.Dense(1, dtype="float32",
                kernel_initializer=tf.keras.initializers.GlorotUniform(seed=13))

        def call(self, features, training=False):
            value = tf.reduce_sum(self.embedding(features["ids"]), axis=1)
            return {"logits": tf.squeeze(self.head(value), axis=-1)}


@unittest.skipUnless(HAS_TF, "TensorFlow 2.15.1 is required")
class DistributedTrainingTest(unittest.TestCase):
    def tearDown(self):
        tf.keras.mixed_precision.set_global_policy("float32")

    def test_inference_accepts_only_the_known_execution_migration(self):
        from mind_news_metadata.full_pipeline import _PRE_PACKED_EVALUATION, _PRE_PACKED_PREDICTION
        from mind_news_metadata.prediction import (
            _LEGACY_PREDICTION_SHA256, _GRAPH_PREDICTION_SHA256,
            _PRE_PARALLEL_PIPELINE_SHA256, _PRE_MICROBATCH_PADDING, _PRE_PACKED_TEXT,
            validate_inference_implementation)
        path = "mind_news_metadata/prediction.py"
        saved = {path: _LEGACY_PREDICTION_SHA256, "model.py": "original"}
        current = {path: "updated", "model.py": "original"}
        validate_inference_implementation(saved, current)
        validate_inference_implementation(current, current)
        for previous in (_PRE_MICROBATCH_PADDING, _PRE_PACKED_TEXT, _PRE_PACKED_EVALUATION,
                         _PRE_PACKED_PREDICTION):
            old_v3 = {**previous, "model.py": "original"}
            current_v3 = {**dict.fromkeys(previous, "current"), "model.py": "original"}
            validate_inference_implementation(old_v3, current_v3)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                validate_inference_implementation(old_v3, {**current_v3, "model.py": "changed"})
        pipeline = "mind_news_metadata/full_pipeline.py"
        for prediction_hash in (_LEGACY_PREDICTION_SHA256, _GRAPH_PREDICTION_SHA256):
            validate_inference_implementation(
                {path: prediction_hash, pipeline: _PRE_PARALLEL_PIPELINE_SHA256, "model.py": "original"},
                {path: "updated", pipeline: "parallel-predict-cli", "model.py": "original"})
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_inference_implementation(
                {path: _GRAPH_PREDICTION_SHA256, pipeline: "unknown", "model.py": "original"},
                {path: "updated", pipeline: "parallel-predict-cli", "model.py": "original"})
        for incompatible in (None, {path: "unknown", "model.py": "original"},
                             {path: _LEGACY_PREDICTION_SHA256, "model.py": "changed"}):
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                validate_inference_implementation(incompatible, current)

        from mind_news_metadata.full_pipeline import (
            _PRE_INPUT_LIMITS, implementation_fingerprint, pre_ablation_fingerprint,
        )
        current = implementation_fingerprint()
        pre_ablation = pre_ablation_fingerprint(current)
        validate_inference_implementation(pre_ablation, current, input_limits={"max_history": 1})
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_inference_implementation(pre_ablation, current, ablation="wo-din")
        full_run = {**pre_ablation, **_PRE_INPUT_LIMITS}
        validate_inference_implementation(full_run, current)
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            validate_inference_implementation(full_run, current, input_limits={"max_history": 1})

    def test_prediction_graph_parity_single_trace_and_memory(self):
        from test_kaggle_workflow import CompactStoreTest
        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.field_encoder import TitleAbstractMetadataEncoder
        from mind_news_metadata.recommendation_model import NoBodyRecommendationModel
        from mind_news_metadata.prediction import make_predict_step
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        with tempfile.TemporaryDirectory() as folder, tf.device(DEVICES[0]):
            store = CompactNewsBatchStore(CompactStoreTest()._fixture(Path(folder)))
            features, _, _ = store.batch("train", limit=3)
            encoder = TitleAbstractMetadataEncoder(store.vocab_sizes(),
                initialized_test_only=True, initializer_seed=12)
            model = NoBodyRecommendationModel(encoder)
            expected = model(features, training=False)["probabilities"].numpy()
            step = make_predict_step(model, features)
            self.assertEqual(dict(encoder.last_queries), {})
            self.assertIsNone(encoder.entity_din.last_weights)
            for count in (3, 1, 2, 3):
                compact_batch, _, _ = store.batch("train", limit=count)
                for key in ("title_entities", "title_entity_types"):
                    compact_batch[key] = np.pad(compact_batch[key], ((0, 0), (0, count)))
                batch = {k: tf.convert_to_tensor(v) for k, v in compact_batch.items()}
                np.testing.assert_allclose(step(batch).numpy(), expected[:count], rtol=2e-3, atol=2e-4)
            self.assertEqual(step.experimental_get_tracing_count(), 1)
            if os.environ.get("MIND_TEST_PREDICT_STRESS") == "1":
                if not DEVICES[0].startswith("/GPU"):
                    self.skipTest("prediction memory stress requires MIND_TEST_GPUS=1")
                batch = {k: tf.convert_to_tensor(np.tile(v, (22,) + (1,) * (v.ndim - 1))[:64])
                         for k, v in features.items()}
                for _ in range(100):
                    step(batch).numpy()
                baseline = tf.config.experimental.get_memory_info("GPU:0")["current"]
                for _ in range(6500):  # 416,000 candidates, beyond the observed OOM point
                    step(batch).numpy()
                final = tf.config.experimental.get_memory_info("GPU:0")["current"]
                self.assertLess(final - baseline, 64 * 1024 ** 2)

    def test_parallel_prediction_preserves_order_and_short_batches(self):
        from mind_news_metadata.prediction import ParallelPredictor, make_predict_step

        class PredictModel(tf.keras.Model):
            def __init__(self):
                super().__init__()
                self.head = tf.keras.layers.Dense(1, dtype="float32")

            def call(self, features, training=False):
                return {"probabilities": tf.squeeze(self.head(tf.cast(features["ids"], tf.float32)), -1)}

        models = []
        for device in DEVICES:
            with tf.device(device):
                model = PredictModel()
                model({"ids": tf.zeros([1, 3], tf.int32)})
                model.set_weights([np.asarray([[1], [10], [100]], np.float32), np.zeros(1, np.float32)])
                models.append(model)
        sample = {"ids": np.arange(24, dtype=np.int32).reshape(8, 3)}
        with tf.device(DEVICES[0]):
            reference = make_predict_step(models[0], sample)
        with ParallelPredictor(models, DEVICES, sample) as parallel:
            for count in (8, 7, 1, 3, 8):
                features = {"ids": sample["ids"][:count]}
                np.testing.assert_array_equal(parallel(features), reference(features).numpy())
            self.assertEqual([step.experimental_get_tracing_count() for step in parallel.steps], [1, 1])
            # The barrier requires both workers to be in forward concurrently.
            # This catches a sequential implementation that joins too early.
            from threading import Barrier
            barrier = Barrier(2)
            def concurrent_step(features):
                barrier.wait(timeout=10)
                return tf.cast(features["ids"][:, 0], tf.float32)
            parallel.steps = [concurrent_step, concurrent_step]
            np.testing.assert_array_equal(parallel(sample), sample["ids"][:, 0])
        with self.assertRaises(RuntimeError):
            parallel(sample)  # executor shutdown on context exit

    def test_packed_prediction_writes_canonical_csv_from_two_replicas(self):
        import csv
        import gzip

        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.prediction import predict
        from test_kaggle_workflow import CompactStoreTest

        class Scorer(tf.keras.Model):
            def call(self, inputs, training=False):
                ids = tf.gather(inputs["text_news"], inputs["cur_text_rows"])
                return {"probabilities": tf.cast(ids, tf.float32) / 10}

        with tempfile.TemporaryDirectory() as folder:
            prepared = CompactStoreTest()._fixture(Path(folder))
            np.save(prepared / "compact/behaviors/train/history_offsets.npy", np.asarray([0, 2, 3]))
            store = CompactNewsBatchStore(prepared)
            output = Path(folder) / "scores.csv.gz"
            config = {"config_sha256": "config", "config": {"inputs": {}, "implementation_fingerprint": {}},
                      "inference_implementation_fingerprint": {}}
            with patch("mind_news_metadata.prediction.prediction_devices", return_value=DEVICES), patch(
                    "mind_news_metadata.prediction.load_run",
                    side_effect=lambda *args: (Scorer(), store, "ckpt-1", config)), patch(
                    "mind_news_metadata.prediction.checkpoint_digest", return_value={"sha256": "ckpt"}):
                manifest = predict(folder, split="train", profile="dev_raw", output=output,
                                   batch_size=2, replicas=2)
            self.assertEqual(manifest["rows"], 3)
            self.assertEqual(manifest["inference_execution"]["text_encoding"], "packed_by_did")
            with gzip.open(output, "rt") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row["impression_id"], row["candidate_position"]) for row in rows],
                             [("10", "0"), ("10", "1"), ("11", "0")])
            np.testing.assert_allclose([float(row["probability"]) for row in rows], [0.3, 0.4, 0.2])

    def build(self, replicas=2, precision="float32", xla=False):
        tf.keras.mixed_precision.set_global_policy(precision)
        strategy = tf.distribute.MirroredStrategy(devices=DEVICES[:replicas])
        with strategy.scope():
            model = TinyModel()
            model({"ids": tf.zeros([1, 3], tf.int32)})
            optimizer = tf.keras.optimizers.Adam(0.001, jit_compile=False)
            optimizer.build(model.trainable_variables)
        trainer = DistributedTrainer(strategy, model, optimizer, 24, 4,
                                     precision=precision, xla=xla)
        return model, optimizer, trainer

    @staticmethod
    def batch(count):
        return {"ids": (np.arange(count * 3).reshape(count, 3) % 7).astype(np.int32)}, (
            np.arange(count) % 2).astype(np.float32)

    def test_sparse_distributed_adam_matches_full_batch(self):
        model, optimizer, trainer = self.build()
        reference, ref_optimizer, ref_trainer = self.build(replicas=1)
        reference.set_weights(model.get_weights())
        # Count=1 leaves the second replica with exclusively zero-weight padding.
        for count in (24, 19, 1, 24):
            x, y = self.batch(count)
            with tf.GradientTape() as tape:
                logits = reference(x)["logits"]
                loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=y, logits=logits))
            grads = tape.gradient(loss, reference.trainable_variables)
            # Apply the reference under its own strategy, with one replica.
            ref_trainer.strategy.run(
                lambda: ref_optimizer.apply_gradients(zip(grads, reference.trainable_variables)))
            actual_loss = trainer.train_batch(x, y) / count
            self.assertAlmostEqual(actual_loss, float(loss.numpy()), places=5)
            for actual, expected in zip(model.get_weights(), reference.get_weights()):
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(int(optimizer.iterations.numpy()), 4)

    def test_mixed_precision_and_empty_attention_are_finite(self):
        model, optimizer, trainer = self.build(precision="mixed_float16")
        x, y = self.batch(19)
        self.assertTrue(np.isfinite(trainer.train_batch(x, y)))
        self.assertEqual(int(optimizer.iterations.numpy()), 1)
        values = tf.zeros([2, 3, 100], tf.float16)
        mask = tf.zeros([2, 3], tf.bool)
        pooled, weights = MaskedAttention()(values, mask)
        din = DinAttention()(tf.zeros([2, 100], tf.float16), values, mask)
        np.testing.assert_array_equal(pooled.numpy(), 0)
        np.testing.assert_array_equal(weights.numpy(), 0)
        np.testing.assert_array_equal(din.numpy(), 0)

    def test_checkpoint_continuation_matches_uninterrupted(self):
        model, opt, trainer = self.build(precision="mixed_float16")
        x, y = self.batch(24)
        trainer.train_batch(x, y)
        with tempfile.TemporaryDirectory() as folder:
            prefix = tf.train.Checkpoint(model=model, optimizer=opt, loss_scale=trainer.loss_scale).save(folder + "/ckpt")
            trainer.train_batch(x, y)
            expected = model.get_weights()
            restored, restored_opt, restored_trainer = self.build(precision="mixed_float16")
            tf.train.Checkpoint(model=restored, optimizer=restored_opt,
                                loss_scale=restored_trainer.loss_scale).restore(prefix).assert_consumed()
            restored_trainer.train_batch(x, y)
            for actual, target in zip(restored.get_weights(), expected):
                np.testing.assert_allclose(actual, target, rtol=2e-5, atol=2e-6)
            self.assertEqual(int(restored_opt.iterations.numpy()), 2)

    def test_full_15field_model_mixed_precision_step(self):
        from test_kaggle_workflow import CompactStoreTest
        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.field_encoder import TitleAbstractMetadataEncoder
        from mind_news_metadata.full_pipeline import (
            _candidate_cursor_key, iter_compact_training_updates, iter_train_batches,
        )
        from mind_news_metadata.recommendation_model import NoBodyRecommendationModel
        with tempfile.TemporaryDirectory() as folder:
            store = CompactNewsBatchStore(CompactStoreTest()._fixture(Path(folder)))
            features, _, _ = store.batch("train", limit=3)
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
            strategy = tf.distribute.MirroredStrategy(devices=DEVICES)
            with strategy.scope():
                encoder = TitleAbstractMetadataEncoder(store.vocab_sizes(),
                    initialized_test_only=True, initializer_seed=12)
                model = NoBodyRecommendationModel(encoder)
                model({k: tf.convert_to_tensor(v) for k, v in features.items()})
                optimizer = tf.keras.optimizers.Adam(0.001, jit_compile=False)
                optimizer.build(model.trainable_variables)
            trainer = DistributedTrainer(strategy, model, optimizer, 4, 1)
            partition = next(p for p in range(5) if store.count_selected_partition(
                store.impression_ids("train"), p, 42)[:2] == (2, 1))
            canonical = list(iter_train_batches(store, partition, seed=42))
            ((batches, y, cursor),) = iter_compact_training_updates(store, partition, 42, 4, 1)
            self.assertEqual([batch["his_id"].shape[1] for batch in batches], [1, 1, 2])
            self.assertEqual(_candidate_cursor_key(cursor), _candidate_cursor_key(canonical[-1][2][-1]))
            with patch.object(store, "batch_selection", side_effect=AssertionError("replay built features")):
                self.assertEqual(list(iter_compact_training_updates(
                    store, partition, 42, 4, 1, replay=3, saved_last_key=_candidate_cursor_key(cursor))), [])
            self.assertTrue(np.isfinite(trainer.train_microbatches(batches, y)))
            self.assertEqual(int(optimizer.iterations.numpy()), 1)

    def test_packed_text_matches_dense_forward_and_gradients(self):
        from test_kaggle_workflow import CompactStoreTest
        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.field_encoder import TitleAbstractMetadataEncoder
        from mind_news_metadata.recommendation_model import FieldInteraction, NoBodyRecommendationModel
        with tempfile.TemporaryDirectory() as folder:
            prepared = CompactStoreTest()._fixture(Path(folder))
            news = prepared / "compact/news"
            np.save(news / "title_spans.npy", np.asarray([[0, 0], [0, 0], [0, 3], [3, 5], [5, 5]]))
            np.asarray([12, 13, 0, 13, 14], dtype="<i4").tofile(news / "title.i32")
            store = CompactNewsBatchStore(prepared)
            selection = store.select_candidates("train", limit=3)
            dense = store.batch_selection("train", *selection)[0]
            packed = store.batch_selection("train", *selection, packed_text=True)[0]
            encoder = TitleAbstractMetadataEncoder(store.vocab_sizes(),
                initialized_test_only=True, initializer_seed=12)
            model = NoBodyRecommendationModel(encoder)
            with tf.GradientTape() as tape:
                dense_result = model(dense)
                dense_loss = tf.reduce_sum(dense_result["logits"])
            dense_grad = tape.gradient(dense_loss, encoder.word_emb.trainable_variables[0])
            with tf.GradientTape() as tape:
                packed_result = model(packed)
                packed_loss = tf.reduce_sum(packed_result["logits"])
            packed_grad = tape.gradient(packed_loss, encoder.word_emb.trainable_variables[0])
            np.testing.assert_allclose(packed_result["stacked_fields"], dense_result["stacked_fields"],
                                       rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(packed_result["logits"], dense_result["logits"], rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(tf.convert_to_tensor(packed_grad), tf.convert_to_tensor(dense_grad),
                                       rtol=2e-5, atol=2e-6)
            fields = dense_result["stacked_fields"].numpy()
            expected = np.stack([(fields[:, i] * fields[:, j]).sum(axis=1)
                                 for i, j in FieldInteraction.PAIRS], axis=1)
            np.testing.assert_allclose(dense_result["pairwise_dots"], expected, rtol=2e-5, atol=2e-6)

            truncated = CompactNewsBatchStore(prepared, input_limits={
                "max_title_tokens": 1, "max_history_titles": 1, "max_history_abstracts": 2})
            dense = truncated.batch_selection("train", *selection)[0]
            packed = truncated.batch_selection("train", *selection, packed_text=True)[0]
            np.testing.assert_allclose(model(packed)["stacked_fields"],
                                       model(dense)["stacked_fields"], rtol=2e-5, atol=2e-6)

    def test_ablation_fields_dense_packed_gradients_and_checkpoint(self):
        from test_kaggle_workflow import CompactStoreTest
        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.field_encoder import TitleAbstractMetadataEncoder
        from mind_news_metadata.recommendation_model import NoBodyRecommendationModel

        variants = {
            "full": (1605, ()),
            "wo-din": (1605, ()),
            "wo-pairwise": (1500, ()),
            "wo-user-id": (1491, ("uid",)),
            "wo-news-id": (1378, ("did", "his_id")),
            "wo-title": (1378, ("cur_title", "his_title")),
            "wo-entity": (1155, ("title_entities", "abstract_entities",
                                 "his_title_merge_entities", "his_abstract_merge_entities")),
            "wo-abstract": (1378, ("cur_abstract", "his_abstract")),
            "wo-category": (1155, ("cat", "sub_cat", "his_cats", "his_sub_cats")),
        }
        with tempfile.TemporaryDirectory() as folder:
            store = CompactNewsBatchStore(CompactStoreTest()._fixture(Path(folder)))
            selection = store.select_candidates("train", limit=3)
            dense = store.batch_selection("train", *selection)[0]
            packed = store.batch_selection("train", *selection, packed_text=True)[0]

            def build(variant):
                encoder = TitleAbstractMetadataEncoder(store.vocab_sizes(), ablation=variant,
                    initialized_test_only=True, initializer_seed=12)
                return NoBodyRecommendationModel(encoder)

            for variant, (width, removed) in variants.items():
                with self.subTest(variant=variant):
                    model = build(variant)
                    with tf.GradientTape() as tape:
                        result = model(packed, training=True)
                        loss = tf.reduce_sum(result["logits"])
                    gradients = tape.gradient(loss, model.trainable_variables)
                    self.assertTrue(all(gradient is not None for gradient in gradients))
                    expected_fields = tuple(field for field in TitleAbstractMetadataEncoder.FIELD_ORDER
                                            if field not in removed)
                    self.assertEqual(tuple(result["fields"]), expected_fields)
                    self.assertEqual(result["interaction"].shape, (3, width))
                    self.assertEqual(int(result["pairwise_dots"].shape[1]),
                                     width - 100 * len(expected_fields))
                    np.testing.assert_allclose(model(dense)["logits"], result["logits"],
                                               rtol=2e-5, atol=2e-6)
                    if variant == "wo-din":
                        # The first two candidates share a history and have different title tokens.
                        fields = result["fields"]
                        self.assertFalse(np.allclose(fields["cur_title"][0], fields["cur_title"][1]))
                        np.testing.assert_allclose(fields["his_title"][0], fields["his_title"][1])
                        self.assertFalse(any(isinstance(layer, DinAttention) for layer in model.submodules))
                    path = tf.train.Checkpoint(model=model).save(str(Path(folder) / variant))
                    restored = build(variant)
                    restored(dense)
                    tf.train.Checkpoint(model=restored).restore(path).assert_consumed()
                    np.testing.assert_array_equal(restored(packed)["logits"], result["logits"])

    def test_evaluate_reuses_packed_graph_and_keeps_metric_order(self):
        from test_kaggle_workflow import CompactStoreTest
        from mind_news_metadata.compact_data import CompactNewsBatchStore
        from mind_news_metadata.full_pipeline import evaluate
        from mind_news_metadata.prediction import make_predict_step

        class Scorer(tf.keras.Model):
            def call(self, inputs, training=False):
                ids = tf.cast(inputs["did"], tf.float32)
                return {"probabilities": ids / 10}

        with tempfile.TemporaryDirectory() as folder:
            store = CompactNewsBatchStore(CompactStoreTest()._fixture(Path(folder)))
            model = Scorer()
            with patch("mind_news_metadata.prediction.make_predict_step", wraps=make_predict_step) as make_step:
                report = evaluate(model, store, split="train", profile="test", train_dids={3}, batch_size=1)
            self.assertEqual(make_step.call_count, 1)
            self.assertIn("text_news", make_step.call_args.args[1])
            self.assertEqual(report["candidates"], 3)
            self.assertEqual(report["metrics"]["group_count"], 2)
            self.assertEqual(report["metrics"]["valid_groups_only"], {
                "auc": 1.0, "mrr_all_positives": 1.0, "ndcg@5": 1.0, "ndcg@10": 1.0,
            })

    def test_overflow_retries_without_advancing_adam(self):
        _, optimizer, trainer = self.build(precision="mixed_float16")
        original = trainer.compute
        attempts = []
        def overflow_once(*args):
            attempts.append(int(optimizer.iterations.numpy()))
            loss, grads, finite = original(*args)
            if len(attempts) == 1:
                finite = tf.constant(0)
            return loss, grads, finite
        trainer.compute = overflow_once
        x, y = self.batch(24)
        trainer.train_batch(x, y)
        self.assertEqual(attempts[0:2], [0, 0])
        self.assertEqual(int(optimizer.iterations.numpy()), 1)
        self.assertGreaterEqual(trainer.overflow_retries, 1)

    def test_pipeline_resume_preserves_candidates_and_optimizer(self):
        from mind_news_metadata.full_pipeline import run_train

        class Store:
            compact = True
            def __init__(self, root):
                self.db_path = str(root)
            def impression_ids(self, split):
                return np.asarray([1, 2])
            def count_selected_partition(self, ids, partition, seed):
                return 27, 28, 2
            def batch(self, split, limit=None, impression_ids=None, **kwargs):
                ids = [1] if impression_ids is None else impression_ids
                features, labels, metadata = [], [], []
                for iid in ids:
                    start, stop = (0, 28) if int(iid) == 1 else (28, 55)
                    for i in range(start, stop):
                        features.append([i % 7, (i + 1) % 7, i % 7])
                        labels.append(i % 2)
                        metadata.append({"candidate_id": i + 1, "impression_id": str(iid),
                                         "position": i - start, "line_no": int(iid), "split": split})
                if limit is not None:
                    features, labels, metadata = features[:limit], labels[:limit], metadata[:limit]
                return {"ids": np.asarray(features, np.int32)}, {
                    "click": np.asarray(labels), "labeled": np.ones(len(labels), np.bool_)}, metadata

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            seen_limits = []
            def model_factory(db, input_limits=None, *, ablation=None):
                seen_limits.append((input_limits, ablation))
                return TinyModel(), Store(db), {"matrix_sha256": "fixture"}
            identity = {"fingerprint": {"fixture": True}, "location": {"fixture": True}}
            with patch("mind_news_metadata.full_pipeline.make_strategy",
                       side_effect=lambda *a, **k: tf.distribute.MirroredStrategy(devices=DEVICES)), patch(
                    "mind_news_metadata.full_pipeline.make_model", side_effect=model_factory), patch(
                    "mind_news_metadata.full_pipeline.locked_artifacts", return_value=identity):
                options = dict(effective_batch=24, microbatch=4, replicas=2, precision="float32",
                               db_path=root, checkpoint_every=1, prefetch=2)
                limits = {"max_history": 1}
                complete = run_train(output_dir=root / "complete", input_limits=limits,
                                     ablation="wo-category", **options)
                first = run_train(output_dir=root / "resume", stop_after_updates_this_run=1,
                                  input_limits=limits, ablation="wo-category", **options)
                with self.assertRaisesRegex(ValueError, "input limits that differ"):
                    run_train(output_dir=root / "resume", resume=True,
                              input_limits={"max_history": 2}, **options)
                with self.assertRaisesRegex(ValueError, "ablation that differs"):
                    run_train(output_dir=root / "resume", resume=True, ablation="full", **options)
                resumed = run_train(output_dir=root / "resume", resume=True, **options)
            self.assertEqual(seen_limits, [(limits, "wo-category")] * 3)
            self.assertEqual(resumed["input_limits"], limits)
            self.assertEqual(resumed["ablation"], "wo-category")
            self.assertEqual(first["examples_seen_total"], 24)
            self.assertEqual(resumed["examples_seen_total"], 55)
            self.assertEqual(resumed["optimizer_iterations"], 3)
            self.assertEqual(resumed["sampling_cursor_last_candidate_key"],
                             complete["sampling_cursor_last_candidate_key"])
            a = tf.train.load_checkpoint(complete["latest_checkpoint"])
            b = tf.train.load_checkpoint(resumed["latest_checkpoint"])
            for key in a.get_variable_to_shape_map():
                if key.startswith(("model/", "optimizer/")):
                    np.testing.assert_allclose(a.get_tensor(key), b.get_tensor(key), rtol=2e-5, atol=2e-6)

    @unittest.skipUnless(os.environ.get("MIND_TEST_XLA") == "1", "opt-in XLA compatibility test")
    def test_xla_sparse_step(self):
        _, _, trainer = self.build(xla=True)
        x, y = self.batch(24)
        self.assertTrue(np.isfinite(trainer.train_batch(x, y)))


if __name__ == "__main__":
    unittest.main()
