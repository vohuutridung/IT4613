"""Microbatch accumulation with sparse embeddings and one distributed Adam update.

Each replica receives one microbatch at a time. Sparse gradients are coalesced
locally at every step; gradient communication happens at the optimizer update.
Loss scaling retries the same batch on overflow, without advancing Adam or the
sampling/LR cursors. All state needed to resume is checkpointed.
"""
import numpy as np
import tensorflow as tf

from .training_runtime import batch_layout


def make_strategy(replicas, allow_cpu=False):
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if replicas < 1:
        raise ValueError("replicas must be positive")
    if len(gpus) < replicas:
        if allow_cpu and replicas == 1:
            return tf.distribute.OneDeviceStrategy("/CPU:0")
        raise ValueError("requested {} GPUs, TensorFlow sees {}; use --replicas 1 "
                         "--allow-cpu for a CPU smoke test".format(replicas, len(gpus)))
    return tf.distribute.MirroredStrategy(
        devices=["/GPU:{}".format(i) for i in range(replicas)])


class LossScaleState(tf.Module):
    def __init__(self, mixed):
        super().__init__(name="loss_scale")
        self.scale = tf.Variable(32768.0 if mixed else 1.0, trainable=False)
        self.good_updates = tf.Variable(0, dtype=tf.int64, trainable=False)


class DistributedTrainer:
    def __init__(self, strategy, model, optimizer, effective_batch, batch_size,
                 precision="mixed_float16", xla=False):
        self.strategy, self.model, self.optimizer = strategy, model, optimizer
        self.layout = batch_layout(effective_batch, batch_size, strategy.num_replicas_in_sync)
        self.variables = tuple(model.trainable_variables)
        self.batch_size, self.effective_batch = batch_size, effective_batch
        self.replicas = strategy.num_replicas_in_sync
        self.mixed = precision == "mixed_float16"
        self.loss_scale = LossScaleState(self.mixed)
        self.overflow_retries = 0
        self.micro_gradients = (tf.function(self._micro_gradients, jit_compile=True,
                                           reduce_retracing=True) if xla else self._micro_gradients)
        self.accumulate = tf.function(self._accumulate, reduce_retracing=True)
        self.finish = tf.function(self._finish, reduce_retracing=True)
        self.apply = tf.function(self._apply, reduce_retracing=True)

    def _micro_gradients(self, features, labels, weights, normalizer, scale):
        with tf.GradientTape() as tape:
            logits = tf.cast(self.model(features, training=True)["logits"], tf.float32)
            loss = tf.reduce_sum(tf.nn.sigmoid_cross_entropy_with_logits(
                labels=labels, logits=logits) * weights)
            scaled = (loss / normalizer) * scale
        grads = tape.gradient(scaled, self.variables)
        if any(g is None for g in grads):
            raise ValueError("trainable variable has no gradient")
        return loss, grads

    def _replica_accumulate(self, features, labels, weight, normalizer, scale, previous):
        loss, grads = self.micro_gradients(features, labels, weight, normalizer, scale)
        prior_loss, prior_grads = previous if previous is not None else (0.0, (None,) * len(grads))
        merged = []
        for grad, prior in zip(grads, prior_grads):
            if isinstance(grad, tf.IndexedSlices):
                values, indices = tf.cast(grad.values, tf.float32), grad.indices
                if prior is not None:
                    values = tf.concat((prior.values, values), axis=0)
                    indices = tf.concat((prior.indices, indices), axis=0)
                # Bound the stored gradient by unique embedding IDs instead of
                # retaining one gradient row for every embedding lookup.
                unique, segments = tf.unique(indices)
                values = tf.math.unsorted_segment_sum(values, segments, tf.shape(unique)[0])
                merged.append(tf.IndexedSlices(values, unique, grad.dense_shape))
            else:
                values = tf.cast(grad, tf.float32)
                merged.append(values if prior is None else prior + values)
        return prior_loss + loss, tuple(merged)

    def _accumulate(self, features, labels, weights, normalizer, scale, previous):
        return self.strategy.run(
            self._replica_accumulate, args=(features, labels, weights, normalizer, scale, previous))

    def _finish(self, accumulated, scale):
        def replica_finish(loss, grads):
            unscaled, checks = [], [tf.math.is_finite(loss)]
            for grad in grads:
                if isinstance(grad, tf.IndexedSlices):
                    values = grad.values / scale
                    unscaled.append(tf.IndexedSlices(values, grad.indices, grad.dense_shape))
                else:
                    values = grad / scale
                    unscaled.append(values)
                checks.append(tf.reduce_all(tf.math.is_finite(values)))
            return tuple(unscaled), tf.cast(tf.reduce_all(tf.stack(checks)), tf.int32)

        loss, prior_grads = accumulated
        grads, finite = self.strategy.run(replica_finish, args=(loss, prior_grads))
        return (self.strategy.reduce(tf.distribute.ReduceOp.SUM, loss, axis=None),
                grads, self.strategy.reduce(tf.distribute.ReduceOp.SUM, finite, axis=None))

    def compute(self, microbatches, labels, normalizer, scale):
        accumulated = None
        for start in range(0, len(microbatches), self.replicas):
            group = microbatches[start:start + self.replicas]
            packed = "text_news" in group[0]

            def distribute(context):
                replica = int(context.replica_id_in_sync_group)
                with tf.device(self.strategy.extended.worker_devices[replica]):
                    if replica < len(group):
                        features = group[replica]
                        offset = (start + replica) * self.batch_size
                        local_labels = labels[offset:offset + self.batch_size]
                        weight = 1.0
                    else:
                        # Keep all replicas in the last collective. A single
                        # zero-weight row has no effect on the update.
                        if packed:
                            features = {
                                key: value[:0] if key.startswith("text_") and key != "text_news"
                                else np.zeros((1,) * value.ndim, dtype=value.dtype)
                                for key, value in group[0].items()
                            }
                        else:
                            features = {key: np.zeros_like(value[:1])
                                        for key, value in group[0].items()}
                        local_labels = np.zeros(1, dtype=np.float32)
                        weight = 0.0
                    return ({key: tf.convert_to_tensor(value, tf.int32)
                             for key, value in features.items()},
                            tf.convert_to_tensor(local_labels),
                            tf.constant(weight, tf.float32))

            inputs = self.strategy.experimental_distribute_values_from_function(distribute)
            accumulated = self.accumulate(*inputs, normalizer, scale, accumulated)
        return self.finish(accumulated, scale)

    def _apply(self, grads):
        def replica_apply(local_grads):
            self.optimizer.apply_gradients(zip(local_grads, self.variables))
        self.strategy.run(replica_apply, args=(grads,))

    def train_batch(self, features, labels):
        """Train from already dense arrays, as used by the legacy data reader."""
        microbatches = tuple(
            {key: value[start:start + self.batch_size] for key, value in features.items()}
            for start in range(0, len(labels), self.batch_size))
        return self.train_microbatches(microbatches, labels)

    def train_microbatches(self, microbatches, labels):
        labels = np.asarray(labels, dtype=np.float32)
        count = len(labels)
        if not 0 < count <= self.effective_batch:
            raise ValueError("invalid effective batch length")
        if len(microbatches) != (count + self.batch_size - 1) // self.batch_size:
            raise ValueError("microbatches do not match the effective batch length")
        for start, features in enumerate(microbatches):
            expected = min(self.batch_size, count - start * self.batch_size)
            if any(len(value) != expected for key, value in features.items()
                   if not key.startswith("text_")):
                raise ValueError("microbatch feature rows do not match the labels")
        normalizer = tf.constant(float(count))
        for _ in range(32):
            loss, grads, finite = self.compute(
                microbatches, labels, normalizer, self.loss_scale.scale.read_value())
            if int(finite.numpy()) == self.replicas:
                self.apply(grads)
                if self.mixed:
                    self.loss_scale.good_updates.assign_add(1)
                    if int(self.loss_scale.good_updates.numpy()) >= 2000:
                        self.loss_scale.scale.assign(tf.minimum(self.loss_scale.scale * 2, 16777216.0))
                        self.loss_scale.good_updates.assign(0)
                return float(loss.numpy())
            if not self.mixed or float(self.loss_scale.scale.numpy()) <= 1.0:
                raise FloatingPointError("non-finite loss/gradients at loss scale 1; batch was not applied")
            self.overflow_retries += 1
            self.loss_scale.scale.assign(tf.maximum(self.loss_scale.scale / 2, 1.0))
            self.loss_scale.good_updates.assign(0)
        raise FloatingPointError("loss scaling could not produce finite gradients")
