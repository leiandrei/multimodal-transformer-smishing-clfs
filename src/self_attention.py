from typing import Optional
import tensorflow as tf
from keras.layers import Dropout, Layer


class MultiHeadSelfAttention(Layer):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
        **kwargs) -> None:

        super().__init__(**kwargs)

        if embed_dim % num_heads != 0:
            raise ValueError( f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
        
        self.embed_dim: int = embed_dim
        self.num_heads: int = num_heads
        self.head_dim: int = embed_dim // num_heads
        self.wq = tf.keras.layers.Dense(embed_dim)
        self.wk = tf.keras.layers.Dense(embed_dim)
        self.wv = tf.keras.layers.Dense(embed_dim)
        self.wo = tf.keras.layers.Dense(embed_dim)
        self.dropout = Dropout(dropout_rate)

    def _split_heads(self, x: tf.Tensor, batch_size: tf.Tensor) -> tf.Tensor:
        reshaped = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(reshaped, perm=[0, 2, 1, 3])

    def call(self, inputs: tf.Tensor, mask: Optional[tf.Tensor] = None,
        training: Optional[bool] = None) -> tf.Tensor:
        
        try:
            batch_size = tf.shape(inputs)[0]
            q = self._split_heads(self.wq(inputs), batch_size)
            k = self._split_heads(self.wk(inputs), batch_size)
            v = self._split_heads(self.wv(inputs), batch_size)

            dk = tf.cast(self.head_dim, dtype=tf.float32)
            scores = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(dk)

            if mask is not None:
                padding_mask = tf.cast(tf.equal(mask, 0), dtype=tf.float32)
                padding_mask = padding_mask[:, tf.newaxis, tf.newaxis, :]
                scores = scores + (padding_mask * -1e9)

            attention_weights = tf.nn.softmax(scores, axis=-1)
            attention_weights = self.dropout(attention_weights, training=training)

            context = tf.matmul(attention_weights, v)
            context = tf.transpose(context, perm=[0, 2, 1, 3])
            concat_context = tf.reshape(context, (batch_size, -1, self.embed_dim))

            return self.wo(concat_context)
        
        except Exception as exc:
            raise RuntimeError(f"Self-attention forward pass failed: {exc}") from exc