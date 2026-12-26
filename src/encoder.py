from typing import List, Optional, Tuple
import tensorflow as tf
from keras.layers import (
    Add,
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    Layer,
    LayerNormalization,
)
from keras.models import Model
from src.self_attention import MultiHeadSelfAttention


class PositionalEmbedding(Layer):

    def __init__(self, max_len: int, vocab_size: int, embed_dim: int, **kwargs) -> None:
        super().__init__(**kwargs)
        self.max_len: int = max_len
        self.token_emb = Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = Embedding(input_dim=max_len, output_dim=embed_dim)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(inputs)[-1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        embedded_tokens = self.token_emb(inputs)
        embedded_positions = self.pos_emb(positions)
        return embedded_tokens + embedded_positions


class TransformerEncoderBlock(Layer):

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout_rate: float = 0.2,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout_rate=dropout_rate,
        )
        self.dropout1 = Dropout(dropout_rate)
        self.norm1 = LayerNormalization(epsilon=1e-6)
        self.add1 = Add()

        self.ffn_dense1 = Dense(ff_dim, activation="gelu")
        self.ffn_dense2 = Dense(embed_dim)
        self.dropout2 = Dropout(dropout_rate)
        self.norm2 = LayerNormalization(epsilon=1e-6)
        self.add2 = Add()

    def call(
        self,
        inputs: tf.Tensor,
        mask: Optional[tf.Tensor] = None,
        training: Optional[bool] = None
    ) -> tf.Tensor:
        attn_output = self.attention(inputs, mask=mask, training=training)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.norm1(self.add1([inputs, attn_output]))

        ffn_output = self.ffn_dense2(self.ffn_dense1(out1))
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.norm2(self.add2([out1, ffn_output]))


class MultimodalTransformerClassifier(Model):

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        embed_dim: int = 64,
        num_heads: int = 4,
        ff_dim: int = 128,
        num_layers: int = 2,
        tab_dim: int = 32,
        fusion_dim: int = 32,
        dropout_rate: float = 0.3,
        tab_dropout_rate: float = 0.35,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.embedding = PositionalEmbedding(
            max_len=max_len,
            vocab_size=vocab_size,
            embed_dim=embed_dim,
        )
        self.encoder_blocks: List[TransformerEncoderBlock] = [
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout_rate=dropout_rate,
            )
            for _ in range(num_layers)
        ]

        self.tab_dense = Dense(tab_dim, activation="gelu")
        self.tab_norm = LayerNormalization(epsilon=1e-6)
        self.tab_dropout = Dropout(tab_dropout_rate)

        self.concat = Concatenate(axis=-1)
        self.fusion_dense = Dense(fusion_dim, activation="gelu")
        self.fusion_dropout = Dropout(dropout_rate)
        self.classifier = Dense(1, activation="sigmoid")

    def encode_text(
        self,
        text_inputs: tf.Tensor,
        training: Optional[bool] = None
    ) -> tf.Tensor:
        mask = tf.cast(tf.not_equal(text_inputs, 0), dtype=tf.float32)
        x = self.embedding(text_inputs)
        for block in self.encoder_blocks:
            x = block(x, mask=mask, training=training)

        mask_expanded = tf.expand_dims(mask, axis=-1)
        summed = tf.reduce_sum(x * mask_expanded, axis=1)
        token_counts = tf.maximum(tf.reduce_sum(mask_expanded, axis=1), 1.0)
        return summed / token_counts

    def encode(
        self,
        inputs: Tuple[tf.Tensor, tf.Tensor],
        training: Optional[bool] = None
    ) -> tf.Tensor:
        text_inputs, tab_inputs = inputs
        text_repr = self.encode_text(text_inputs, training=training)

        tab_repr = self.tab_dense(tab_inputs)
        tab_repr = self.tab_norm(tab_repr)
        tab_repr = self.tab_dropout(tab_repr, training=training)

        combined = self.concat([text_repr, tab_repr])
        return self.fusion_dense(combined)

    def call(
        self,
        inputs: Tuple[tf.Tensor, tf.Tensor],
        training: Optional[bool] = None
    ) -> tf.Tensor:
        try:
            fused = self.encode(inputs, training=training)
            fused = self.fusion_dropout(fused, training=training)
            return self.classifier(fused)
        except Exception as exc:
            raise RuntimeError(f"Multimodal forward pass failed: {exc}") from exc