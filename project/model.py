"""Encoder, Bahdanau attention and Decoder (same design as before, plus dropout)."""
import tensorflow as tf
import config
from tensorflow.keras.layers import Bidirectional

class Encoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, units, dropout):
        super().__init__()

        self.embedding = tf.keras.layers.Embedding(
            vocab_size, embedding_dim, mask_zero=False
        )

        self.drop_in = tf.keras.layers.Dropout(dropout)

        # Each direction has half the units.
        # Combined output and states have the original size.
        self.lstm = Bidirectional(
            tf.keras.layers.LSTM(
                units // 2,
                return_sequences=True,
                return_state=True
            ),
            merge_mode="concat"
        )

        self.drop_out = tf.keras.layers.Dropout(dropout)

    def call(self, inputs, training=False):

        mask = tf.not_equal(inputs, 0)

        x = self.drop_in(
            self.embedding(inputs),
            training=training
        )

        output, forward_h, forward_c, backward_h, backward_c = (
            self.lstm(x, mask=mask, training=training)
        )

        # Combine forward and backward states
        hidden = tf.concat([forward_h, backward_h], axis=-1)
        cell = tf.concat([forward_c, backward_c], axis=-1)

        output = self.drop_out(output, training=training)

        return output, hidden, cell



class BahdanauAttention(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.supports_masking = True
        self.W1 = tf.keras.layers.Dense(units)
        self.W2 = tf.keras.layers.Dense(units)
        self.V = tf.keras.layers.Dense(1)

    def call(self, query, values, mask=None):
        query_with_t = tf.expand_dims(query, 1)
        score = tf.squeeze(self.V(tf.nn.tanh(self.W1(values) + self.W2(query_with_t))), axis=-1)
        if mask is not None:
            score = tf.where(mask, score, tf.cast(-1e9, score.dtype))
        weights = tf.nn.softmax(score, axis=1)
        context = tf.reduce_sum(values * tf.expand_dims(weights, -1), axis=1)
        return context, weights


class Decoder(tf.keras.Model):
    def __init__(self, vocab_size, embedding_dim, units, attention, dropout):
        super().__init__()
        self.units = units
        self.attention = attention
        self.embedding = tf.keras.layers.Embedding(vocab_size, embedding_dim, mask_zero=False)
        self.drop_in = tf.keras.layers.Dropout(dropout)
        self.lstm_cell = tf.keras.layers.LSTMCell(units)
        self.drop_out = tf.keras.layers.Dropout(dropout)
        self.fc = tf.keras.layers.Dense(vocab_size)

    def call(self, inputs, hidden_state, cell_state, encoder_output,
             encoder_mask=None, training=False):
        embedded = self.drop_in(self.embedding(inputs), training=training)
        steps = tf.shape(embedded)[1]

        predictions_array = tf.TensorArray(dtype=tf.float32, size=steps)
        attention_array = tf.TensorArray(dtype=tf.float32, size=steps)

        def condition(t, h, c, preds, attn):
            return t < steps

        def body(t, h, c, preds, attn):
            context, weights = self.attention(h, encoder_output, mask=encoder_mask)
            x = tf.concat([embedded[:, t, :], context], axis=-1)
            output, states = self.lstm_cell(x, states=[h, c])
            h, c = states
            output = self.drop_out(output, training=training)
            preds = preds.write(t, self.fc(output))
            attn = attn.write(t, weights)
            return t + 1, h, c, preds, attn

        _, hidden_state, cell_state, predictions_array, attention_array = tf.while_loop(
            condition, body,
            (tf.constant(0), hidden_state, cell_state, predictions_array, attention_array),
            parallel_iterations=1,
        )
        predictions = tf.transpose(predictions_array.stack(), perm=[1, 0, 2])
        attention_weights = tf.transpose(attention_array.stack(), perm=[1, 0, 2])
        return predictions, hidden_state, cell_state, attention_weights


def build_models(en_vocab_size, fr_vocab_size):
    """Creates the encoder/decoder and builds their weights with a dummy forward pass
    (needed before load_weights can work)."""
    encoder = Encoder(en_vocab_size, config.EMBEDDING_DIM, config.UNITS, config.DROPOUT)
    attention = BahdanauAttention(config.UNITS)
    decoder = Decoder(fr_vocab_size, config.EMBEDDING_DIM, config.UNITS, attention, config.DROPOUT)

    en = tf.constant([[4, 5, 6]], dtype=tf.int32)
    fr = tf.constant([[2, 4]], dtype=tf.int32)
    out, h, c = encoder(en)
    decoder(fr, h, c, out, encoder_mask=tf.not_equal(en, 0))
    return encoder, decoder
