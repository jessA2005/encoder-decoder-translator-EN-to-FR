"""Loss and accuracy helpers shared by train.py and test.py."""
import numpy as np
import tensorflow as tf
import config

loss_object = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")


def masked_loss(real, predictions, pad_id):
    loss = loss_object(real, predictions)
    mask = tf.cast(tf.not_equal(real, pad_id), loss.dtype)
    return tf.reduce_sum(loss * mask) / tf.reduce_sum(mask)


def evaluate(encoder, decoder, data, en_pad_id, fr_pad_id, indices=None,
             batch_size=config.BATCH_SIZE):
    """Loss / token accuracy / perplexity with dropout OFF.
    Accuracy uses teacher forcing (decoder sees the correct previous word)."""
    if indices is None:
        indices = np.arange(len(data["en"]))
    loss_sum = correct = total = 0.0

    for s in range(0, len(indices), batch_size):
        idx = indices[s:s + batch_size]
        en = tf.constant(data["en"][idx])
        fr_in = tf.constant(data["fr_in"][idx])
        fr_tar = tf.constant(data["fr_tar"][idx])

        enc_out, h, c = encoder(en, training=False)
        preds, _, _, _ = decoder(fr_in, h, c, enc_out,
                                 encoder_mask=tf.not_equal(en, en_pad_id), training=False)

        per_tok = loss_object(fr_tar, preds)
        m = tf.cast(tf.not_equal(fr_tar, fr_pad_id), per_tok.dtype)
        hit = tf.cast(tf.equal(tf.argmax(preds, -1, output_type=tf.int32), fr_tar), m.dtype)

        loss_sum += float(tf.reduce_sum(per_tok * m))
        correct += float(tf.reduce_sum(hit * m))
        total += float(tf.reduce_sum(m))

    loss = loss_sum / total
    return {"loss": loss, "acc": correct / total * 100, "ppl": float(np.exp(loss))}
