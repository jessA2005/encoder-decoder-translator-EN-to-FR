import json
import numpy as np
import tensorflow as tf

import config
from data import load_splits, get_tokenizers, encode_split
from model import build_models
from metrics import masked_loss, evaluate


def main():
    splits = load_splits()
    en_tok, fr_tok = get_tokenizers(splits["train"])
    en_pad = en_tok.token_to_id("[PAD]")
    fr_pad = fr_tok.token_to_id("[PAD]")

    train = encode_split(splits["train"], en_tok, fr_tok)
    val = encode_split(splits["validation"], en_tok, fr_tok)

    print(
        "train sentences:", len(train["en"]),
        "| validation sentences:", len(val["en"])
    )

    encoder, decoder = build_models(
        en_tok.get_vocab_size(),
        fr_tok.get_vocab_size()
    )

    optimizer = tf.keras.optimizers.Adam(
        config.LEARNING_RATE,
        clipnorm=1.0
    )

    @tf.function(reduce_retracing=True)
    def train_step(en, fr_in, fr_tar):
        with tf.GradientTape() as tape:
            enc_out, h, c = encoder(en, training=True)

            preds, _, _, _ = decoder(
                fr_in,
                h,
                c,
                enc_out,
                encoder_mask=tf.not_equal(en, en_pad),
                training=True
            )

            loss = masked_loss(fr_tar, preds, fr_pad)

        variables = (
            encoder.trainable_variables
            + decoder.trainable_variables
        )

        gradients = tape.gradient(loss, variables)
        optimizer.apply_gradients(zip(gradients, variables))

        return loss

    n = len(train["en"])

   
    train_ds = tf.data.Dataset.from_tensor_slices(
        (
            train["en"],
            train["fr_in"],
            train["fr_tar"]
        )
    )

    train_ds = (
        train_ds
        .shuffle(20000)
        .batch(config.BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    subset = np.random.RandomState(0).choice(
        n,
        min(config.TRAIN_EVAL_SUBSET, n),
        replace=False
    )

    history = []
    best_val = float("inf")
    bad = 0
    lr = config.LEARNING_RATE

    for epoch in range(1, config.MAX_EPOCHS + 1):

        for b, (en, fr_in, fr_tar) in enumerate(train_ds, 1):
            loss = train_step(en, fr_in, fr_tar)

            if b % 200 == 0:
                print(
                    f"Epoch {epoch}, batch {b}, "
                    f"loss {float(loss):.4f}"
                )

        # Evaluate after each epoch
        tr = evaluate(
            encoder, decoder, train,
            en_pad, fr_pad,
            indices=subset
        )

        va = evaluate(
            encoder, decoder, val,
            en_pad, fr_pad
        )

        history.append({
            "epoch": epoch,
            "lr": lr,
            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "val_loss": va["loss"],
            "val_acc": va["acc"]
        })

        with open(config.HISTORY_PATH, "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"\nEpoch {epoch}: "
            f"train loss {tr['loss']:.3f} "
            f"acc {tr['acc']:.2f}% | "
            f"val loss {va['loss']:.3f} "
            f"acc {va['acc']:.2f}%\n"
        )

        if va["loss"] < best_val:
            best_val = va["loss"]
            bad = 0

            encoder.save_weights(
                config.path("encoder_best.weights.h5")
            )
            decoder.save_weights(
                config.path("decoder_best.weights.h5")
            )

            print("  -> new best model saved")

        else:
            bad += 1
            lr *= 0.5
            optimizer.learning_rate.assign(lr)

            if bad >= config.PATIENCE:
                print("Validation stopped improving. Stopping.")
                break

    print("Done :)")


if __name__ == "__main__":
    main()
