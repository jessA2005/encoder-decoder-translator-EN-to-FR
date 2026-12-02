"""Evaluate the best saved model on the TEST set and print example translations.
Run:  python test.py"""
import re
import tensorflow as tf

import config
from data import load_splits, get_tokenizers, encode_split
from model import build_models
from metrics import evaluate


def clean_french(text):
    """Clean  spacing around apostrophes, hyphens, and punctuation."""
    text = re.sub(r"\s+", " ", text).strip()
    # Rejoin French elisions and apostrophes ("l ' idée" -> "l'idée", "qu ' il" -> "qu'il")
    text = re.sub(
        r"\b([cdjlmnst]|qu|jusqu|lorsqu|puisqu|quoiqu)\s*['’]\s*",
        r"\1'",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*['’]\s*", "'", text)
    # Rejoin hyphenated words ("peut - être" -> "peut-être")
    text = re.sub(r"\s*-\s*", "-", text)
    # Remove spaces before punctuation and closing brackets
    text = re.sub(r"\s+([,.;:!?%\]\)}])", r"\1", text)
    # Remove spaces after opening brackets/quotes and before closing quotes
    text = re.sub(r"([\[\(\{«“])\s+", r"\1", text)
    text = re.sub(r"\s+([»”])", r"\1", text)
    return text



def translate(sentence, encoder, decoder, en_tok, fr_tok,
              max_length=80, beam_width=4, alpha=0.6):

    en_pad = en_tok.token_to_id("[PAD]")
    fr_pad = fr_tok.token_to_id("[PAD]")
    bos = fr_tok.token_to_id("[BOS]")
    eos = fr_tok.token_to_id("[EOS]")

    en_in = tf.constant(
        [en_tok.encode(sentence).ids],
        dtype=tf.int32
    )

    mask = tf.not_equal(en_in, en_pad)
    enc_out, initial_h, initial_c = encoder(
        en_in, training=False
    )

    
    beams = [([bos], 0.0, initial_h, initial_c)]
    finished = []

    def normalized_score(beam):
        tokens, score, _, _ = beam
        length = len(tokens) - 1
        if tokens[-1] == eos:
            length -= 1

        length = max(length, 1)
        penalty = ((5 + length) / 6) ** alpha
        return score / penalty

    for _ in range(max_length):
        candidates = []

        for tokens, score, h, c in beams:
            dec_in = tf.constant([[tokens[-1]]], dtype=tf.int32)

            preds, new_h, new_c, _ = decoder(
                dec_in,
                h,
                c,
                enc_out,
                encoder_mask=mask,
                training=False
            )

            log_probs = tf.nn.log_softmax(preds[0, -1, :])

           
            vocab_ids = tf.range(tf.shape(log_probs)[0])
            forbidden = tf.logical_or(
                tf.equal(vocab_ids, fr_pad),
                tf.equal(vocab_ids, bos)
            )
            log_probs = tf.where(
                forbidden,
                tf.constant(-1e9, dtype=log_probs.dtype),
                log_probs
            )

            top_values, top_indices = tf.math.top_k(
                log_probs,
                k=beam_width
            )

            for value, index in zip(
                top_values.numpy(), top_indices.numpy()
            ):
                token = int(index)
                new_tokens = tokens + [token]
                new_score = score + float(value)

                new_beam = (
                    new_tokens,
                    new_score,
                    new_h,
                    new_c
                )

                if token == eos:
                    finished.append(new_beam)
                else:
                    candidates.append(new_beam)

        # Keep the best completed translations.
        finished = sorted(
            finished,
            key=normalized_score,
            reverse=True
        )[:beam_width]

        # Keep the best unfinished translations.
        beams = sorted(
            candidates,
            key=normalized_score,
            reverse=True
        )[:beam_width]

        if not beams:
            break

    pool = finished if finished else beams

    if not pool:
        return ""

    best = max(pool, key=normalized_score)
    output_ids = best[0][1:]

    if output_ids and output_ids[-1] == eos:
        output_ids = output_ids[:-1]

    return clean_french(fr_tok.decode(output_ids))



def main():
    en_tok, fr_tok = get_tokenizers()          # loads the saved tokenizers
    en_pad, fr_pad = en_tok.token_to_id("[PAD]"), fr_tok.token_to_id("[PAD]")

    encoder, decoder = build_models(en_tok.get_vocab_size(), fr_tok.get_vocab_size())
    encoder.load_weights(config.path("encoder_best.weights.h5"))
    decoder.load_weights(config.path("decoder_best.weights.h5"))

    splits = load_splits()
    test = encode_split(splits["test"], en_tok, fr_tok)
    r = evaluate(encoder, decoder, test, en_pad, fr_pad)
    print(f"TEST  loss {r['loss']:.3f} | token accuracy {r['acc']:.2f}% | perplexity {r['ppl']:.1f}\n")

    for i in range(5):
        ex = splits["test"][i]["translation"]
        print("English  :", ex["en"])
        print("Reference:", ex["fr"])
        print("Model    :", translate(ex["en"], encoder, decoder, en_tok, fr_tok, beam_width=4))
        print("-" * 60)


if __name__ == "__main__":
    main()
