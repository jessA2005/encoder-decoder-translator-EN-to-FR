"""English-to-French translation using the trained Encoder-Decoder model.
Run:
  python translate.py
  python translate.py "Your English sentence here"
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import config
from data import get_tokenizers
from model import build_models
from test import translate


def main():
    print("Loading tokenizers and model...")
    en_tok, fr_tok = get_tokenizers()
    encoder, decoder = build_models(en_tok.get_vocab_size(), fr_tok.get_vocab_size())
    encoder.load_weights(config.path("encoder_best.weights.h5"))
    decoder.load_weights(config.path("decoder_best.weights.h5"))

    # One-off command-line prompt: python translate.py "Hello world"
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:]).strip()
        if prompt:
            print("French:", translate(prompt, encoder, decoder, en_tok, fr_tok))
        return

    # Interactive prompt loop
    print("Ready! Enter an English sentence to translate (or 'q' to quit).\n")
    while True:
        try:
            prompt = input("English > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not prompt:
            continue
        if prompt.lower() in {"q", "quit", "exit"}:
            break

        french = translate(prompt, encoder, decoder, en_tok, fr_tok)
        print(f"French  > {french}\n")


if __name__ == "__main__":
    main()
