# English-to-French Neural Machine Translation (Encoder–Decoder + Bahdanau Attention)

This project is an end-to-end Neural Machine Translation (NMT) system built from scratch in TensorFlow/Keras. It translates conversational English into French using a Bidirectional LSTM **Encoder–Decoder** architecture paired with **Bahdanau Attention**, trained on real-world TED Talk transcripts from the **IWSLT 2017** dataset.

---

## 1. How the Model Works

Rather than compressing an entire English sentence into a single fixed-size vector, the model reads the sentence in both directions and dynamically focuses on the most relevant words as it generates each French token.

### Architecture Breakdown (`model.py`)
* **Bidirectional Encoder:**
  * Converts English subword tokens into 256-dimensional embeddings (`vocab_size=8000`) with `Dropout(0.3)`.
  * Passes the sequence through a **Bidirectional LSTM** (`256` units forward + `256` units backward = `512` total hidden units) so every word representation captures both past and future context.
* **Bahdanau (Additive) Attention:**
  * At every decoding step, compares the decoder's current hidden state ($h_{t-1}$) against all masked encoder outputs ($H$) to compute soft alignment weights, building a fresh context vector tailored to the next word being translated.
* **Autoregressive Decoder:**
  * Embeds the previous French token (`256` dims, `Dropout(0.3)`), concatenates it with the attention context vector, and updates an `LSTMCell(512)`.
  * Projects the output through `Dropout(0.3)` and a final `Dense(8000)` layer to predict the next French token.

---

## 2. Dataset & Tokenization (`data.py`)

* **Dataset:** [IWSLT 2017 (`en-fr`)](https://huggingface.co/datasets/IWSLT/iwslt2017) — transcribed TED Talks covering science, technology, design, and culture.
  * **Training:** 232,825 sentence pairs
  * **Validation:** 890 sentence pairs
  * **Test:** 8,597 sentence pairs
* **Subword Tokenization:**
  * Trained separate English and French **Byte-Pair Encoding (BPE)** tokenizers (`vocab_size=8000`, `min_frequency=2`) with `Whitespace()` pre-tokenization.
  * Used `continuing_subword_prefix="##"` together with a `WordPiece(prefix="##")` decoder so subwords stitch back together into clean, natural words without stray spaces inside them.
  * Framed target sequences with `[BOS]` and `[EOS]` tokens, padded/truncated to `MAX_LEN = 64`.

---

## 3. Training Setup (`config.py`, `train.py`)

| Setting | Value | Why It Was Chosen |
| :--- | :--- | :--- |
| `VOCAB_SIZE` | `8000` | Balances compact model size with broad subword coverage |
| `MAX_LEN` | `64` | Covers standard TED Talk sentence lengths cleanly |
| `EMBEDDING_DIM` | `256` | Rich token representations without excessive memory overhead |
| `UNITS` | `512` | Matches bidirectional encoder (`256 × 2`) and decoder state sizes |
| `DROPOUT` | `0.3` | Prevents overfitting across embeddings and recurrent layers |
| `BATCH_SIZE` | `64` | Streams smoothly via `tf.data.Dataset` with prefetching |
| `LEARNING_RATE` | `1e-3` | Initial Adam rate with gradient clipping (`clipnorm=1.0`) |
| `MAX_EPOCHS` | `30` | Full training horizon with adaptive LR decay (`lr *= 0.5`) |

* **Loss & Optimization (`metrics.py`):** Masked `SparseCategoricalCrossentropy(from_logits=True)` so `[PAD]` tokens never distort gradients or accuracy.
* **Checkpointing:** Saved `encoder_best.weights.h5` and `decoder_best.weights.h5` whenever validation loss hit a new low, halving the learning rate whenever validation stalled.
* **Hardware:** Trained locally on an NVIDIA GeForce RTX 3050 Ti Laptop GPU.

---

## 4. Decoding & Text Cleanup (`test.py`, `translate.py`)

* **Length-Normalized Beam Search:**
  * Instead of picking the single highest-probability word at each step (which often causes repetition loops), the decoder tracks the top `beam_width = 4` hypotheses scored with Wu et al. length normalization ($\alpha = 0.6$):
    $$\text{score}(Y) = \frac{\log P(Y \mid X)}{\left(\frac{5 + \lvert Y \rvert}{6}\right)^{0.6}}$$
  * Blocks `[PAD]` and `[BOS]` tokens during generation and caps sequences at `max_length = 80`.
* **French Typography Cleanup (`clean_french`):**
  * Fixes spacing around French apostrophes and contractions (`l ' idée` $\rightarrow$ `l'idée`), hyphenated compounds (`peut - être` $\rightarrow$ `peut-être`), and punctuation marks.

---

## 5. What Changed Between v1 and v2 & Final Results

The first prototype (v1) suffered from chopped subwords (e.g., `s pag h et ti`) and greedy repetition loops. Upgrading to v2 resolved both issues and improved every evaluation metric:

| Metric / Feature | Prototype (v1) | Final Model (v2) | Impact |
| :--- | :--- | :--- | :--- |
| **Encoder** | Unidirectional LSTM (512) | Bidirectional LSTM (`256 × 2`) | Full left-and-right sentence context |
| **Subword Decoding** | Plain BPE | BPE + `##` `WordPiece` decoder | Clean, intact French words |
| **Decoding Strategy** | Greedy (`argmax`) | Beam Search (`width=4, alpha=0.6`) | Eliminated repetitive phrase loops |
| **Best Epoch** | Epoch 23 | **Epoch 30** | Smooth, steady convergence |
| **Validation Accuracy** | ~58.10% | **~59.55%** | +1.45% improvement |
| **Test Loss** | 1.706 | **1.642** | -0.064 lower error |
| **Test Token Accuracy** | 65.24% | **66.47%** | +1.23% higher accuracy |
| **Test Perplexity** | 5.5 | **5.2** | Tighter next-word confidence |

### Example Translations from the Test Set

* **English:** *Several years ago here at TED, Peter Skillman introduced a design challenge called the marshmallow challenge.*
  * **Reference:** *Il y a plusieurs années, ici à Ted, Peter Skillman a présenté une épreuve de conception appelée l'épreuve du marshmallow.*
  * **Model:** *Il y a quelques années ici à TED, Peter Skillman a introduit un défi de design appelé le défi du marshmallow.*

* **English:** *The marshmallow has to be on top.*
  * **Reference:** *Le marshmallow doit être placé au sommet.*
  * **Model:** *Le marshmallow doit être en haut.*

* **English:** *And, though it seems really simple, it's actually pretty hard because it forces people to collaborate very quickly.*
  * **Reference:** *Bien que cela semble vraiment simple, c'est en fait plutôt difficile, parce que ça oblige les gens à collaborer rapidement.*
  * **Model:** *Et bien qu'il semble très simple, c'est plutôt difficile parce qu'il force les gens à collaborer très rapidement.*

* **English:** *And so, I thought this was an interesting idea, and I incorporated it into a design workshop.*
  * **Reference:** *J'ai trouvé que c'était une idée intéressante, alors je l'ai insérée dans un atelier de conception.*
  * **Model:** *J'ai donc pensé que c'était une idée intéressante, et je l'ai intégrée dans un atelier de design.*

---

## 6. Project Layout & How to Run

```text
project/
├── config.py                  # Hyperparameters, file paths, and training settings
├── data.py                    # IWSLT 2017 loading, BPE/WordPiece tokenizers, padding
├── model.py                   # Bidirectional Encoder, BahdanauAttention, and Decoder
├── metrics.py                 # Masked loss, token accuracy, and perplexity helpers
├── train.py                   # tf.data training loop, LR decay, and checkpoint saving
├── plot.py                    # Plots train vs. validation curves from history.json
├── test.py                    # Evaluates on the test split and prints sample outputs
├── translate.py               # Interactive CLI for translating custom English prompts
└── outputs/
    ├── english_tokenizer.json
    ├── french_tokenizer.json
    ├── encoder_best.weights.h5
    ├── decoder_best.weights.h5
    ├── history.json
    └── curves.png
```

### Quick Start

```bash
# 1. Activate your virtual environment
source ../venv/bin/activate

# 2. Train the model from scratch
python train.py

# 3. Plot accuracy and loss learning curves
python plot.py

# 4. Evaluate on the unseen test split
python test.py

# 5. Translate your own English sentences interactively
python translate.py
```

---

## 7. Known Limitations & Future Ideas

* **Domain & Vocabulary Scope:** Because the model was trained on 8,000 subword tokens from TED Talks, niche everyday words outside that domain (such as specific foods) or ambiguous words (like *yard* $\rightarrow$ *jardin*) can occasionally map to more frequent TED vocabulary. Scaling `VOCAB_SIZE` to `16000`–`32000` would help capture rarer terms.
* **Best Input Length:** The model performs sharpest on single, properly punctuated sentences under ~60 words—matching its `MAX_LEN = 64` training window.
* **Next Steps:** Adding a corpus **BLEU** score (`sacrebleu`) for standardized benchmarking, or experimenting with a multi-head **Transformer** backbone for longer multi-clause passages.