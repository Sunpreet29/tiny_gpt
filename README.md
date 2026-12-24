# tiny_gpt

A GPT-style language model built from scratch in PyTorch, one small and tested step at a time. It is character-level and trained on the Tiny Shakespeare text. The aim is to understand every component well enough to debug it, so each piece is written by hand, checked against PyTorch's own functions where possible, and covered by tests before the next one is added.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Core operations: matrix multiplication and softmax written by hand | Implemented, tested |
| 2 | Training-loop basics: fit `y = 2x + 1` with a custom `DataLoader` loop | Implemented |
| 3 | Character-level tokenizer | Implemented, tested |
| 4 | Bigram language model with train and validation loss | Implemented, tested |
| 5 | Causal self-attention head | Planned |
| 6 | Multi-head attention and position embeddings | Planned |
| 7 | Transformer block, stacked into a small GPT; train and sample text | Planned |

## Results

| Model | Steps | Batch x block | Initial loss | Train loss | Val loss |
|---|---|---|---|---|---|
| Bigram | 3000 | 4 | 4.5064 | 2.4631 | 2.5066 |
| Bigram | 3000 | 32 | 4.5112 | 2.6349 | 2.6784 |

Losses are cross-entropy in nats, averaged over 100 batches with `estimate_loss`.

**Sample output (bigram, 300 characters):**

```
TODO: paste the generated text here
```

## What is in the repo

```
tiny_gpt/
├── ops.py                  # matmul (loops and broadcasting) and numerically stable softmax
├── test_ops.py             # checks both against A @ B and torch.softmax
├── pytorch_basics/
│   └── linear_fit.py       # nn.Linear + SGD fitting y = 2x + 1
├── tokenizer.py            # CharTokenizer: encode / decode, built once from the corpus
├── test_tokenizer.py       # known mapping, round trip, unseen character, full corpus
├── bigram.py               # data pipeline, BigramLanguageModel, training loop, evaluation
└── test_bigram.py          # tensor dtype, split, batch shapes, shift by one, model output
```

**Highlights**
- **`ops.py`:** `matmul_loops` uses plain Python lists, and `matmul_t` uses broadcasting (add a size-1 dimension, multiply, sum). The softmax subtracts the maximum first so large scores such as `[1000, 1001]` do not overflow.
- **`tokenizer.py`:** maps each distinct character to an integer id and back. The vocabulary is built once from the whole text, so ids stay consistent across training, validation and sampling.
- **`bigram.py`:** a contiguous 90/10 train/validation split and a `get_batch` function that returns inputs `x` and targets `y`, where `y` is `x` shifted by one position. The model is a single `nn.Embedding(V, V)` whose output is the next-token logits, trained with cross-entropy and AdamW. `estimate_loss` averages many batches without gradients to give stable train and validation numbers.

## Run it

```bash
python -m venv .venv
# activate the environment, then:
pip install torch pytest
```

Download Tiny Shakespeare from `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` and save it as `data/input.txt` (ignore the `data/` folder).

```bash
python bigram.py          # trains the bigram model and prints train and validation loss
python -m pytest -v       # runs all tests
```

Tests that need `data/input.txt` are skipped if the file is missing.

## What I learned

- **Numerical stability:** the naive softmax `exp(x) / sum(exp(x))` overflows for large scores. Subtracting the maximum gives the same result safely.
- **Learning rate and curvature:** for mean squared error on a linear model, gradient descent is stable only if `lr < 2 / curvature`, where the curvature for the weight is `2 * E[x^2]`. For inputs in `[-5, 5]` that is about 16.7, so the learning rate must stay below roughly 0.12.
- **Next-token targets:** the target for each position is the next token, so `y` is `x` shifted by one. One window of length `T` therefore gives `T` training examples.
- **Shapes:** token ids have shape `(B, T)`, an embedding lookup adds a trailing dimension, and logits have shape `(B, T, V)`. They are flattened to `(B*T, V)` for `cross_entropy`.
- **Sanity checks before training:** a model that guesses uniformly has loss `ln(V)`, which is about 4.17 for 65 characters. With default random weights the starting loss is a little higher, so a value far from that range points to a bug. The starting loss for the bigram model comes around 4.5.
- **Training mechanics:** gradients accumulate across `backward()` calls, so they must be cleared each step. A single-batch loss is noisy, so evaluation averages many batches under `torch.no_grad()`. The training and validation loss stabalize faster for a bigger batch size (e.g. 32) with respect to a smaller one (e.g. 4).
- **Evaluation hygiene:** validation windows must come only from the held-out 10% of the text, and the tokenizer is built once from the full corpus.
