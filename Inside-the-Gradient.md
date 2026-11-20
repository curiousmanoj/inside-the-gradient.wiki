# Inside the Gradient

*My notes on training a small neural network and looking inside its updates.*

I like learning by building something small enough that I can follow what the
code is doing. For this project, I wanted to go deeper than calling a model and
reading its prediction. I wanted to understand which numbers change during
training, where the gradients come from, and how words become inputs to a
neural network.

Inside the Gradient is my sentiment-classification experiment in PyTorch.
It starts with random embeddings and weights and learns from a small synthetic
dataset. There are no pretrained weights or external inference APIs, and it
runs on a CPU without an API key.

## What I wanted to inspect

The part I wanted to make concrete was the training step. Saying "backpropagation
updates the model" skips an important distinction: backpropagation computes the
gradients; the optimizer uses them to update the parameters.

I built a browser interface to put those steps next to each other. It shows
the weights before an update, their gradients, and the weights afterward for
the first minibatch of epochs 1-3. It also lets me compare two training recipes
on the same sentence and inspect their loss curves and forward-pass values.

I kept the model small on purpose. This is a way to study the mechanics, not
a production sentiment service or a language model. The
[limitations](#limitations) matter as much as the accuracy numbers.

## From words to a prediction

I used a simple architecture: look up a vector for each word, average those
vectors, and feed the result into a small classifier. That gives me a short
path to follow from the input text to the prediction:

![Model architecture: token IDs, 8-dimensional embeddings, mean pooling, a 16-neuron ReLU hidden layer, and three sentiment outputs.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/inside-the-gradient-layers.png)

*The forward pass turns words into class probabilities. During training,
gradients flow backward to update the embeddings and classifier parameters.*

Both recipes start with random, trainable embeddings and use the same MLP
architecture. Tokenization rules are fixed; the embedding vectors and MLP
weights and biases are learned. Mean pooling discards word order.

The hidden layer has **16 neurons, not 16 layers**. I haven't done a width
search, so I don't treat 16 as an optimal choice.

### How training teaches the word vectors

The vocabulary maps each token to an integer ID. `Embedding(V, 8)` creates a
trainable eight-dimensional row for each of the `V` vocabulary entries. For a
sentence, the fixed tokenizer produces tokens, their IDs retrieve embedding
rows, and the rows are mean-averaged into one 8D sentence vector. The MLP turns
that vector into three logits; softmax converts them to probabilities, and the
loss compares the prediction with the sentiment label.

Backpropagation differentiates through the mean. If a sentence contains `n`
token occurrences, each occurrence receives `1/n` of the sentence-vector
gradient for its retrieved row, so repeated tokens contribute through every
occurrence. SGD or Adam then updates both those embedding rows and the
classifier weights. Repeated across sentences, the shared gradients make
words used in similar sentiment contexts develop useful vector patterns.



### First, turn text into tokens

One distinction I want to keep clear is that I am not training a tokenizer.
I use fixed splitting rules and build a word-to-ID vocabulary from training
text only. The embeddings attached to those IDs are what learn.

These are short excerpts from the code, not standalone scripts; surrounding
setup, type annotations, and tracing are omitted where noted.

**Baseline: preserve the text and split on whitespace.** The core of
[`build_vocabulary()` in assignment_original.py](assignment_original.py#L22)
looks like this:

```python
vocab = Vocabulary()
for example in examples:
    for word in example.split():
        vocab.add_word(word)
return vocab
```

For `"Wonderful movie, wonderful!"`, whitespace splitting produces
`["Wonderful", "movie,", "wonderful!"]`. Capitalization and attached punctuation
remain part of each token. The same splitting rule is used during feature
extraction, so these spellings can occupy separate vocabulary entries.

**Improved: normalize first, then extract words and numbers.**
[`tokenize()` and `prepare()` in model.py](model.py#L31) define the shared
preprocessing used by improved training and inference:

```python
def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+", unicodedata.normalize("NFKC", text).lower())


def prepare(text, variant):
    return " ".join(tokenize(text)) if variant == "improved" else text
```

With this version, the same sentence becomes `["wonderful", "movie", "wonderful"]`.
NFKC normalizes compatible Unicode forms, lowercase merges case variants, and
the regex extracts ASCII-letter words with an optional internal apostrophe,
or digit sequences. This deliberately simple rule drops punctuation and emoji;
it is not a general multilingual tokenizer.

The improved loop applies `prepare(text, "improved")` to training text before
calling the **same** vocabulary builder. Joining normalized tokens into a
space-separated string lets the existing whitespace-based feature extractor
remain unchanged. Baseline preparation returns the original text instead.

### Next, give each token an ID

Both recipes use [`Vocabulary` in util.py](util.py#L7), which reserves PAD=0
and UNK=1. New tokens receive consecutive IDs in first-seen order, starting at 2;
unseen tokens map to UNK. Validation, test, and prediction inputs reuse the
training vocabulary rather than extending it.

The ID itself doesn't carry a sentiment score. It selects an embedding row.
The model averages those rows into eight sentence features, then transforms
them into three logits. This is the boundary between the fixed text-processing
rules and the learned numerical representation.


![PCA projection of learned eight-dimensional word embeddings, showing sentiment-related tokens in two dimensions.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/0-improved_word_embeddings_pca.png)

*A 2D PCA projection of the improved model's learned word vectors; PCA reduces
the 8D vectors for inspection but does not add meaning.*

These vectors are task-specific, not a universal dictionary of meaning. Mean
pooling discards word order, and visual clustering alone does not prove
universal semantic understanding. The model "understands" words only through
the role their learned numbers play in this sentiment classifier.
### Parameter counts

I also wanted to account for what "the weights" actually means here. Each of
the eight pooled features connects to all 16 hidden neurons, and each hidden
neuron connects to all three output logits:

![Fully connected classifier: eight mean-pooled embedding features feed one hidden layer of 16 ReLU neurons, which feeds three output logits. Connections do not represent learned weight magnitudes.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/inspector-network.svg)

*Each connection carries a learned weight; the hidden and output layers also
have biases. Lines show connectivity, not the strength or sign of trained weights.*

Counting the values in the reference improved checkpoint:

| Component | Calculation | Parameter values |
|---|---|---:|
| Embedding table | 407 vocabulary entries x 8 dimensions | 3,256 |
| Hidden linear layer | 8 x 16 weights + 16 biases | 144 |
| Output linear layer | 16 x 3 weights + 3 biases | 51 |
| **Total** | | **3,451** |

ReLU, mean pooling, and softmax have no learned parameters. The vocabulary
includes PAD and UNK. The unused PAD row has eight values excluded from gradient
updates by `padding_idx=0`, leaving **3,443 values eligible for updates**.
Not every eligible value receives a nonzero gradient in every batch.

The baseline has 441 vocabulary entries and **3,723 parameter values**. Its PAD
and UNK rows are unused during training. The count difference comes from
vocabulary size, not different hidden-layer widths.

## One architecture, two ways to train it

I kept the MLP architecture the same and compared two training recipes.
The baseline uses whitespace splitting and manual SGD. In the improved version,
I changed text normalization, loss computation, the optimizer, unknown-token
handling, and checkpoint selection.

Both still follow this loop:

![Training cycle: initialize parameters once, run a forward pass, compute loss, backpropagate gradients, update weights with SGD or Adam, and repeat for the next minibatch. Evaluate validation loss at epoch end.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/training-cycle.svg)

*Initialization happens once. Each new minibatch starts another forward pass
with the updated weights, not a freshly initialized model.*

Both models use seed 42, minibatches of 16, an 80-epoch maximum, and a vocabulary
built only from training text. Labels are explicitly mapped as
`negative=0`, `neutral=1`, and `positive=2`.

| Detail | Baseline | Improved |
|---|---|---|
| Tokenization | Case-sensitive whitespace split | NFKC normalization, lowercase, English-word/number regex |
| Loss | Softmax, then log-probability with epsilon | Numerically stable cross entropy on raw logits |
| Optimizer | Manual SGD, learning rate 0.2 | Adam, learning rate 0.01 |
| Checkpoint selection | Final epoch | Best validation loss; patience 12 |
| Unknown words | UNK embedding remains at initialization | 5% random token replacement with UNK during training |
| Padding row | Initialized, excluded from embedding gradients, unused | Explicitly zeroed, excluded from embedding gradients, unused |

These changes target different parts of training. Normalization reduces
duplicate spellings in the vocabulary; fused cross entropy handles the loss
more stably; UNK replacement exposes the fallback embedding to training.
Adam updates both the embeddings and classifier parameters.

UNK replacement is applied only during training; 5% is an expected rate, not
an exact per-batch quota. It trains a fallback embedding, not an understanding
of unseen words. PAD uses ID 0, UNK uses ID 1, and sequences are averaged
individually without padding.

The improved loop saves both embedding and classifier states when validation
loss decreases by more than `0.00001`, and restores them together before test
evaluation. It stops after 12 epochs without that improvement or at the epoch
cap. In the reference run, it reached 80 epochs and restored epoch 78;
early stopping did not trigger.

I changed several things together, so **this is not an ablation study**.
I can't attribute the result to Adam, normalization, or any single change.

### Inside the baseline training step

Each epoch shuffles the training examples and divides them into minibatches.
The baseline collects **both** classifier and embedding parameters in
`all_parameters`. The central minibatch step in
[`train_mlp_classifier()`](assignment_original.py#L439) is:

```python
classifier.zero_grad()
embedding_layer.zero_grad()
averaged_features = extract_averaged_features(batch_texts, vocab, embedding_layer)
logits = classifier(averaged_features)
predictions = torch_softmax(logits)
loss = torch_cross_entropy_loss(predictions, batch_targets)

loss.backward()
for parameter in all_parameters:
    if parameter.grad is not None:
        update_parameter(parameter, parameter.grad, lr)
```

Here, `batch_targets` contains one-hot labels. The loss helper averages
`-log(p_correct + epsilon)` over the minibatch. `loss.backward()` computes
gradients through the classifier **and** the averaged embeddings; it does not
change weights itself. Keeping that call separate from the update loop makes
the distinction visible in the code.

The helper [`update_parameter()`](assignment_original.py#L376) applies
`param -= lr * grad` inside `torch.no_grad()`, with `lr=0.2`.
Clearing gradients before the next minibatch prevents
unintended accumulation. Validation is measured at epoch end, but the baseline
keeps its final epoch's weights rather than restoring an earlier checkpoint.

### Inside the improved training step

[`train_improved()` in train.py](train.py#L148) normalizes training text, builds
the vocabulary, initializes the same architecture, and zeroes the unused PAD
row. It registers both classifier and embedding parameters with
`torch.optim.Adam(..., lr=0.01)`.

Before feature extraction, `torch.rand(len(tokens)) < 0.05` selects tokens for
replacement with UNK. This gives the fallback embedding training experience
even though the vocabulary already contains every training word. Replacement
is independent per token and disabled for validation, test, and inference.

With snapshot-recording calls omitted, the update step is:

```python
optimizer.zero_grad(set_to_none=True)
features = original.extract_averaged_features(batch, vocab, embeddings)
logits = classifier(features)
loss = F.cross_entropy(logits, targets[indices])
if not torch.isfinite(loss):
    raise FloatingPointError("Non-finite training loss.")
loss.backward()
optimizer.step()
```

The detail worth noticing is what goes into `F.cross_entropy`: **raw logits
and integer class IDs**, unlike the baseline's probabilities and one-hot labels.
It handles log-softmax internally, so I don't apply softmax before this loss.
Adam then uses its running gradient moments for the update; it isn't just SGD
with a different learning rate.

Checkpoint selection saves deep copies of **both** the classifier and embedding
states, then restores the selected pair after training. Classifier weights
learned against one embedding space should not be combined with embeddings from
another epoch. The test split does not choose this checkpoint.

### Baseline implementation

[assignment_original.py](assignment_original.py) preserves the original
educational baseline implementation. The training entry point reuses its
training loop and model components, with a compatibility vocabulary helper in
[util.py](util.py). The copied source's SHA-256 is recorded in
[artifacts/metrics.json](artifacts/metrics.json) after training.

The original external dataset, reader, and label mapping are not included.
This project supplies its own synthetic data and explicit label mapping instead;
the compatibility helper is not a recovered original dependency.
Run `train.py`, not `assignment_original.py`: the latter's standalone CLI expects
unavailable external data and reader support.

## The data and what the results tell me

The included synthetic dataset contains **192 examples**:

| Split | Examples | Examples per class |
|---|---:|---:|
| Training | 120 | 40 |
| Validation | 36 | 12 |
| Test | 36 | 12 |

Here is a small sample from the **training split** in
[data/data.json](data/data.json), with two examples per sentiment:

| Sentiment | Example 1 | Example 2 |
|---|---|---|
| Negative | The soup tasted awful and arrived cold. | I regret buying these uncomfortable shoes. |
| Neutral | The library opens at nine on weekdays. | I placed the receipt inside the folder. |
| Positive | The fresh soup was delicious. | I love these comfortable walking shoes. |

I am showing training examples here, not held-out evaluation inputs. Their
sentiment is deliberately straightforward. That helps when tracing an update,
but leaves out much of the ambiguity in real text.

Reference measurements for seed 42 and an 80-epoch maximum:

| Model | Test accuracy | Test macro-F1 | Selected epoch |
|---|---:|---:|---:|
| Baseline | 55.56% (20/36) | 0.5440 | 80 |
| Improved | 91.67% (33/36) | 0.9182 | 78 |

The improved recipe scored higher by **36.11 percentage points on this one
synthetic split**. That's useful for this experiment, but it doesn't establish
a real-world generalization gain. I also used different selection rules: the
baseline keeps its final state, while the improved model restores the best
validation checkpoint. Numerical results may vary across operating systems
and library versions.

After training, [artifacts/metrics.json](artifacts/metrics.json) contains loss,
accuracy, macro-F1, histories, and test confusion matrices.

### Looking beyond the final score

I want to see how the models reached those scores, not just compare the last
number. These curves show the loss measured after each epoch:

![Training and validation loss across 80 epochs for both recipes. The baseline declines gradually; the improved recipe drops much faster and has a brief validation-loss spike.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/training_curve.png)

*Solid blue is training loss; dashed gray is validation loss. Each panel has
its own vertical scale. These are loss curves, not learning-rate schedules.*

Both losses are mean cross entropy over complete clean splits, without
training-time UNK replacement. The improved recipe reduces loss much faster in
this run, but the brief validation spike is a reason to look at the full
history rather than assume every epoch improves. Its saved checkpoint comes
from epoch 78, even though the plot continues through epoch 80.

### Which sentiments did the models confuse?

Accuracy hides the kinds of mistakes a model makes. The confusion matrices
break those mistakes down by class:

![Test confusion matrices with true labels in rows and predictions in columns. Baseline correctly classifies 7 negative, 9 neutral, and 4 positive examples; improved correctly classifies 11, 12, and 10 respectively.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/confusion_matrics.png)

*Rows are true labels; columns are predicted labels. Each row contains 12 test
examples. Correct predictions lie on the diagonal.*

The baseline labels six of the 12 positive examples as negative. The improved
model gets ten positive examples right and labels the other two neutral.
Its remaining error is one negative example labeled neutral. That accounts
for 20 correct predictions versus 33, out of the same 36 test examples.

### Trying a longer sentence

The browser also lets me inspect a prediction outside the test-set table.
Here, the input describes a damaged laptop and a frustrating support experience:

![Side-by-side predictions for a complaint about a damaged laptop. Baseline predicts positive at about 40.55%, narrowly above negative at 40.38%; improved predicts negative at about 77.43%. Both report many unknown tokens.](https://github.com/curiousmanoj/inside-the-gradient/blob/main/assets/model-comparison.png)

*The same input goes through each model's own tokenizer and saved checkpoint.
The displayed percentages are uncalibrated softmax scores, not confidence.*

The improved model's negative prediction fits the complaint, while the
baseline's positive score only narrowly exceeds its negative score.
But both models report many unknown tokens: roughly 51% for baseline and 42%
for improved. I wouldn't read this as evidence that the model understands the
whole complaint. It is one qualitative example, not another evaluation set,
and entering it does not train either model.

The data is newly authored, not scraped or presented as a real-world benchmark.
Canonical duplicates are rejected across the dataset, and a token-set Jaccard
threshold of `>= 0.75` rejects likely near-duplicates across splits. This
heuristic does not prove semantic independence.

## Limitations

- **Small, synthetic data and one seed:** simple phrasing and repeated sentiment
  vocabulary make this much easier than real-world sentiment analysis.
- **No word-order modeling:** mean pooling cannot robustly capture negation,
  sarcasm, or unfamiliar phrasing.
- **English-oriented tokenization:** the improved tokenizer drops emoji and most
  punctuation; it is not a multilingual or subword tokenizer.
- **Unknown-token limits:** mixed inputs report unknown tokens; all-unknown,
  empty, punctuation-only, oversized, or invalid inputs are rejected.
- **Uncalibrated probabilities:** softmax scores should not be treated as
  reliable confidence estimates.
- **Not an LLM:** the model has no attention, positional encodings, Transformer
  blocks, next-token prediction, or text generation.

The shared learning principles are embedding lookup, forward computation, loss,
backpropagation, and optimizer updates - not the scale or capabilities of an LLM.

## What I take from this

For me, the useful part is being able to follow a parameter through an actual
update instead of stopping at the loss curve. I can check the embedding row a
word uses, see its gradient, and compare the value before and after the
optimizer step.

There are still questions this experiment doesn't answer. To understand which
change helped, I would need to vary one thing at a time and repeat across seeds.
To understand whether it works beyond these examples, I would need a more
representative dataset. Those are different questions from whether I can
explain how this particular training step works.

---

## Run it yourself

### Setup and launch

You need **Python 3.12**, a terminal, and internet access to install dependencies.
On Windows, the examples use the `py` launcher. Run all commands from the
repository root, and create a fresh virtual environment rather than copying one
from another machine.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --seed 42 --epochs 80
.\.venv\Scripts\python.exe serve.py
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py --seed 42 --epochs 80
.venv/bin/python serve.py
```

Open the `http://127.0.0.1:PORT` URL printed in the terminal. The server chooses
an available port by default; pass `--port 8000` to select a fixed one.
Keep the terminal open while using the demo; press **Ctrl+C** to stop it.

The trained models and vocabularies are already saved in [artifacts/](artifacts/):
`baseline.pt`, `improved.pt`, `baseline_vocabulary.json`, and
`improved_vocabulary.json`. Training writes model checkpoints and supporting files
to this folder.
If complete, compatible artifacts are already included, you can skip training.
Subsequent launches only need `serve.py`; browser interaction does not retrain
models or update their weights.

### Explore the browser demo

1. **Try the model.** Enter English text and select **Compare both models**.
   Each model uses its own tokenizer and vocabulary. Expand the forward-pass
   details to inspect how the prediction was computed.
2. **Compare the recipes.** Review the Baseline / Improved method table, then
   examine learning curves, epoch measurements, and confusion matrices.
3. **Inspect an update.** Choose a training recipe and recorded epoch. A focused
   comparison shows **Original | Gradient | Post modification**, aligned by
   formula, the first word's embedding, hidden neuron h1 (weights and bias),
   and the first sample's logits. Scroll horizontally on narrow screens.
   Logit gradients are derived from saved probabilities and targets, scaled
   by minibatch size (with the baseline loss's epsilon correction). They are
   activation derivatives, not direct optimizer updates to logits.
   Expand **All parameter groups and forward activations** to follow
   **Original weights**, **Compute Loss and Backpropagate for Gradients**,
   and **Update Weights** for the full arrays. These stages appear
   in three side-by-side columns on wide screens and stack on smaller screens.
   Parameter groups remain collapsed by default; wide tables scroll within
   their own column.

The highlighted sentence is the first example in the recorded minibatch.
Its activations are shown individually, but **loss and gradients come from the
entire minibatch**, normally 16 examples. Repeated tokens share an embedding row,
whose gradient includes all occurrences in the batch. Improved-model traces
include the actual training-time UNK replacements.

Keep these distinctions in mind when reading the inspector:

- Snapshots show the **first minibatch update** of up to the first three epochs,
  not whole-epoch before/after comparisons.
- Backpropagation computes gradients; the optimizer changes parameters.
  SGD uses `after = before - learning_rate * gradient`. Adam also uses
  bias-corrected running estimates of gradient moments.
- After-update loss uses the same minibatch and UNK replacements, not held-out
  data. A lower value is not evidence of generalization.
- Display values use five decimal places; saved values retain full precision.
  A displayed gradient of `0.00000` need not be exactly zero.
- Predictions use the **final saved checkpoints**, not the selected early-epoch
  snapshot.

Editable Excalidraw diagram sources are in [assets/](assets/).
The conceptual Transformer comparison is explanatory only; this classifier
does not contain a Transformer.

### Inspect saved weights or predict in the terminal

```powershell
.\.venv\Scripts\python.exe inspect_model.py
.\.venv\Scripts\python.exe load_anduse_model.py
```

On macOS/Linux, use `.venv/bin/python` in place of the Windows executable.

- `inspect_model.py` prints checkpoint fields, labels, hidden-layer weights,
  and the embedding for `word = "good"`. Change `word` to inspect another token;
  missing words are explicitly reported as UNK.
- `load_anduse_model.py` prints a prediction and uncalibrated probabilities.
  Change `text` in the script to try another sentence.

Neither script requires the web server or changes saved weights.

### Retrain and experiment

Edit [data/data.json](data/data.json) or the training configuration, then run:

```powershell
.\.venv\Scripts\python.exe train.py --seed 42 --epochs 80
```

On macOS/Linux, use `.venv/bin/python train.py --seed 42 --epochs 80`.

Retraining replaces generated files in `artifacts/`. Restart the server to load
new checkpoints. Change one setting at a time, compare validation results, and
reserve a fresh held-out test set for evaluation after choosing the recipe.
Never use test performance to select training settings.

### Run the tests

**Windows**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

**macOS / Linux**

```bash
.venv/bin/python -m unittest discover -s tests -t . -v
```

Tests cover data integrity, checkpoint round trips, finite loss, gradients,
input handling, HTTP behavior, snapshot reproduction, forward-pass
reconstruction, and optimizer updates. They compare instrumented and
uninstrumented training to check that trace capture does not change training.
They do **not** require the improved model to outperform the baseline.

Some assertions lock in the reference split counts and seed. Update those
expectations deliberately when changing the dataset or seed.

### Project structure and generated files

```text
.
|-- README.md
|-- requirements.txt          Direct dependencies
|-- requirements-lock.txt     Dependency versions from the reference environment
|-- train.py                  Train both recipes and record traces
|-- model.py                  Data loading, model setup, persistence, inference
|-- serve.py                  Local browser server
|-- inspect_model.py          Inspect saved weights
|-- load_anduse_model.py       Terminal prediction example
|-- assignment_original.py    Preserved baseline implementation
|-- util.py                   Vocabulary compatibility helper
|-- data/                     Synthetic training, validation, and test examples
|-- web/                      Browser interface
|-- tests/                    Regression tests
|-- assets/                   Diagrams and editable Excalidraw sources
`-- artifacts/                Saved models, mappings, metrics, and traces
```

Generated artifacts include:

- `baseline.pt` and `improved.pt`: model and embedding state dictionaries,
  vocabulary, label mapping, and tokenizer variant.
- `*_vocabulary.json` and `labels.json`: inspectable mappings.
- `metrics.json`: experiment configuration, histories, and evaluation results.
- `epoch_traces.json`: actual first-minibatch updates for epochs 1-3, or fewer
  when training for fewer epochs.
- `training_step.json`: a separate legacy SGD teaching step on scratch weights;
  it is **not** the source of the browser inspector or an Adam update.

The virtual environment, Python caches, local environment-variable files, and
ephemeral server metadata are ignored by Git. Checkpoints are not ignored, so
they can be included in a portable demo.

### Troubleshooting

| Problem | What to check |
|---|---|
| Python or `py` not found | Install Python 3.12 and, on Windows, its launcher; reopen the terminal. |
| Virtual-environment Python not found | Create `.venv` from the repository root using the setup commands. |
| Missing checkpoints, metrics, or epoch traces | Run `train.py` successfully, then restart `serve.py`. Keep the diagram assets available. |
| Browser cannot connect | Use the URL printed by the currently running server; its default port can change. |
| Retraining has no visible effect | Restart the server; models are loaded into memory at startup. |
| Input is rejected as all unknown | Try words from `data/data.json`; all-unknown input intentionally returns an error. |
| Only one model returns a prediction | Review the other model's error; the two tokenizers and vocabularies differ. |

The generated `artifacts/server.json` records the server URL and process ID,
but can be stale after shutdown. The running terminal is the source of truth.

### Local operation and sharing

The server binds to `127.0.0.1`, validates local Host/Origin headers, and exposes
explicit routes rather than directory browsing or checkpoint downloads. It
limits request bodies to 8 KiB and text to 1,000 characters / 128 tokens, with a
3-second socket timeout. It handles one request at a time and is **not a
production-ready or publicly hosted service**.

Predictions run locally. The interface uses no telemetry, external fonts, CDN,
or frontend dependencies. Checkpoints are loaded on CPU with
`weights_only=True`; load only trusted checkpoint files.

Before redistributing source, datasets, or checkpoints, verify that you have
the necessary rights and preserve any applicable third-party notices.
