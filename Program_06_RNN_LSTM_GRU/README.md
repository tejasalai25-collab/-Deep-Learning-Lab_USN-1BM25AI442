# Program 6 – SimpleRNN, LSTM and GRU: Memory, Gradients and Sentiment Classification

**Student:** Tejas Alai · **USN:** 1BM25AI442 · **Branch:** AIML, Third Year B.E. · BMS College of Engineering, Bengaluru
**Subject:** Deep Learning – Self-Learning Component (Continuous Evaluation)

| File | Description |
|---|---|
| [`program_06.py`](program_06.py) | Complete implementation (single source of truth) |
| [`Program_06.ipynb`](Program_06.ipynb) | Executed notebook with all outputs |
| [`outputs/`](outputs) | Figures, [`metrics.csv`](outputs/metrics.csv), [`classification_report.txt`](outputs/classification_report.txt) |
| [`screenshots/`](screenshots) | Screenshots of the executed notebook cells |

## 1. Aim
To compare SimpleRNN, LSTM and GRU on a synthetic memory task, to investigate vanishing/exploding gradients and gradient
clipping with numerical evidence, and to build IMDB sentiment classifiers (including stacked and bidirectional variants)
with masking for padded sequences, comparing performance, parameter count and training time.

## 2. Objectives
1. Generate a reproducible memory task whose difficulty is controlled by the sequence length.
2. Train SimpleRNN, LSTM and GRU under identical conditions and compare accuracy versus memory span.
3. Measure ‖∂L/∂hₜ‖ across time in a controlled experiment and for the three architectures.
4. Compare training with and without gradient clipping and measure gradient norms.
5. Build five IMDB sentiment classifiers with proper masking and compare accuracy, precision, recall, F1, parameters,
   training time, inference time and stability.

## 3. Theory
* **SimpleRNN:** hₜ = tanh(Wₓxₜ + Wₕhₜ₋₁ + b). The gradient reaching step *t* from step *T* contains the product
  Π (Wₕᵀ diag(1 − h²)); if its singular values are < 1 it shrinks exponentially (**vanishing**), if > 1 it can grow
  exponentially (**exploding**).
* **LSTM:** gates (input iₜ, forget fₜ, output oₜ) control a cell state cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ. The additive cell
  update lets gradients flow across many steps when fₜ ≈ 1. Four weight blocks → ~4× the parameters of a SimpleRNN.
* **GRU:** update gate zₜ and reset gate rₜ; hₜ = (1 − zₜ) ⊙ hₜ₋₁ + zₜ ⊙ h̃ₜ – also an interpolating (additive) path,
  three weight blocks → ~3× the SimpleRNN parameters.
* **Gradient clipping** rescales the full gradient vector when its norm exceeds τ: g ← g · min(1, τ/‖g‖). It bounds the
  step size (preventing explosions) but does nothing against vanishing gradients.
* **Masking:** padded tokens must not change the representation of a sequence. With `pack_padded_sequence` the RNN only
  processes the real tokens of each sequence, and its final state is taken at each sequence's true last token.
* **Stacked RNNs** feed the output sequence of one recurrent layer into another (more abstraction); **bidirectional RNNs**
  read the sequence forwards and backwards and concatenate both final states.

## 4. Tools and Libraries
Python 3.11, PyTorch 2.6 (`nn.RNN` = Keras SimpleRNN, `nn.LSTM`, `nn.GRU`, cells for unrolled gradient analysis,
`pack_padded_sequence`), Hugging Face `datasets` (IMDB), NumPy, pandas, scikit-learn, Matplotlib/seaborn.
GPU: RTX 3070 Laptop (WSL2).

## 5. Dataset
* **Synthetic memory task:** inputs are one-hot symbols from an alphabet of 8 plus a marker channel (9 features). One
  position in the first 5 steps is marked; the model must output the marked symbol after reading the whole sequence.
  Lengths T = 10, 30, 60, 100; 10,000 train / 1,000 validation / 2,000 test sequences per length (fixed seeds, identical
  for all models). Chance accuracy 12.5%.
* **IMDB** (`stanfordnlp/imdb`): 25,000 training reviews (22,500 train / 2,500 validation, stratified) and 25,000 test
  reviews, balanced positive/negative. Mean 233 tokens (median 174); the last 256 tokens of each review are kept
  (29.0% of reviews truncated); vocabulary of 20,000 training words.

## 6. Algorithm
1. For each T and each architecture: reset the seed, train (hidden 64, Adam lr 2e-3, batch 128, clip 1.0, 20 epochs),
   record validation accuracy per epoch and test accuracy.
2. Controlled gradient study (float64): hₜ = φ(Wₕhₜ₋₁ + Wₓxₜ) with Wₕ = s·Q (Q orthogonal), s ∈ {0.5, 0.9, 1.0, 1.1, 1.5},
   φ ∈ {tanh, identity}, T = 100, loss on h_T; record ‖∂L/∂hₜ‖ for all t.
3. Architecture gradient study: unroll each model cell-by-cell (sharing its weights) on T = 100 sequences, at
   initialisation and after training, and record ‖∂L/∂hₜ‖.
4. Clipping study: tanh SimpleRNN with Wₕ initialised to 2.0·Q, plain SGD lr 0.5, T = 10, 600 steps, with and without
   global-norm clipping at 1.0, same initial weights and batches, three seeds.
5. IMDB: clean → tokenise → vocabulary → keep last 256 tokens → post-pad with lengths; train 5 models (embedding 100,
   hidden 64, Adam lr 1e-3, batch 64, clip 5, 5 epochs), restore best-validation weights, evaluate on the 25,000 test reviews.

## 7. Implementation
* `make_memory_data`, `SeqClassifier` (recurrent layer → last hidden state → linear layer).
* `controlled_grad_norms`, `unrolled_grad_norms` (copy the trained `weight_ih/weight_hh/bias` into `RNNCell`/`LSTMCell`/
  `GRUCell` and call `retain_grad()` on every hₜ).
* `clipping_run` – identical runs that differ only in `clip_grad_norm_`.
* `SentimentRNN` – `Embedding(padding_idx=0)` → `pack_padded_sequence` → RNN/LSTM/GRU (optionally 2 layers or
  bidirectional) → final hidden state(s) → Dropout(0.3) → Dense(2).

## 8. Execution Instructions
```powershell
cd Program_06_RNN_LSTM_GRU
python program_06.py                       # or run Program_06.ipynb
```
**Execution time (demo, RTX 3070):** ≈ 10 minutes (586 s for the notebook run). Full mode adds T = 200, doubles the memory-task data and epochs, and
trains IMDB for 10 epochs with 400 tokens.

## 9. Output
| Figure | Content |
|---|---|
| [memory_task_comparison.png](outputs/memory_task_comparison.png) | accuracy vs T; validation curves |
| [gradient_analysis.png](outputs/gradient_analysis.png) | ‖∂L/∂hₜ‖ across time (controlled and per architecture) |
| [clipping_comparison.png](outputs/clipping_comparison.png) | loss and gradient norm with / without clipping |
| [sentiment_accuracy.png](outputs/sentiment_accuracy.png) | IMDB training / validation curves and test accuracy |
| [model_parameter_comparison.png](outputs/model_parameter_comparison.png) | trainable parameters |
| [training_time_comparison.png](outputs/training_time_comparison.png) | training and inference time |
| [confusion_matrix.png](outputs/confusion_matrix.png) | IMDB test confusion matrix of the best-validation model |

![Memory task](outputs/memory_task_comparison.png)
![Gradients](outputs/gradient_analysis.png)
![Clipping](outputs/clipping_comparison.png)
![Sentiment](outputs/sentiment_accuracy.png)

**Execution screenshots:** [execution](screenshots/program_06_execution.png) · [memory task](screenshots/program_06_memory_task.png) ·
[gradient analysis](screenshots/program_06_gradient_analysis.png) · [clipping](screenshots/program_06_clipping.png) ·
[IMDB dataset](screenshots/program_06_imdb_dataset.png) · [masking](screenshots/program_06_masking.png) ·
[sentiment training](screenshots/program_06_sentiment_training.png) · [model comparison](screenshots/program_06_model_comparison.png) ·
[final metrics](screenshots/program_06_final_metrics.png)

## 10. Results (demo run, seed 42)

**A. Memory task – test accuracy (hidden 64, 20 epochs)**

| T | SimpleRNN (5,320 params) | LSTM (19,720) | GRU (14,920) |
|---|---|---|---|
| 10 | 1.0000 | 1.0000 | 1.0000 |
| 30 | 0.2055 | **1.0000** | **1.0000** |
| 60 | 0.1270 | 0.1165 | 0.1185 |
| 100 | 0.1255 | 0.1160 | 0.1205 |

**C. Gradient norms ‖∂L/∂hₜ‖ (T = 100; ratio = first step / last step)**

| Setting | ‖∂L/∂h₁‖ | ‖∂L/∂h₁₀₀‖ | Ratio |
|---|---|---|---|
| tanh, s = 0.5 | 1.2e-32 | 7.6e-02 | 1.6e-31 (vanishing) |
| tanh, s = 1.0 | 2.1e-05 | 1.5e-01 | 1.4e-04 |
| tanh, s = 1.5 | 1.0e+02 | 3.0e-01 | 3.4e+02 (growing) |
| linear, s = 0.9 | 4.6e-06 | 1.6e-01 | 3.0e-05 (≈ 0.9⁹⁹) |
| linear, s = 1.0 | 6.8e-01 | 6.8e-01 | 1.0 |
| linear, s = 1.5 | 6.6e+33 | 2.4e+16 | 2.7e+17 (≈ 1.5⁹⁹, exploding) |
| SimpleRNN, trained | 1.5e-10 | 1.8e-03 | 8.8e-08 |
| LSTM, trained | 3.2e-07 | 4.3e-03 | 7.4e-05 |
| GRU, trained | 3.6e-07 | 3.8e-03 | 9.4e-05 |

At initialisation the first-step gradient of the SimpleRNN and LSTM underflowed to exactly 0 in float32 (GRU: 1.2e-22).

**D. Gradient clipping (tanh SimpleRNN, Wₕ = 2.0·Q, SGD lr 0.5, T = 10, 600 steps)**

| Seed | Variant | Max grad norm | Steps with norm > 10 | Mean loss, last 50 steps | Test acc |
|---|---|---|---|---|---|
| 42 | No clipping | 23.70 | 3 | 8.09 | 0.1180 |
| 42 | Clipping 1.0 | 5.44 | 0 | 0.83 | 0.6370 |
| 43 | No clipping | 3.45 | 0 | 1.49 | 0.5015 |
| 43 | Clipping 1.0 | 4.60 | 0 | 0.89 | 0.6270 |
| 44 | No clipping | 27.03 | 6 | 9.23 | 0.1350 |
| 44 | Clipping 1.0 | 5.42 | 0 | 0.63 | 0.8305 |

*Pilot sweep (exploratory, run before the notebook to find a setting where explosions occur; not part of the reported
results):* with ReLU RNNs (Wₕ = 1.0–1.5·Q) and with SGD-momentum settings at T = 30, neither variant learned the task and
the gradient norms stayed small, so clipping changed nothing. In one tanh setting (Wₕ = 2.0·Q, lr 0.2, T = 10) the
*unclipped* run reached a lower loss than the clipped one – clipping is not automatically beneficial when gradients are not
exploding.

**E/F. IMDB sentiment (25,000 test reviews, 5 epochs)**

| Model | Accuracy | Precision | Recall | F1 | Params | Train time | Inference / 1k reviews | Val-acc std |
|---|---|---|---|---|---|---|---|---|
| SimpleRNN | 0.7755 | 0.7361 | 0.8590 | 0.7928 | 2,010,754 | **48 s** | 30 ms | 0.030 |
| LSTM | 0.8515 | 0.8255 | 0.8914 | 0.8572 | 2,042,626 | 51 s | 33 ms | 0.062 |
| GRU | 0.8643 | **0.8929** | 0.8278 | 0.8591 | 2,032,002 | 62 s | 43 ms | 0.041 |
| Stacked LSTM (2 layers) | **0.8750** | 0.8676 | 0.8851 | **0.8763** | 2,075,906 | 87 s | 64 ms | 0.065 |
| Bidirectional LSTM | 0.8482 | 0.8141 | **0.9023** | 0.8560 | 2,085,250 | 87 s | 73 ms | 0.040 |

Training and inference times are wall-clock measurements on a shared laptop GPU. The cuDNN kernels of the three
single-layer models are of similar cost here, and their timings varied by ±20 s between two identical runs, so only the
larger gap to the stacked/bidirectional models is meaningful. All accuracy metrics were identical in both runs.

The embedding (20,000 × 100 = 2.0 M parameters) is shared by all models; the recurrent part is 10.8k (SimpleRNN),
42.6k (LSTM), 32.0k (GRU), 75.9k (stacked) and 85.3k (bidirectional) parameters. Masking check: appending 50 padding tokens
changed the packed model's logits by exactly 0, but changed them by up to 0.088 when the RNN was run over the padding.

## 11. Observations
* **Memory:** all three cells solved T = 10. At T = 30 (≥ 25 steps to remember) LSTM and GRU reached 100% while the
  SimpleRNN stayed near chance (20.6%) – the gating architectures preserve information over longer spans. The
  validation curves at T = 30 show an abrupt transition: the LSTM jumped from chance to 100% between epochs 6 and 10,
  the GRU between epochs 9 and 12, while the SimpleRNN only began to rise (to ≈ 0.20) in the last epochs, so it might
  learn more with a longer budget. At T = 60 and
  100 **no** architecture learned the task within 20 epochs; the gating advantage is real but not unlimited under this
  training budget.
* **Vanishing / exploding:** the controlled experiment reproduces the theory quantitatively: with a linear map the
  gradient scales as s⁹⁹ (≈ 3e-5 for s = 0.9, ≈ 1e17 for s = 1.5); tanh saturation turns s = 1.5 from explosive into
  merely growing. On the T = 100 task, gradients reaching the target region were ~10⁻¹⁰ for the trained SimpleRNN versus
  ~10⁻⁷ for LSTM/GRU – about 1,000× larger, but still too small to learn the dependency, which matches the chance-level
  accuracy at T = 100.
* **Clipping:** in 2 of 3 seeds the unclipped run hit gradient spikes (> 20) after which the loss jumped to ≈ 8–9 and the
  model fell to chance; the clipped runs never exceeded a norm of 5.5 and learned the task (63–83% test accuracy). In the
  third seed no explosion occurred, and clipping still gave a lower final loss. Note that the pre-clip norm of the clipped
  runs stayed above the threshold of 1.0, so clipping was active at every step (effectively normalised gradient descent).
* **Sentiment:** the stacked LSTM achieved the best test accuracy and F1 (87.5%), followed by GRU (86.4%) with fewer parameters
  than the LSTM; the two-layer and bidirectional models took ≈ 40–80% longer to train than the single-layer ones. The SimpleRNN was ≈ 10 points worse on these 256-token sequences. The bidirectional LSTM did not help in
  this configuration (its best validation epoch was epoch 3, so it started to overfit). Most models were still improving at
  epoch 5 (best epoch = 5), so longer training could change the ranking.
* Masking matters: without packing, the same review gets a different prediction depending on how much padding it has.

## 12. Conclusion
Gated recurrent units (LSTM, GRU) remembered information over substantially longer spans than a SimpleRNN, and the
gradient measurements explain why: gradients through a SimpleRNN shrink geometrically with distance, while the additive
paths of LSTM/GRU keep them orders of magnitude larger. Gradient clipping prevented divergence in a setting prone to
gradient spikes. On IMDB sentiment classification with correct masking, a two-layer LSTM performed best and a single-layer GRU came
second with fewer parameters and less training time; these rankings hold for this data, sequence length and 5-epoch budget and are
not a general statement about the architectures.
