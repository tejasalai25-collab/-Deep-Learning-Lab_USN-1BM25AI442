# Program 5 – Basic RNN and Backpropagation Through Time Using NumPy

**Student:** Tejas Alai · **USN:** 1BM25AI442 · **Branch:** AIML, Third Year B.E. · BMS College of Engineering, Bengaluru
**Subject:** Deep Learning – Self-Learning Component (Continuous Evaluation)

| File | Description |
|---|---|
| [`program_05.py`](program_05.py) | Complete implementation – NumPy only, no automatic differentiation |
| [`Program_05.ipynb`](Program_05.ipynb) | Executed notebook with all outputs |
| [`outputs/`](outputs) | Figures, [`metrics.csv`](outputs/metrics.csv), [`classification_report.txt`](outputs/classification_report.txt) |
| [`screenshots/`](screenshots) | Screenshots of the executed notebook cells |

## 1. Aim
To implement a basic recurrent neural network and backpropagation through time (BPTT) using NumPy, verify the gradients
numerically, visualise hidden-state evolution, and classify spoken digits from MFCC sequences with the NumPy RNN.

## 2. Objectives
1. Define the RNN parameters (W_xh, W_hh, W_hy, b_h, b_y) and the tanh / softmax forward pass, step by step in time.
2. Derive and implement BPTT for all parameters, with masking for variable-length sequences.
3. Verify every analytical gradient against central finite differences (absolute and relative error).
4. Visualise hidden states over time (line plots, heatmaps, memory trace, activation evolution).
5. Download the Free Spoken Digit Dataset, extract MFCC features with Librosa, prepare padded sequences and train /
   evaluate the NumPy RNN.

## 3. Theory
**Forward pass** (h₀ = 0): aₜ = W_xh xₜ + W_hh hₜ₋₁ + b_h, hₜ = tanh(aₜ); output z = W_hy h_T + b_y, p̂ = softmax(z);
loss L = −log p̂_y. Because hₜ depends on hₜ₋₁, the hidden state is a running summary of the whole input history, and
the same weights are shared across all time steps.

**Masking:** hₜ = mₜ·tanh(aₜ) + (1 − mₜ)·hₜ₋₁ freezes the state on padded steps, so h_T is the state after the last real frame.

**BPTT:** with δᶻ = (p̂ − onehot(y))/B: ∂L/∂W_hy = δᶻᵀh_T, ∂L/∂b_y = Σδᶻ, g_T = δᶻW_hy. For t = T…1:
δᵃₜ = gₜ ⊙ mₜ ⊙ (1 − hₜ²); ∂L/∂W_xh += δᵃₜᵀxₜ; ∂L/∂W_hh += δᵃₜᵀhₜ₋₁; ∂L/∂b_h += Σδᵃₜ;
gₜ₋₁ = δᵃₜW_hh + gₜ ⊙ (1 − mₜ). The repeated product with W_hh and (1 − hₜ²) is the source of vanishing/exploding gradients.

**Gradient checking:** numerical gradient (L(θ+ε) − L(θ−ε)) / 2ε with ε = 10⁻⁵ in float64; relative error
|gₐ − gₙ| / (|gₐ| + |gₙ|). A correct implementation gives ≈ 10⁻⁷ or smaller.

**MFCCs** (Mel-frequency cepstral coefficients) summarise the short-time spectral envelope of speech on the perceptual
Mel scale: framing → FFT → Mel filter bank → log → DCT. Delta coefficients add their change over time.

## 4. Tools and Libraries
Python 3.11, **NumPy** (model, BPTT, Adam optimiser, gradient clipping – all hand-written), **Librosa** (audio loading,
trimming, MFCC/delta), pandas, scikit-learn (metrics only), Matplotlib/seaborn. Runs on CPU (≈ 1 min).

## 5. Dataset
[Free Spoken Digit Dataset (FSDD)](https://github.com/Jakobovski/free-spoken-digit-dataset), CC BY-SA 4.0: 3,000 WAV
recordings of the digits 0–9, 6 speakers (george, jackson, lucas, nicolas, theo, yweweler) × 10 digits × 50 repetitions,
8 kHz mono (example: `0_george_0.wav`, 2,384 samples = 0.298 s). Downloaded automatically from GitHub (≈ 20 MB).

Split (follows the dataset's recommendation): recordings with index 0–4 → **test (300)**, index 5–9 → **validation
(300)**, index 10–49 → **training (2,400)**; 30 / 30 / 240 per digit. Every speaker appears in every split.

## 6. Algorithm
1. Gradient check on a small RNN (D = 4, H = 6, K = 3, T = 7, batch of 3 with one padded sequence).
2. Hidden-state study: a 16-unit RNN reads a 40-step sequence (sine + one pulse at t = 10), with and without the pulse.
3. Audio: load at 8 kHz → trim silence (top_db = 30) → peak-normalise → 13 MFCCs (n_fft 256, 25 ms window, 10 ms hop) +
   13 deltas = 26 features/frame → standardise with training statistics → truncate/post-pad to T = 61 frames (95th
   percentile of lengths) with a mask.
4. Train the NumPy RNN (H = 64) with mini-batches of 32, NumPy Adam (initial lr 0.002, halved at epochs 30 and 45),
   global gradient-norm clipping at 5, 60 epochs; keep the parameters of the best validation epoch.
5. Evaluate on the test set: accuracy, per-class precision/recall/F1, confusion matrix; visualise hidden states of a
   test utterance.

## 7. Implementation
* `NumpyRNN.forward` – explicit loop over time steps storing every hidden state; `NumpyRNN.backward` – BPTT exactly as
  in Section 3; `NumpyRNN.loss` – softmax cross-entropy.
* `gradient_check` – perturbs **every** parameter entry (+ε / −ε) and compares with BPTT.
* `Adam`, `clip_grads` – optimiser and global-norm clipping in NumPy.
* Initialisation: W_xh ~ N(0, 1/D), W_hh = 0.9 × random orthogonal matrix, W_hy ~ N(0, 1/H), zero biases.
  6,474 parameters in total for the speech model.

## 8. Execution Instructions
```powershell
cd Program_05_RNN_BPTT_MFCC
python program_05.py                       # or run Program_05.ipynb
```
**Execution time (demo):** ≈ 1 min on CPU (MFCC extraction 8 s, RNN training 38 s).

## 9. Output
| Figure | Content |
|---|---|
| [gradient_checking.png](outputs/gradient_checking.png) | relative error per parameter; analytical vs numerical scatter |
| [hidden_state_evolution.png](outputs/hidden_state_evolution.png) | input sequence, hidden units, heatmap, memory trace |
| [mfcc_visualization.png](outputs/mfcc_visualization.png) | waveforms and MFCCs of four digits |
| [training_accuracy.png](outputs/training_accuracy.png) | accuracy, loss and gradient norm per epoch |
| [confusion_matrix.png](outputs/confusion_matrix.png) | test confusion matrix |
| [hidden_state_mfcc.png](outputs/hidden_state_mfcc.png) | MFCCs, hidden states and class probabilities over time for a test utterance |

![Gradient check](outputs/gradient_checking.png)
![Hidden states](outputs/hidden_state_evolution.png)
![MFCC](outputs/mfcc_visualization.png)
![Training](outputs/training_accuracy.png)

**Execution screenshots:** [execution](screenshots/program_05_execution.png) · [gradient check](screenshots/program_05_gradient_check.png) ·
[hidden states](screenshots/program_05_hidden_states.png) · [dataset](screenshots/program_05_dataset.png) ·
[MFCC](screenshots/program_05_mfcc.png) · [training](screenshots/program_05_training.png) ·
[evaluation](screenshots/program_05_evaluation.png) · [hidden states (speech)](screenshots/program_05_hidden_mfcc.png) ·
[final metrics](screenshots/program_05_final_metrics.png)

## 10. Results (demo run, seed 42)

**Gradient check – all parameters pass (threshold 10⁻⁵)**

| Parameter | Shape | Max absolute error | Max relative error |
|---|---|---|---|
| W_xh | 6×4 | 2.8e-11 | 1.1e-09 |
| W_hh | 6×6 | 1.7e-11 | 1.2e-09 |
| b_h | 6 | 2.5e-11 | 1.5e-10 |
| W_hy | 3×6 | 1.5e-11 | 7.6e-10 |
| b_y | 3 | 9.6e-12 | 8.0e-11 |

**Memory trace of the toy pulse** – ‖hₜ(pulse) − hₜ(no pulse)‖ at t = 10, 11, 15, 20, 30, 39:
3.61, 2.38, 0.47, 0.11, 0.0047, 0.0003.

**Spoken digit classification (300 test recordings)**

| Metric | Value |
|---|---|
| Test accuracy | **0.8833** |
| Macro precision / recall / F1 | 0.8872 / 0.8833 / 0.8835 |
| Best validation accuracy | 0.8833 (epoch 56 of 60) |
| Final training accuracy | 0.9963 |
| Training time | 38.2 s (NumPy, CPU) |

Per-digit F1 ranges from 0.821 (digit 8) to 0.967 (digit 2); see `outputs/classification_report.txt`.

**Configuration note (honest reporting).** A first demo run with a constant learning rate of 0.005 for 40 epochs gave
noisy training (validation accuracy oscillating by several points, gradient-norm spikes) and 78.0% test accuracy. Based
on those **validation** curves the learning rate was lowered to 0.002 with two halvings, and the run was repeated; only the
second configuration is reported above and stored in `metrics.csv`. The test set was not used to choose the change.

## 11. Observations
* The analytical BPTT gradients agree with finite differences to about 10⁻⁹ relative error for every parameter,
  including the masked (padded) sequence, so the backward pass is correct.
* A single input pulse changes all later hidden states, but its effect decays roughly exponentially (from 3.6 to
  0.0003 within 30 steps) – the short memory of a vanilla RNN with contractive recurrent weights.
* MFCC heatmaps of different digits show clearly different temporal patterns. For the example test utterance of "7",
  the class probabilities computed from hₜ stay near zero for the first ~33 frames, then the network first favours "5"
  (frames ≈ 35–44) and only settles on "7" at the end of the word – the final decision depends
  on the last part of the sequence.
* The RNN reaches 99.6% training but 88.3% test accuracy, i.e. some overfitting with only 2,400 training utterances.
  The most frequent test errors are 8 → 6 (4 of 30), 5 → 6 (3) and 9 → 7 (3); digit 2 is recognised best (29/30).

## 12. Conclusion
A complete vanilla RNN – forward pass, BPTT with sequence masking, Adam and gradient clipping – was implemented in
NumPy and verified numerically. The hidden-state visualisations show how information is carried and gradually
forgotten over time. Trained on MFCC + delta features of the Free Spoken Digit Dataset, the NumPy RNN classified
88.3% of unseen recordings (from the same six speakers) correctly.
