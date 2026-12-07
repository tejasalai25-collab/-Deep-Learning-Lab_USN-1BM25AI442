# Program 4 – Multi-Kernel 1D CNN for AG News Text Classification

**Student:** Tejas Alai · **USN:** 1BM25AI442 · **Branch:** AIML, Third Year B.E. · BMS College of Engineering, Bengaluru
**Subject:** Deep Learning – Self-Learning Component (Continuous Evaluation)

| File | Description |
|---|---|
| [`program_04.py`](program_04.py) | Complete implementation (single source of truth) |
| [`Program_04.ipynb`](Program_04.ipynb) | Executed notebook with all outputs |
| [`outputs/`](outputs) | Figures, [`metrics.csv`](outputs/metrics.csv), [`classification_report.txt`](outputs/classification_report.txt) |
| [`screenshots/`](screenshots) | Screenshots of the executed notebook cells |

## 1. Aim
To build a multi-kernel 1D CNN for AG News text classification, compare it with a mean-pooled embedding baseline,
implement a student-designed extension (character–word feature fusion) and evaluate the extension's contribution
through an ablation study.

## 2. Objectives
1. Load and explore AG News; clean, tokenise, build a training-only vocabulary, pad and split the data.
2. Train a mean-pooled embedding baseline (Embedding → masked mean → Dense → Softmax).
3. Train a CNN with parallel Conv1D branches of kernel sizes 2, 3, 4, 5, masked global max pooling, concatenation,
   dropout and a dense classifier, handling padding and true sequence lengths correctly.
4. Add a character-level CNN branch and fuse it with the word features (extension).
5. Compare the models with accuracy, macro/weighted precision, recall, F1, parameter count and training time, and test
   robustness to spelling errors.

## 3. Theory
* **Word embeddings** map each token id to a dense learned vector.
* **Mean pooling** averages the embeddings of the real tokens – a strong *bag-of-words* model that ignores word order.
* **1D convolution over text:** a filter of width *k* slides over *k* consecutive word vectors and acts as a learned
  *n-gram detector*. Several widths in parallel (2–5) capture bigrams to 5-grams; **global max pooling** keeps the strongest
  response of each filter anywhere in the text (position invariant), giving a fixed-size feature vector.
* **Masking:** padded positions must not contribute. For mean pooling we divide by the true length; for convolution we
  set every output position whose window extends into the padding to −∞ before the max.
* **Character–word fusion:** a character CNN reads the raw character sequence, so it still extracts information from
  rare, unseen or misspelled words that a word model maps to `<unk>`.
* **Ablation study:** remove or add one component at a time under otherwise identical conditions to measure its effect.

## 4. Tools and Libraries
Python 3.11, Hugging Face `datasets` (AG News), PyTorch 2.6 (models, GPU training), NumPy, pandas, scikit-learn (metrics),
Matplotlib/seaborn. GPU: RTX 3070 Laptop (WSL2).

## 5. Dataset
[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) – news title + description, four balanced classes:

| Label | Class | Typical content |
|---|---|---|
| 0 | World | international affairs, politics, conflicts |
| 1 | Sports | matches, players, tournaments |
| 2 | Business | companies, markets, economy, oil prices |
| 3 | Sci/Tech | technology, internet, software, space, science |

Split used: **114,000 train / 6,000 validation** (stratified 5% of the official training split) / **7,600 official test**.
Mean article length 39.4 tokens (95th percentile 58); max_len = 64 truncates 2.99% of articles. Vocabulary: 30,000 most
frequent training words (frequency ≥ 2); test-set OOV rate 1.67%.

## 6. Algorithm
1. Clean text (lower-case, strip HTML and `\` escapes), tokenise with a regex, build the vocabulary from training data.
2. Encode and post-pad to 64 tokens (keep true lengths); encode the first 256 characters with a 70-symbol alphabet.
3. For each model: reset the seed, train with Adam (lr 1e-3), batch 128, 5 epochs; validate every epoch; restore the
   best-validation weights; evaluate once on the test set.
4. Ablation: compare (1) baseline, (2) multi-kernel CNN, (3) CNN + char–word fusion, (4) character branch alone.
5. Robustness: inject typos (deletion/insertion/substitution/swap in 15% of words with ≥ 4 letters) into the test set
   and re-evaluate without retraining.

## 7. Implementation
| Model | Architecture | Parameters |
|---|---|---|
| Mean-pooled baseline | Embedding(30k, 128) → masked mean → Dense(4) | 3,840,516 |
| Multi-kernel CNN | Embedding(30k, 128) → Conv1D k = 2,3,4,5 (100 filters each) + ReLU → masked global max → concat 400 → Dropout 0.5 → Dense(4) | 4,021,204 |
| **CNN + char–word fusion** (extension) | word branch as above ‖ char branch: Embedding(70, 32) → Conv1D k = 3,5,7 (128 each) + ReLU → masked global max (384) → concat 784 → Dropout 0.5 → Dense(4) | 4,086,804 |
| Character CNN only | char branch → Dropout → Dense(4) | 65,604 |

The extension was chosen because character n-grams complement word features for rare words, names, numbers and
misspellings, at a small parameter cost (+65k). The classification head is identical to the CNN, so the ablation
isolates the character branch. A test in the notebook confirms that appending 16 extra padding tokens changes the CNN's
logits by exactly 0 (padding is fully masked).

![Architecture](outputs/model_architecture.png)

## 8. Execution Instructions
```powershell
cd Program_04_MultiKernel_CNN_AGNews
python program_04.py                       # or run Program_04.ipynb
```
Demo mode uses the full training split for 5 epochs (full mode: 10 epochs, max_len 100, 400 characters, 50k vocabulary).
**Execution time (demo, RTX 3070):** ≈ 5 minutes.

## 9. Output
| Figure | Content |
|---|---|
| [dataset_samples.png](outputs/dataset_samples.png) | class distribution, length histogram, sample records |
| [model_architecture.png](outputs/model_architecture.png) | fusion architecture diagram |
| [training_accuracy.png](outputs/training_accuracy.png), [training_loss.png](outputs/training_loss.png) | train / validation curves of all models |
| [confusion_matrix.png](outputs/confusion_matrix.png) | test confusion matrix of the model selected by validation accuracy |
| [ablation_comparison.png](outputs/ablation_comparison.png) | metrics, parameters and training time |

![Dataset](outputs/dataset_samples.png)
![Ablation](outputs/ablation_comparison.png)
![Accuracy](outputs/training_accuracy.png)

**Execution screenshots:** [execution](screenshots/program_04_execution.png) · [dataset](screenshots/program_04_dataset.png) ·
[exploration](screenshots/program_04_exploration.png) · [model summary](screenshots/program_04_model_summary.png) ·
[architecture](screenshots/program_04_architecture.png) · [training](screenshots/program_04_cnn_training.png) ·
[ablation](screenshots/program_04_ablation.png) · [robustness](screenshots/program_04_robustness.png) ·
[results](screenshots/program_04_results.png) · [final metrics](screenshots/program_04_final_metrics.png)

## 10. Results (demo run, seed 42, AG News test set of 7,600 articles)

| Model | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 | Acc. with typos | Drop | Params | Train time (5 ep.) |
|---|---|---|---|---|---|---|---|---|---|
| Mean-pooled baseline | **0.9147** | 0.9147 | 0.9147 | 0.9147 | 0.9147 | 0.9076 | 0.71 pts | 3.84 M | 12 s |
| Multi-kernel CNN | 0.9109 | 0.9109 | 0.9109 | 0.9108 | 0.9108 | 0.9016 | 0.93 pts | 4.02 M | 40 s |
| CNN + char–word fusion | 0.9146 | 0.9143 | 0.9146 | 0.9144 | 0.9144 | **0.9086** | 0.61 pts | 4.09 M | 104 s |
| Character CNN only | 0.8893 | 0.8895 | 0.8893 | 0.8894 | 0.8894 | 0.8842 | 0.51 pts | 0.07 M | 100 s |

The injected typos raised the test OOV rate from 1.67% to 9.09%. The model with the highest validation accuracy was the
mean-pooled baseline (0.9182), so its confusion matrix and classification report are saved as the final model's.

## 11. Observations
* **Baseline vs CNN.** On AG News the bag-of-embeddings baseline was already very strong; the multi-kernel CNN did *not*
  beat it in this configuration (−0.38 points). News topics are largely determined by keywords, which mean pooling
  captures well, and the larger CNN started to overfit after epoch 4 (validation loss rising, best epoch 4).
* **Extension vs CNN (ablation).** Adding the character branch improved the CNN by +0.37 points on clean test data and
  +0.70 points on the typo test, and reduced the accuracy drop caused by typos from 0.93 to 0.61 points. The
  character-only model was the least affected by typos (0.51 points), confirming that the character branch provides the
  robustness.
* **Cost.** The extension adds only 65k parameters (+1.6%) but more than doubles training time (104 s vs 40 s) because
  the character sequence is four times longer than the word sequence.
* **Caveat.** All differences between the three main models are below one percentage point and come from a single
  training run per model; with several seeds some of the rankings could change.

## 12. Conclusion
A multi-kernel 1D CNN with correct padding masks, a strong mean-pooled baseline and a character–word fusion extension
were implemented and compared under identical conditions. On clean AG News data all three reached about 91% accuracy,
with the simple baseline the fastest and (narrowly) best. The ablation shows that the student extension adds a
measurable benefit over the plain CNN, most visibly in robustness to spelling errors, at a small parameter cost but a
higher training time.
