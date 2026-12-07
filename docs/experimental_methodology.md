# Experimental Methodology

Every program follows the same protocol so that results are reproducible and comparisons are fair.

## 1. Steps followed in every experiment
1. **Objective** – stated at the top of each notebook / README.
2. **Dataset** – public source, size, classes and the exact split used (see `dataset_sources.md`).
3. **Preprocessing** – all statistics (normalisation mean/std, vocabularies, MFCC feature statistics) are computed
   on the **training split only** and then applied to validation and test data.
4. **Model architecture** – printed in the notebook (layer list / parameter count) and described in the README.
5. **Hyper-parameters** – defined in one place (`CONFIGS` dictionary + constants at the top of each script) and
   written to `outputs/metrics.csv` next to each result.
6. **Training** – fixed random seed (42), mini-batches, per-epoch validation.
7. **Evaluation** – on the held-out **test** split, once, after training.
8. **Results** – saved to `outputs/metrics.csv`, figures to `outputs/*.png`, notebook screenshots to `screenshots/`.
9. **Visualisation, observations and conclusion** – in the notebook and README.

## 2. Data hygiene
* **Train / validation / test separation.** Validation data is used for model selection (best epoch, early
  stopping). The test split is never used for tuning; it is evaluated once per trained model.
* **No leakage.** Vocabularies and normalisation statistics come from the training split only.
* **Stratified splits** keep class proportions identical across splits.

## 3. Fair comparisons
When models are compared (optimizers, regularisers, plain vs residual, baseline vs CNN vs extension,
SimpleRNN vs LSTM vs GRU), the following are held fixed: data split, seed (hence identical initial weights for
identical architectures and identical batch order), batch size, epoch budget, optimizer settings (unless the
optimizer is the variable being studied) and evaluation code.

## 4. Reproducibility
* `shared/environment_utils.set_seed` seeds Python, NumPy and PyTorch, and enables deterministic cuDNN.
* Small run-to-run differences (typically < 0.5 percentage points) can still occur on GPU because some CUDA
  kernels are not bit-wise deterministic, and across different hardware / library versions.
* The software environment is printed at the start of every notebook.

## 5. Run modes – never mix them up
| Mode | Meaning | Use of results |
|---|---|---|
| `smoke` | tiny subsets, 1–2 epochs | only proves the code runs – **never reported** |
| `demo` | configuration documented in each README | **all reported numbers** |
| `full` | larger data / more epochs | for a full-scale run; not reported unless stated |

Every row in each `metrics.csv` carries a `run_mode` column.

## 6. Metrics
* Classification: accuracy, macro and weighted precision / recall / F1 (scikit-learn), confusion matrix,
  classification report.
* Cost: trainable parameter count, wall-clock training time, inference time.
* Training dynamics: per-epoch training/validation loss and accuracy, gradient norms where relevant.

## 7. Limitations
* Each configuration is trained with one seed; differences smaller than about one percentage point between models
  should not be over-interpreted.
* Demo configurations use limited epochs (and, in Program 1, data subsets) to keep the total runtime practical.
