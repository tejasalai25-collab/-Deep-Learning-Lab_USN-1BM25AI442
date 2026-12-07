# Dataset Sources

All datasets are public and are downloaded automatically by the programs on first run into the
git-ignored `data/` folder. None of them is redistributed in this repository.

| Program | Dataset | Official source | Access used in code | Size | License / terms |
|---|---|---|---|---|---|
| 1 | Fashion-MNIST (70k 28×28 grayscale, 10 classes) | https://github.com/zalandoresearch/fashion-mnist | `torchvision.datasets.FashionMNIST(download=True)` | ~30 MB | MIT |
| 2 | Rotten Tomatoes movie reviews (10.7k sentences) | https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes | `datasets.load_dataset("cornell-movie-review-data/rotten_tomatoes")` | ~1 MB | see dataset card |
| 2 | CIFAR-10 (60k 32×32 colour, 10 classes) | https://www.cs.toronto.edu/~kriz/cifar.html · Hub mirror https://huggingface.co/datasets/uoft-cs/cifar10 | `datasets.load_dataset("uoft-cs/cifar10")` | ~120 MB | free for research use (Krizhevsky, 2009) |
| 2 | DistilBERT model card (metadata only, no weights) | https://huggingface.co/distilbert/distilbert-base-uncased | `huggingface_hub.ModelCard.load(...)` | few KB | Apache-2.0 |
| 3 | CIFAR-10 (same dataset, TensorFlow copy) | https://www.cs.toronto.edu/~kriz/cifar.html | `keras.datasets.cifar10.load_data()` (cached in `~/.keras/datasets`) | ~170 MB | free for research use (Krizhevsky, 2009) |
| 3 | MobileNetV2 ImageNet weights (no top) | https://keras.io/api/applications/mobilenet/ | `keras.applications.MobileNetV2(weights="imagenet")` | ~9 MB | Apache-2.0 (Keras Applications) |
| 4 | AG News (120k train / 7.6k test, 4 classes) | http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html · Hub: https://huggingface.co/datasets/fancyzhx/ag_news | `datasets.load_dataset("fancyzhx/ag_news")` | ~30 MB | non-commercial research use |
| 5 | Free Spoken Digit Dataset (3,000 WAV, 8 kHz, 6 speakers) | https://github.com/Jakobovski/free-spoken-digit-dataset | GitHub archive `master.zip`, extracted by `shared/data_utils.py` | ~20 MB | CC BY-SA 4.0 |
| 6 | IMDB Large Movie Review Dataset (25k train / 25k test) | https://ai.stanford.edu/~amaas/data/sentiment/ · Hub: https://huggingface.co/datasets/stanfordnlp/imdb | `datasets.load_dataset("stanfordnlp/imdb")` | ~85 MB | see dataset page (Maas et al., 2011) |

## Splits used
* **Fashion-MNIST:** stratified train/validation subsets from the official training split; test images come only
  from the official test split.
* **CIFAR-10:** 45,000 train / 5,000 validation (stratified from the official training split) / 10,000 official test.
* **CIFAR-10 (Program 3):** stratified subsets – 10,000 train and 2,000 validation (disjoint, from the official
  training split) and 2,000 test (from the official test split), seed 42.
* **AG News:** 95% / 5% stratified train/validation split of the official training split; official 7,600 test.
* **FSDD:** official recommendation – recordings with index 0–4 are test; we additionally use index 5–9 as
  validation and 10–49 as training.
* **IMDB:** 90% / 10% stratified train/validation split of the official training split; official 25,000 test.

## Offline / manual download
If automatic download fails (for example behind a proxy):
* Hugging Face datasets: set `HF_DATASETS_OFFLINE=1` after copying a cached `data/hf_cache` folder from another
  machine, or download the Parquet files from the dataset page.
* FSDD: download `master.zip` from the GitHub page above and place it at `data/fsdd/fsdd_master.zip`.
* Fashion-MNIST: place the four `*-ubyte.gz` files in `data/fashion_mnist/FashionMNIST/raw/`.
