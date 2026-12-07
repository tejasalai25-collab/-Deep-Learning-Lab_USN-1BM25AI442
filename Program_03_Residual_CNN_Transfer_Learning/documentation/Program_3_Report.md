# Implementation of Residual Connections and Comparison of Plain and Residual CNNs

**Deep Learning – Self-Learning Lab, Program 3 (Continuous Evaluation)**
Tejas Alai · USN 1BM25AI442 · Third Year B.E., Artificial Intelligence and Machine Learning ·
BMS College of Engineering, Bengaluru

---

## 1. Title
Implementation of Residual Connections and Comparison of Plain and Residual CNNs, with Data Augmentation, Batch
Normalisation, MobileNetV2 Transfer Learning, Feature-Map Visualisation and Grad-CAM on CIFAR-10.

## 2. Aim
To implement residual connections and compare plain and residual convolutional neural networks; to apply data
augmentation and batch normalisation; to compare frozen feature extraction with partial fine-tuning of a pretrained
lightweight CNN on a CIFAR-10 subset; and to visualise feature maps and Grad-CAM explanations.

## 3. Abstract
Two convolutional networks with identical layers – one plain, one with residual (skip) connections – were implemented
in TensorFlow/Keras and trained on a stratified 10,000-image subset of CIFAR-10 under identical conditions. At a depth
of 13 convolutional layers both reached the same test accuracy (73.7 % vs 73.6 % on 2,000 test images). When the depth
was increased to 25 layers, the plain network degraded more strongly and the residual network was 2.7 percentage points
more accurate (66.7 % vs 64.1 %). Ablation runs showed that data augmentation reduced the train–validation accuracy
gap from about 0.30 to 0.08 and that batch normalisation added 3.8–6.9 points of test accuracy. An ImageNet-pretrained
MobileNetV2 used as a frozen feature extractor reached 78.5 % with only 12,810 trainable parameters, and partial
fine-tuning of its last blocks raised this to 82.4 %. Feature maps showed the expected progression from edges to
abstract part detectors, and Grad-CAM showed that correct predictions were mostly based on the object region.

## 4. Introduction
Deeper networks can represent more complex functions, but simply stacking more layers makes optimisation harder:
beyond a certain depth even the *training* error of plain networks increases (the degradation problem). Residual
networks (ResNets) address this with shortcut connections that add a block's input to its output. Two further tools are
used almost universally in modern CNNs: batch normalisation, which stabilises training, and data augmentation, which
improves generalisation. When the training set is small, transferring a network pretrained on a large dataset such as
ImageNet is usually more effective than training from scratch. Finally, explanation methods such as feature-map
visualisation and Grad-CAM help to check *what* a network has learned. This program implements and measures all of these
on CIFAR-10.

## 5. Objectives
1. Implement a plain CNN with convolution, ReLU, max pooling, flattening, dense layers and batch normalisation.
2. Implement a residual CNN with the Functional API: two-convolution residual blocks, BN after every convolution, ReLU,
   and 1×1 projection shortcuts where the dimensions change.
3. Train both with the same data, split, optimiser and seed and compare accuracy, loss, precision, recall, F1,
   parameters, training time, confusion matrices and classification reports.
4. Apply data augmentation (flip, rotation, translation, zoom) to training data only and quantify its effect and that of
   batch normalisation.
5. Use ImageNet MobileNetV2 for frozen feature extraction and partial fine-tuning and compare the two.
6. Visualise feature maps and Grad-CAM heatmaps for the plain CNN, the residual CNN and MobileNetV2.

## 6. Theoretical Background
A convolutional layer applies K learned filters of size k×k to its input; each output value is a weighted sum over a
local window plus a bias, so the layer detects local patterns anywhere in the image (weight sharing, translation
equivariance). Stacking layers increases the receptive field so that later layers combine simple patterns into more
complex ones. A non-linearity (ReLU, max(0, x)) follows each convolution; max pooling keeps the largest value in each
2×2 window, halving the resolution. The final feature maps are flattened and classified by dense layers; the network
outputs one logit per class, and softmax + cross-entropy is minimised with a gradient-based optimiser (Adam).

## 7. CNN Architecture (plain network)
```
input 32×32×3
stem     Conv3×3(32) – BN – ReLU
stage 1  2 blocks × [Conv3×3(32) – BN – ReLU] × 2      → MaxPool 2×2   (16×16×32)
stage 2  2 blocks × [Conv3×3(64) – BN – ReLU] × 2      → MaxPool 2×2   (8×8×64)
stage 3  2 blocks × [Conv3×3(128) – BN – ReLU] × 2     → MaxPool 2×2   (4×4×128)
Flatten (2,048) – Dense(128) – ReLU – Dropout(0.3) – Dense(10) (logits)
```
13 convolutional layers, 948,266 trainable parameters. Convolutions use He-normal initialisation and no bias (BN
provides the shift).

## 8. Residual Connections
The residual CNN keeps the plain network's stem, stages, pooling and head, and wraps every pair of convolutions in a
residual block:
```
x ──► Conv3×3 – BN – ReLU ──► Conv3×3 – BN ──► (+) ──► ReLU ──► y
│                                              ▲
└──────────── identity  or  1×1 Conv – BN ─────┘
```
If the block keeps the number of channels the shortcut is the identity; at the first block of stages 2 and 3 the channels
change (32→64, 64→128), so a 1×1 convolution with batch normalisation projects x to the new width. Spatial size never
changes inside a block (padding "same", stride 1; downsampling happens in the pooling layers), so after the projection
both tensors have identical shapes – the implementation checks this explicitly before the `Add` layer. The network has 6
residual additions (4 identity, 2 projection shortcuts) and 958,890 trainable parameters; the 10,624 extra parameters
are those of the two projections.

Why it helps: with y = F(x) + x, the gradient is ∂L/∂x = ∂L/∂y · (∂F/∂x + I). Even if ∂F/∂x is small, the identity
term passes the gradient unchanged to earlier layers, and a block can represent the identity simply by driving F to zero.

## 9. Batch Normalisation
For every channel BN computes the mean μ_B and variance σ²_B over the mini-batch (and spatial positions), normalises
x̂ = (x − μ_B)/√(σ²_B + ε) and outputs γx̂ + β with learned γ, β. This keeps each layer's input distribution in a stable
range, allows larger learning rates, makes training less sensitive to initialisation and adds slight regularising noise.
During inference the running averages of μ and σ² collected during training are used, so predictions do not depend on
the batch. In this program BN follows every convolution of both custom networks; an ablation removes it.

## 10. Data Augmentation
Random horizontal flip, random rotation of up to ±0.05 of a full turn (±18°), random translation of up to ±10 % (≈ 3
pixels) and random zoom of ±10 %, with reflection padding, are applied with Keras preprocessing layers to every training
batch. Each epoch therefore sees different versions of the images, which prevents the network from memorising
individual training pixels and encourages invariance to small geometric changes. The layers are called with
`training=True` only in the training pipeline; validation and test images are not augmented.

## 11. Transfer Learning
Features learned on a large dataset are largely generic in early layers (edges, colours, textures) and increasingly
task-specific in later layers. Transfer learning reuses such a network for a new task. MobileNetV2 is a lightweight
ImageNet CNN (≈ 2.3 M parameters without the classifier) built from inverted residual blocks: a 1×1 expansion, a 3×3
depthwise convolution and a linear 1×1 projection, with shortcuts between blocks of equal shape.

## 12. Frozen Feature Extraction
MobileNetV2 is loaded with ImageNet weights and `include_top=False` (the 1000-class head removed); every backbone layer is
frozen and the backbone is called with `training=False`. A new head – GlobalAveragePooling2D → Dropout(0.2) → Dense(10)
– is trained with Adam (learning rate 10⁻³). Only 12,810 parameters are trained; the CIFAR images are resized to 128×128
and scaled to [−1, 1] with `mobilenet_v2.preprocess_input`, the preprocessing used in pre-training.

## 13. Partial Fine-Tuning
Starting from the trained feature-extraction model, the backbone layers from `block_13_expand` onwards (the last four
inverted-residual blocks and the final 1×1 convolution, layers 116–153 of 154) are made trainable, while earlier layers
stay frozen. **All BatchNormalization layers remain frozen** and, because the backbone is called with
`training=False`, they keep using their ImageNet statistics: updating BN statistics with small CIFAR batches would
change the features abruptly and destroy what was learned. The model is **recompiled** (required for the new
`trainable` flags to take effect) with a learning rate of 10⁻⁵, 100× smaller than in stage A, so that the pretrained
weights are adjusted gently. 1,676,170 parameters are trainable in this stage.

## 14. Dataset Description
CIFAR-10 contains 60,000 32×32 colour images in 10 balanced classes (airplane, automobile, bird, cat, deer, dog, frog,
horse, ship, truck): 50,000 official training and 10,000 official test images. A stratified subset with seed 42 is used:
10,000 training and 2,000 validation images (disjoint, both from the official training set) and 2,000 test images from
the official test set – 1,000 / 200 / 200 images per class. Test images are used only once, for the final evaluation.
Pixel standardisation statistics are computed on the training subset only.

## 15. Methodology
* Same seed (42) reset before building each model; deterministic GPU kernels enabled.
* Custom CNNs: Adam (10⁻³), batch 64, sparse categorical cross-entropy on logits, up to 40 epochs, EarlyStopping on
  validation accuracy (patience 8, best weights restored), ReduceLROnPlateau (factor 0.5 on validation-loss
  plateaus), best-model checkpointing.
* Experiments: (1) plain vs residual at 13 conv layers; (2) depth study at 25 conv layers (4 blocks per stage);
  (3) ablation without augmentation and without BN for both architectures; (4) MobileNetV2 frozen (≤ 15 epochs) and
  fine-tuned (≤ 15 further epochs).
* Evaluation on the 2,000 test images: accuracy, macro precision / recall / F1, test loss, confusion matrix and
  per-class report; training accuracy measured on clean (non-augmented) training images in inference mode; training
  time measured as wall-clock time of `fit`.

## 16. Implementation Details
| Module | Responsibility |
|---|---|
| `src/data_loader.py` | CIFAR-10 loading, stratified subsets, augmentation layers, `tf.data` pipelines, preprocessing |
| `src/plain_cnn.py` | `conv_bn_relu`, shared classifier head, `build_plain_cnn` |
| `src/residual_cnn.py` | `residual_block` (identity / projection shortcut, shape check), `build_residual_cnn` |
| `src/transfer_learning.py` | `build_mobilenetv2_classifier`, `unfreeze_top_layers` |
| `src/training.py` | seeding, GPU memory growth, compile, `train_model` with callbacks and timing |
| `src/evaluation.py` | predictions, metrics, reports, confusion matrices, comparison charts |
| `src/explainability.py` | feature maps, Grad-CAM for flat and nested models, overlays |

Environment: Python 3.11.18, TensorFlow 2.18.1, Keras 3.16.0, NVIDIA RTX 3070 Laptop GPU (WSL2). The whole notebook took
117 minutes; it also runs on Google Colab without changes (the first cell clones the repository).

## 17. Feature-Map Visualisation
A sub-model returns the activations of the stem and of the last layer of each stage for one test image (a white horse in
side view); for each layer the eight channels with the largest mean activation are plotted. The stem and stage-1 maps
(32×32) look like filtered copies of the image: silhouettes, colour regions and oriented edges (vertical legs,
diagonal textures, the ground line). Stage-2 maps (16×16) respond to larger parts such as the back line, the legs and the
ground. Stage-3 maps (8×8) are coarse blobs over the body region that no longer resemble the image. This is the expected
hierarchy: early layers detect simple local patterns, deeper layers combine them into larger, more abstract and more
class-specific features at lower resolution.

## 18. Grad-CAM Explanations
For an input image the gradient of the predicted class logit y_c with respect to a convolutional feature map A is
computed with `tf.GradientTape`. Each channel k is weighted by α_k (its gradient averaged over all positions), the
weighted channels are summed, a ReLU keeps only positive evidence, and the map is normalised to [0, 1], bilinearly
resized and overlaid on the image. Target layers: `stage3_out` (8×8) for the custom CNNs and `out_relu` (4×4 at 128×128
input) for MobileNetV2; for the nested MobileNetV2 the head layers are re-applied inside the tape so that the gradient
reaches the backbone output.

Six test images (airplane, automobile, bird, cat, horse, ship) were explained. For correctly classified objects such as
the ship and the car, all three models highlight the object itself. Misclassifications are revealing: for the horse,
the fine-tuned MobileNetV2 predicted "dog" while its heatmap lies on the background above the animal. As a sanity check,
the map for the predicted class and for a different class were nearly uncorrelated (r = 0.14 plain, −0.19 residual),
showing that the explanations are class-specific. Limitation: the maps are coarse because the target layers have very
low resolution.

## 19. Experimental Results
| Metric | Plain CNN | Residual CNN | MobileNetV2 frozen | MobileNetV2 fine-tuned |
|---|---|---|---|---|
| Test accuracy | 0.7365 | 0.7360 | 0.7845 | **0.8235** |
| Precision (macro) | 0.7367 | 0.7393 | 0.7887 | **0.8262** |
| Recall (macro) | 0.7365 | 0.7360 | 0.7845 | **0.8235** |
| F1-score (macro) | 0.7308 | 0.7290 | 0.7825 | **0.8218** |
| Test loss | 0.8339 | 0.8318 | 0.6136 | **0.5374** |
| Training time | 526 s | 594 s | 261 s | 668 s (both stages) |
| Trainable parameters | 948,266 | 958,890 | 12,810 | 1,676,170 |

| Supporting run | Test acc. | F1 | Train acc. (clean) | Val acc. |
|---|---|---|---|---|
| Plain CNN, 25 conv layers | 0.6405 | 0.6286 | 0.6868 | 0.6355 |
| Residual CNN, 25 conv layers | 0.6670 | 0.6513 | 0.7234 | 0.6470 |
| Plain CNN, no augmentation | 0.7060 | 0.7042 | 0.9715 | 0.6900 |
| Residual CNN, no augmentation | 0.7120 | 0.7151 | 0.9994 | 0.6810 |
| Plain CNN, no BN | 0.6680 | 0.6596 | 0.7496 | 0.6680 |
| Residual CNN, no BN | 0.6985 | 0.6911 | 0.7988 | 0.6755 |

Per-class results, confusion matrices and all curves are in `results/` and in the executed notebook.

## 20. Comparative Analysis
* **Plain vs residual (13 layers):** equal within noise (−0.05 points accuracy, −0.002 F1). With BN, a 13-layer plain
  network is not yet deep enough to suffer from optimisation problems.
* **Depth:** doubling the depth lowered the plain network's training accuracy from 0.813 to 0.687 – it became harder to
  optimise, not more overfitted. The residual network kept a higher training accuracy (0.723) and was 2.65 points more
  accurate on the test set, which is the effect residual connections are designed for. Within 40 epochs both deeper
  networks were still worse than the 13-layer ones.
* **Augmentation:** without it, both networks nearly memorised the training set (97–100 % training accuracy) while
  validation accuracy stayed at 68–69 %; with it the gap fell to ≈ 0.08 and test accuracy rose by 2.4–3.1 points.
* **Batch normalisation:** +6.9 points (plain) and +3.8 points (residual). The residual network depended less on BN,
  because its shortcuts already ease gradient flow.
* **Transfer learning:** the frozen MobileNetV2 beat both from-scratch CNNs with 1.4 % of their trainable parameters
  and half their training time, because its ImageNet features are already rich. Fine-tuning the last blocks adapted
  those features to CIFAR-10 and added 3.9 points, at the cost of 130× more trainable parameters and 2.6× the time;
  recall improved most for deer (+16 points) and bird (+11.5 points).
* **Classes:** cat was the hardest class for all models; dog ↔ cat and deer/bird → frog were the most common confusions.

## 21. Observations
Detailed, figure-by-figure observations are listed in [`observations.md`](observations.md). The main ones: shortcuts
matter at larger depth, augmentation is the strongest regulariser, BN substantially improves both networks, pretrained
features outperform training from scratch on 10,000 images, and Grad-CAM confirms that correct predictions rely mostly on
the object.

## 22. Advantages and Limitations
**Advantages.** Plain and residual models differ only in the shortcuts, so the comparison is controlled; identical seeds,
splits and training settings; stratified, leakage-free splits; ablations isolate augmentation and BN; real Grad-CAM
computed from gradients with a class-specificity check; the notebook runs unchanged on Colab.

**Limitations.** One run per configuration (no confidence intervals) – differences below about 1–2 points are not
reliable on 2,000 test images; a 40-epoch budget at which most from-scratch models and the fine-tuning stage were still
improving (best epoch = last epoch), so longer training would raise the numbers and could change small differences; a
10,000-image subset instead of the full 50,000; Grad-CAM maps are coarse (8×8 and 4×4); the fine-tuned model was trained
for more epochs in total than the frozen one.

## 23. Conclusion
Residual connections were implemented with identity and 1×1 projection shortcuts. At 13 layers they gave no advantage,
but at 25 layers the residual network optimised better and was more accurate than its plain counterpart, illustrating
why residual connections are essential for deep networks. Data augmentation and batch normalisation improved
generalisation and accuracy substantially. Transfer learning with MobileNetV2 was the most accurate approach; partial
fine-tuning with frozen BN layers and a small learning rate improved on frozen feature extraction from 78.5 % to 82.4 %.
Feature maps and Grad-CAM made the learned representations and decisions visible and showed that correct predictions
were mostly based on the object region.

## 24. References
1. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016, pp. 770–778.
   arXiv:1512.03385.
2. K. He, X. Zhang, S. Ren, J. Sun. *Identity Mappings in Deep Residual Networks.* ECCV 2016. arXiv:1603.05027.
3. S. Ioffe, C. Szegedy. *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.*
   ICML 2015. arXiv:1502.03167.
4. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.*
   CVPR 2018. arXiv:1801.04381.
5. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. *Grad-CAM: Visual Explanations from Deep
   Networks via Gradient-based Localization.* ICCV 2017. arXiv:1610.02391.
6. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* Technical report, University of Toronto, 2009.
7. J. Yosinski, J. Clune, Y. Bengio, H. Lipson. *How transferable are features in deep neural networks?* NeurIPS 2014.
   arXiv:1411.1792.
8. C. Shorten, T. M. Khoshgoftaar. *A survey on Image Data Augmentation for Deep Learning.* Journal of Big Data 6, 60
   (2019).
9. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei. *ImageNet: A Large-Scale Hierarchical Image Database.*
   CVPR 2009.
10. Keras documentation – *Transfer learning & fine-tuning*: https://keras.io/guides/transfer_learning/
11. Keras documentation – *Grad-CAM class activation visualization*: https://keras.io/examples/vision/grad_cam/
12. Keras documentation – *Keras Applications (MobileNetV2)*: https://keras.io/api/applications/mobilenet/
13. Keras documentation – *Image augmentation layers*: https://keras.io/api/layers/preprocessing_layers/image_augmentation/
14. TensorFlow documentation – *tf.data: Build TensorFlow input pipelines*: https://www.tensorflow.org/guide/data
15. TensorFlow tutorial – *Transfer learning and fine-tuning*: https://www.tensorflow.org/tutorials/images/transfer_learning
