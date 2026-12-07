# Program 3 – Observations (demo run, seed 42)

All numbers below come from the executed notebook
[`../notebooks/Program_3_Residual_CNN_Transfer_Learning.ipynb`](../notebooks/Program_3_Residual_CNN_Transfer_Learning.ipynb)
(10,000 train / 2,000 validation / 2,000 test CIFAR-10 images, one run per configuration).

## Dataset and preprocessing
* The stratified subsets contain exactly 1,000 / 200 / 200 images per class; test images come only from the official
  test set.
* Training-subset channel statistics: mean 0.4925 / 0.4828 / 0.4478, std 0.2470 / 0.2438 / 0.2618 (close to those of the
  full CIFAR-10 training set, so the subset is representative).

## Plain vs residual CNN (13 convolutional layers)
* Test accuracy 0.7365 (plain) vs 0.7360 (residual); macro F1 0.7308 vs 0.7290 – no meaningful difference.
* The residual network has 10,624 more parameters (the two 1×1 projection shortcuts) and took 13 % longer to train
  (594 s vs 526 s).
* Both reached their best validation accuracy in the final (40th) epoch: training was stopped by the epoch limit, not by
  early stopping. Validation curves were noisy in the first 15 epochs (validation-loss spikes up to ≈ 3), then
  stabilised as the learning rate was reduced.
* Generalisation gaps were similar (0.083 plain, 0.085 residual).
* Per class: automobile, ship, truck and horse were recognised best (F1 0.80–0.91); cat was worst (F1 0.53 plain,
  0.45 residual). Most frequent confusions: dog → cat (39 / 40 images), cat → dog (34 / 40), bird → frog (28, plain),
  deer → frog (42, residual).

## Depth study (25 convolutional layers)
* Plain: test 0.6405, clean training accuracy 0.6868 – lower than the 13-layer plain network's 0.8133, i.e. the deeper
  plain network is harder to *optimise* (degradation), not more overfitted.
* Residual: test 0.6670 (+2.65 points over the deep plain network), training accuracy 0.7234.
* Both deep networks needed about 2.5× the training time of the 13-layer networks (1,331 s and 1,408 s) and were still
  below the 13-layer networks after 40 epochs.

## Data augmentation and batch normalisation (ablation)
* Without augmentation the networks almost memorised the training data (training accuracy 0.9715 plain, 0.9994 residual)
  while validation accuracy was only 0.690 / 0.681: the train–validation gap grew from ≈ 0.08 to 0.28 / 0.32 and test
  accuracy fell by 3.05 / 2.40 points; test loss rose from ≈ 0.83 to 1.43 / 1.31 (over-confident wrong predictions).
  The plain network without augmentation was the only run stopped early (best epoch 24, stopped at 32).
* Without batch normalisation test accuracy fell by 6.85 points (plain) and 3.75 points (residual). Without BN the
  residual network was clearly better than the plain one (0.6985 vs 0.6680), unlike in the BN setting.
* Runs without BN were faster per epoch (≈ 10 s vs ≈ 13 s), because BN adds computation.

## Transfer learning (MobileNetV2, 128×128 input)
* Frozen feature extraction: 12,810 trainable parameters (only the new head), 0.7845 test accuracy after 15 epochs
  (best epoch 14) in 261 s – already better than both from-scratch CNNs.
* During the frozen stage the training accuracy (measured with augmentation and dropout active) stayed *below* the
  validation accuracy; on clean training images it was 0.8389. This is the effect of augmentation and dropout during
  training, not of a data problem.
* Partial fine-tuning (layers from `block_13_expand`, BN frozen, learning rate 10⁻⁵): 1,676,170 trainable parameters,
  0.8235 test accuracy (+3.90 points), test loss 0.537 (from 0.614). Stage time 407 s, total 668 s. The best validation
  accuracy (0.8420) came in the last fine-tuning epoch, so further fine-tuning could still help.
* Per-class recall gains from fine-tuning: deer +16.0, bird +11.5, dog +6.5 points; cat remained the hardest class
  (recall 0.615).

## Feature maps
* Test image: a white horse in side view.
* Stem / stage 1 (32×32): silhouette, colour regions and oriented edges (legs as vertical lines, the ground line).
* Stage 2 (16×16): larger parts – back line, legs, ground.
* Stage 3 (8×8): coarse, abstract blobs over the body region.
* Plain and residual networks show the same overall hierarchy; individual channels differ because the networks were
  trained separately.

## Grad-CAM
* Ship: all three models correct with high confidence, heat on the hull.
* Automobile: all correct, heat on the car body (plain/residual concentrated, MobileNetV2 broader).
* Airplane: all correct; the custom CNNs highlight the aircraft and part of the surrounding sky.
* Bird (a large bird head): plain ("dog") and residual ("horse") were wrong, their heat lies on the bird's head/eye region;
  MobileNetV2 was correct (0.83) with heat near the beak and neck.
* Cat: plain and MobileNetV2 correct, residual predicted "deer".
* Horse: residual correct (0.67); plain predicted "dog"; MobileNetV2 predicted "dog" with heat on the background above the
  horse – an example of a prediction driven by context rather than by the object.
* Class specificity: correlation between the map of the predicted class and of another class: 0.143 (plain), −0.190
  (residual).
* Resolution limits: 8×8 maps for the custom CNNs and 4×4 for MobileNetV2 – only coarse localisation is possible.
