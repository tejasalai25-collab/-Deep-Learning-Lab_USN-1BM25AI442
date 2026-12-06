# Program 3 — Residual CNNs and Transfer Learning

Run from the repository root:

```bash
pip install -r requirements.txt
python program-03/program_03_residual_transfer_gradcam.py
```

Compares plain and residual CNNs on a CIFAR-10 subset, uses augmentation and batch normalization, compares frozen MobileNetV2 feature extraction with partial fine-tuning, and saves feature-map and Grad-CAM visualizations. Pretrained weights require an internet connection on first run.
