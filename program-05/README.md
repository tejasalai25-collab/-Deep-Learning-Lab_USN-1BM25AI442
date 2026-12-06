# Program 5 — NumPy RNN and BPTT

Run:

```bash
pip install -r requirements.txt
python program-05/program_05_numpy_rnn_mfcc.py
```

Implements a vanilla RNN and BPTT gradients from scratch, checks gradients numerically, and plots hidden-state evolution. For spoken-digit classification, add `spoken_digits_mfcc.npz` in this folder with arrays `X` (N,T,F) and `y` (N,) containing digit labels 0–9. This program does not pretend to have trained on MFCC audio if that prepared dataset has not been supplied.
