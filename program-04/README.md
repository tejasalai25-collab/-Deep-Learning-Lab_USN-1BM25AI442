# Program 4 — Multi-kernel 1D CNN for AG News

Run:

```bash
pip install -r requirements.txt
python program-04/program_04_agnews_multikernel.py
```

Compares a mean-pooled embedding baseline, multi-kernel 1D CNN, and a student extension that fuses word-level and character-level CNN features. Saves ablation results to `program-04/ablation_results.csv`. AG News is downloaded from Hugging Face.
