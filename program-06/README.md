# Program 6 — Recurrent Networks and Sentiment Classification

Run:

```bash
pip install -r requirements.txt
python program-06/program_06_rnn_lstm_gru.py
```

Compares SimpleRNN, LSTM, and GRU on a synthetic long-range memory task, demonstrates vanishing/exploding gradient behavior, and compares a SimpleRNN sentiment model with a stacked bidirectional LSTM. Padded token sequences use an embedding mask. Saves parameter counts, training time, and test accuracy in CSV files.
