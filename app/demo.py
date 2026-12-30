"""Command-line demo: classify SMS messages as SCAM or legit with the final model.

Usage (from the project root, with the virtual environment active):

    python app/demo.py                      # interactive: type a message, press Enter
    python app/demo.py "Your parcel is held, pay here: http://x.co/y"
    python app/demo.py --examples           # run the 4 built-in example messages

The script loads models/final_model.pt, which is produced by the last cells of
notebooks/00_full_project.ipynb (the file is git-ignored: weights are not committed).

NOTE: RNNClassifier and TOKEN below are copies of the notebook definitions.
They must stay identical to the notebook, otherwise the saved weights will not match.
"""
import argparse
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "final_model.pt"
PAD, UNK = 0, 1

# Same tokenizer as the notebook: <phone>/<url> markers, words, or single symbols
TOKEN = re.compile(r"<phone>|<url>|[a-z0-9']+|[^\sa-z0-9]", re.I)

EXAMPLES = [
    "URGENT! You have won a £1000 prize. Call 09061701461 to claim now",
    "Hey, are we still on for dinner at 8 tonight?",
    "Your parcel is held. Pay the fee here: http://dhl-track-pay.co/x",
    "Can you send me the notes from class? thanks",
]


class RNNClassifier(nn.Module):
    """Embedding -> LSTM / BiLSTM -> Dropout -> Linear (same as the notebook)."""

    def __init__(self, vocab_size, emb_dim=100, hidden=64, bidirectional=False,
                 dropout=0.4, n_out=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        n_features = hidden * 2 if bidirectional else hidden
        self.output_layer = nn.Linear(n_features, n_out)
        self.bidirectional = bidirectional

    def forward(self, x, lengths):
        embedded = self.dropout(self.embedding(x))
        # Pack so the LSTM ignores the padding
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)
        if self.bidirectional:
            summary = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            summary = h_n[-1]
        return self.output_layer(self.dropout(summary))


def load_model(path=MODEL_PATH):
    """Rebuild the network from the checkpoint. Its shape is read from the weights."""
    if not path.exists():
        sys.exit(f"Model file not found: {path}\n"
                 "Run notebooks/00_full_project.ipynb to the end (it saves the model).")
    ckpt = torch.load(path, map_location="cpu")
    weights = ckpt["state_dict"]
    vocab_size, emb_dim = weights["embedding.weight"].shape
    hidden = weights["lstm.weight_hh_l0"].shape[1]
    bidirectional = "lstm.weight_ih_l0_reverse" in weights
    model = RNNClassifier(vocab_size, emb_dim, hidden, bidirectional)
    model.load_state_dict(weights)
    model.eval()
    return model, ckpt["vocab"], float(ckpt["threshold"]), int(ckpt["max_len"])


def predict(text, model, vocab, threshold, max_len):
    """Return (label, probability of scam) for one message."""
    text = re.sub(r"\s+", " ", text).strip()
    ids = [vocab.get(t, UNK) for t in TOKEN.findall(text.lower())][:max_len]
    length = max(1, len(ids))
    ids = ids + [PAD] * (max_len - len(ids))
    with torch.no_grad():
        logit = model(torch.tensor([ids]), torch.tensor([length]))
    probability = float(torch.sigmoid(logit).item())
    return ("SCAM" if probability >= threshold else "legit"), probability


def main():
    parser = argparse.ArgumentParser(description="SMS scam detector (demo)")
    parser.add_argument("message", nargs="?", help="message to classify")
    parser.add_argument("--examples", action="store_true", help="run built-in examples")
    args = parser.parse_args()

    model, vocab, threshold, max_len = load_model()
    kind = "BiLSTM" if model.bidirectional else "LSTM"
    print(f"Model: {kind} | decision threshold: {threshold:.3f}\n")

    if args.message or args.examples:
        for text in ([args.message] if args.message else EXAMPLES):
            label, p = predict(text, model, vocab, threshold, max_len)
            print(f"{label:5s} (p={p:.3f})  <-  {text}")
        return

    print("Type an SMS and press Enter (empty line to quit).")
    while True:
        text = input("> ").strip()
        if not text:
            break
        label, p = predict(text, model, vocab, threshold, max_len)
        print(f"   {label} (probability of scam: {p:.3f})")


if __name__ == "__main__":
    main()
