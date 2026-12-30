"""Load the saved model (models/final_model.pt) and score one SMS. Used by app/demo.py."""
from pathlib import Path

import torch

from src.data.encode import encode_text
from src.models.rnn import RNNClassifier


def load_model(path):
    # The checkpoint stores the weights, not the architecture: the shape is read from the weights.
    ckpt = torch.load(Path(path), map_location="cpu")
    weights = ckpt["state_dict"]
    vocab_size, emb_dim = weights["embedding.weight"].shape
    hidden = weights["lstm.weight_hh_l0"].shape[1]
    bidirectional = "lstm.weight_ih_l0_reverse" in weights     # only a BiLSTM has reverse weights
    model = RNNClassifier(vocab_size, emb_dim, hidden, bidirectional)
    model.load_state_dict(weights)
    model.eval()
    return model, ckpt["vocab"], float(ckpt["threshold"]), int(ckpt["max_len"])


def predict(text, model, vocab, threshold, max_len):
    # Returns (label, probability of scam) for one message.
    ids, length = encode_text(text, vocab, max_len)
    with torch.no_grad():
        logit = model(torch.tensor([ids]), torch.tensor([length]))
    probability = float(torch.sigmoid(logit).item())
    return ("SCAM" if probability >= threshold else "legit"), probability


def scam_logit(text, model, vocab, max_len):
    # Raw score before the sigmoid (log-odds of scam). Unlike the probability, it does not get stuck near 1.
    ids, length = encode_text(text, vocab, max_len)
    with torch.no_grad():
        return float(model(torch.tensor([ids]), torch.tensor([length])).item())
