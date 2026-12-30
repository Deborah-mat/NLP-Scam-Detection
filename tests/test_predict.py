import torch

from src.data.encode import PAD, UNK
from src.models.predict import load_model, predict
from src.models.rnn import RNNClassifier


def _save(tmp_path, bidirectional):
    torch.manual_seed(0)
    model = RNNClassifier(vocab_size=6, emb_dim=8, hidden=4, bidirectional=bidirectional)
    vocab = {"<pad>": PAD, "<unk>": UNK, "free": 2, "prize": 3, "hello": 4, "friend": 5}
    path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "vocab": vocab, "threshold": 0.5, "max_len": 10}, path)
    return path


def test_load_model_recovers_lstm_or_bilstm_from_the_weights(tmp_path):
    for bidirectional in (False, True):
        model, vocab, threshold, max_len = load_model(_save(tmp_path, bidirectional))
        assert model.bidirectional == bidirectional
        assert threshold == 0.5 and max_len == 10 and len(vocab) == 6


def test_predict_returns_label_and_probability(tmp_path):
    model, vocab, threshold, max_len = load_model(_save(tmp_path, True))
    label, probability = predict("Free prize!", model, vocab, threshold, max_len)
    assert label in ("SCAM", "legit") and 0.0 <= probability <= 1.0
    assert label == ("SCAM" if probability >= threshold else "legit")
