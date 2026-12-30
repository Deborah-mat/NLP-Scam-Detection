import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.models.rnn import RNNClassifier, SMSDataset, train_model


@pytest.mark.parametrize("bidirectional", [False, True])
def test_output_shape_is_one_logit_per_message(bidirectional):
    model = RNNClassifier(vocab_size=20, emb_dim=8, hidden=4, bidirectional=bidirectional)
    x = torch.randint(2, 20, (5, 7))
    lengths = torch.tensor([7, 5, 3, 2, 1])
    assert model(x, lengths).shape == (5, 1)


def test_bilstm_has_reverse_weights_lstm_does_not():
    lstm = RNNClassifier(20, 8, 4, bidirectional=False)
    bilstm = RNNClassifier(20, 8, 4, bidirectional=True)
    assert "lstm.weight_ih_l0_reverse" not in lstm.state_dict()
    assert "lstm.weight_ih_l0_reverse" in bilstm.state_dict()
    assert bilstm.output_layer.in_features == 2 * lstm.output_layer.in_features


def test_padding_does_not_change_the_prediction():
    # Same message with more padding must give the same score (the LSTM stops at the real length)
    torch.manual_seed(0)
    model = RNNClassifier(20, 8, 4).eval()
    short = torch.tensor([[5, 6, 7, 0, 0]])
    long = torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0]])
    lengths = torch.tensor([3])
    with torch.no_grad():
        assert torch.allclose(model(short, lengths), model(long, lengths), atol=1e-6)


def test_training_learns_a_trivial_rule():
    # Messages containing word 3 are scams. The network must learn this and the loss must go down.
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n, max_len = 120, 6
    y = np.array([0, 1] * (n // 2))
    X = rng.integers(4, 12, size=(n, max_len))
    X[y == 1, 0] = 3
    lengths = np.full(n, max_len)
    loader = DataLoader(SMSDataset(X, lengths, y), batch_size=16, shuffle=True)
    model = RNNClassifier(vocab_size=12, emb_dim=8, hidden=8)
    history = train_model(model, loader, loader, y, lr=1e-2, max_epochs=40, patience=40)
    assert history[-1][0] < history[0][0]            # training loss decreased
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(torch.tensor(X), torch.tensor(lengths))).squeeze(1).numpy()
    assert ((scores >= 0.5).astype(int) == y).mean() > 0.9
