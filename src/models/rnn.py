"""LSTM / BiLSTM classifier and its training loop (same as notebooks/00_full_project.ipynb, parts 6-7)."""
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.data.encode import PAD


class SMSDataset(Dataset):
    # Holds the encoded messages of one set.

    def __init__(self, X, lengths, labels):
        self.X = torch.tensor(X, dtype=torch.long)              # (n_messages, MAX_LEN) word indices
        self.lengths = torch.tensor(lengths, dtype=torch.long)  # (n_messages,) real lengths
        self.labels = torch.tensor(labels)                      # (n_messages,) targets

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.lengths[i], self.labels[i]


class RNNClassifier(nn.Module):
    # Embedding -> LSTM / BiLSTM -> Dropout -> Linear

    def __init__(self, vocab_size, emb_dim=100, hidden=64, bidirectional=False,
                 dropout=0.4, n_out=1, pretrained=None):
        super().__init__()
        # Word index -> vector of size emb_dim (padding_idx: the padding vector stays at zero)
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if pretrained is not None:
            self.embedding.weight.data.copy_(torch.as_tensor(pretrained))

        # batch_first=True -> inputs shaped (batch, sequence, features)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)

        # A BiLSTM gives twice as many features (forward + backward states)
        n_features = hidden * 2 if bidirectional else hidden
        self.output_layer = nn.Linear(n_features, n_out)
        self.bidirectional = bidirectional

    def forward(self, x, lengths):
        # x: (batch, MAX_LEN) word indices ; lengths: (batch,) real lengths
        embedded = self.dropout(self.embedding(x))              # (batch, MAX_LEN, emb_dim)

        # Pack: tell the LSTM where each message really ends, so it ignores the padding
        packed = nn.utils.rnn.pack_padded_sequence(embedded, lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)                         # h_n: (directions, batch, hidden)

        if self.bidirectional:
            summary = torch.cat([h_n[-2], h_n[-1]], dim=1)      # forward state + backward state
        else:
            summary = h_n[-1]                                   # last state of the LSTM
        return self.output_layer(self.dropout(summary))         # logits (batch, n_out)


def train_model(model, train_loader, val_loader, y_train, lr=2e-3, max_epochs=30, patience=4,
                verbose=False, class_weighted=True):
    # Trains `model`, stops early, restores the best weights, returns the loss history.
    n_out = model.output_layer.out_features

    if n_out == 1:
        # pos_weight = number of legitimate / number of scams: scam errors count more
        pos_weight = torch.tensor((y_train == 0).sum() / (y_train == 1).sum(), dtype=torch.float)
        if not class_weighted:
            pos_weight = torch.tensor(1.0)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        make_target = lambda y: y.float().unsqueeze(1)          # shape (batch, 1)
    else:
        class_weights = torch.tensor(len(y_train) / (n_out * np.bincount(y_train)), dtype=torch.float)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        make_target = lambda y: y

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0
    history = []                                                # (train loss, validation loss) per epoch

    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        for x, lengths, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x, lengths), make_target(y))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, lengths, y in val_loader:
                val_loss += criterion(model(x, lengths), make_target(y)).item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        history.append((train_loss, val_loss))
        if verbose:
            print(f"epoch {epoch + 1:02d} | train loss {train_loss:.4f} | validation loss {val_loss:.4f}")

        # Early stopping on the validation loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_weights)                         # go back to the best epoch
    return history
