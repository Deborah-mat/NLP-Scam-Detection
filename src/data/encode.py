"""Turn raw SMS text into the integer sequences used by the LSTM / BiLSTM.

These functions are the same as the ones in notebooks/00_full_project.ipynb (part 5.1),
written once here so that the demo and the tests use exactly the same code.
"""
import re
from collections import Counter

PAD = 0   # index of the padding token
UNK = 1   # index of the unknown-word token

# Tokenizer: <phone>/<url> markers, words (letters, digits, apostrophes) or single symbols.
TOKEN = re.compile(r"<phone>|<url>|[a-z0-9']+|[^\sa-z0-9]", re.I)


def clean_text(text):
    # Same light cleaning as the data: collapse spaces and strip the ends.
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    # "Win £500 now!" -> ['win', '£', '500', 'now', '!']
    return TOKEN.findall(clean_text(text).lower())


def build_vocab(texts, min_freq=2):
    # Word -> index. Built on the TRAIN texts only; rare words are left out (they become <unk>).
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, count in counter.items():
        if count >= min_freq:
            vocab[word] = len(vocab)      # next free index
    return vocab


def encode_text(text, vocab, max_len):
    # Returns (indices padded to max_len, real length). Unknown words -> UNK, long texts are truncated.
    ids = [vocab.get(token, UNK) for token in tokenize(text)][:max_len]
    length = max(1, len(ids))             # an empty message still has length 1 (the LSTM needs >= 1)
    ids = ids + [PAD] * (max_len - len(ids))
    return ids, length
