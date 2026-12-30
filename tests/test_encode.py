from src.data.encode import PAD, UNK, build_vocab, encode_text, tokenize


def test_tokenize_lowercases_and_splits_symbols():
    assert tokenize("Win £500 now!") == ["win", "£", "500", "now", "!"]


def test_tokenize_keeps_masking_markers():
    assert tokenize("Call <phone> or visit <url>") == ["call", "<phone>", "or", "visit", "<url>"]


def test_build_vocab_keeps_only_frequent_words():
    vocab = build_vocab(["free prize now", "free call now", "hello"], min_freq=2)
    assert vocab["<pad>"] == PAD and vocab["<unk>"] == UNK
    assert "free" in vocab and "now" in vocab       # seen twice
    assert "hello" not in vocab                      # seen once -> becomes <unk>


def test_encode_pads_truncates_and_marks_unknown_words():
    vocab = {"<pad>": PAD, "<unk>": UNK, "free": 2}
    ids, length = encode_text("free zzz", vocab, max_len=4)
    assert ids == [2, UNK, PAD, PAD] and length == 2
    ids, length = encode_text("free free free free free", vocab, max_len=3)
    assert ids == [2, 2, 2] and length == 3          # truncated to max_len


def test_encode_empty_message_has_length_one():
    ids, length = encode_text("", {"<pad>": PAD, "<unk>": UNK}, max_len=3)
    assert ids == [PAD, PAD, PAD] and length == 1
