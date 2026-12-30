"""Command-line demo: classify SMS messages as SCAM or legit with the final model.

Usage (from the project root, with the virtual environment active):

    python app/demo.py                      # interactive: type a message, press Enter
    python app/demo.py "Your parcel is held, pay here: http://x.co/y"
    python app/demo.py --examples           # run the 4 built-in example messages

The script loads models/final_model.pt, which is produced by the last cells of
notebooks/00_full_project.ipynb (the file is git-ignored: weights are not committed).
The model and the tokenizer come from src/ (src/models/rnn.py, src/data/encode.py).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))          # so that `import src...` works when run as `python app/demo.py`

from src.models.predict import load_model, predict  # noqa: E402

MODEL_PATH = ROOT / "models" / "final_model.pt"

EXAMPLES = [
    "URGENT! You have won a £1000 prize. Call 09061701461 to claim now",
    "Hey, are we still on for dinner at 8 tonight?",
    "Your parcel is held. Pay the fee here: http://dhl-track-pay.co/x",
    "Can you send me the notes from class? thanks",
]


def main():
    parser = argparse.ArgumentParser(description="SMS scam detector (demo)")
    parser.add_argument("message", nargs="?", help="message to classify")
    parser.add_argument("--examples", action="store_true", help="run built-in examples")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        sys.exit(f"Model file not found: {MODEL_PATH}\n"
                 "Run notebooks/00_full_project.ipynb to the end (it saves the model).")
    model, vocab, threshold, max_len = load_model(MODEL_PATH)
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
