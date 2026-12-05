#!/usr/bin/env python3
"""Classify an email from the command line.

Examples:
    python predict.py "Congratulations! You won a free prize, click here"
    python predict.py --file my_email.txt
    cat my_email.txt | python predict.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"


def read_input(args: argparse.Namespace) -> str:
    if args.file:
        return args.file.read_text(encoding="utf-8", errors="replace")
    if args.text:
        return " ".join(args.text)
    if sys.stdin.isatty():
        print("Paste the email, then press Ctrl-D:")
    return sys.stdin.read()


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify an email as spam or ham.")
    parser.add_argument("text", nargs="*", help="Email text (optional if --file/stdin is used)")
    parser.add_argument("-f", "--file", type=Path, help="Read the email from a text file")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print("ERROR: model not found. Run `python train_models.py` first.")
        return 1

    text = read_input(args).strip()
    if not text:
        print("ERROR: empty email.")
        return 1

    model = joblib.load(MODEL_PATH)
    classes = [str(c) for c in model.classes_]
    probabilities = model.predict_proba([text])[0]
    spam_probability = float(probabilities[classes.index("spam")])
    label = classes[int(probabilities.argmax())]

    print()
    print(f"Prediction       : {label.upper()}")
    print(f"Spam probability : {spam_probability:.4f}")
    print(f"Ham probability  : {1 - spam_probability:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
