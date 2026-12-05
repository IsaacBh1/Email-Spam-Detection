#!/usr/bin/env python3
"""Turn the raw SpamAssassin email files into one structured CSV.

Input : data/raw/<subset>/<email files>   (created by download_data.py)
Output: data/emails.csv

Output columns
--------------
subject : decoded Subject header
body    : plain-text body (HTML is converted to text when necessary)
text    : subject + body, the column used by the models
label   : "spam" or "ham" (taken from the folder name)

Usage:
    python prepare_data.py
"""

from __future__ import annotations

import html
import re
from email import policy
from email.parser import BytesParser
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_CSV = ROOT / "data" / "emails.csv"
MIN_CHARS = 10  # emails shorter than this carry almost no usable signal


def label_for(folder: Path) -> str:
    """Folders whose name contains 'spam' are spam; all other folders are ham."""
    return "spam" if "spam" in folder.name.lower() else "ham"


def decode_part(part) -> str:
    """Decode one MIME part to text, tolerating broken charsets."""
    try:
        content = part.get_content()  # respects the declared charset
        return content if isinstance(content, str) else ""
    except Exception:
        payload = part.get_payload(decode=True)
        if payload is None:
            return ""
        charset = part.get_content_charset() or "utf-8"
        try:
            return payload.decode(charset, errors="replace")
        except (LookupError, UnicodeError):
            return payload.decode("utf-8", errors="replace")


def html_to_text(markup: str) -> str:
    """Very small HTML-to-text converter (no external dependency)."""
    markup = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", markup)
    markup = re.sub(r"(?s)<[^>]+>", " ", markup)
    markup = html.unescape(markup)
    return re.sub(r"\s+", " ", markup).strip()


def extract_body(message) -> str:
    """Walk a parsed email and collect its readable text."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if message.is_multipart():
        for part in message.walk():
            if part.is_multipart() or part.get_content_maintype() != "text":
                continue
            if (part.get_content_disposition() or "").lower() == "attachment":
                continue
            if part.get_content_subtype() == "plain":
                plain_parts.append(decode_part(part))
            elif part.get_content_subtype() == "html":
                html_parts.append(decode_part(part))
    elif message.get_content_maintype() == "text":
        content = decode_part(message)
        if message.get_content_subtype() == "html":
            html_parts.append(content)
        else:
            plain_parts.append(content)

    body = "\n".join(part for part in plain_parts if part.strip())
    if not body.strip() and html_parts:
        body = html_to_text("\n".join(html_parts))

    # Some spam messages are declared as text/plain but actually contain HTML
    # markup. Detect a few tags and strip them so model features stay meaningful.
    body = html.unescape(body)
    tag_hits = len(
        re.findall(r"(?i)<(?:html|body|br|p|div|font|td|tr|table|a|span)\b", body)
    )
    if tag_hits >= 3:
        body = html_to_text(body)

    return re.sub(r"[ \t]+", " ", body).strip()


def sanitize_text(value: str) -> str:
    """Remove control characters that would break CSV readers."""
    value = value.replace("\x00", " ")
    value = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", " ", value)
    return re.sub(r"[ \t]+", " ", value).strip()


def parse_email(path: Path) -> tuple[str, str, str]:
    """Return (subject, body, text) for a single raw email file."""
    with path.open("rb") as handle:
        message = BytesParser(policy=policy.default).parse(handle)

    subject = re.sub(r"\s+", " ", str(message.get("Subject", "") or "")).strip()
    subject = sanitize_text(subject)
    body = sanitize_text(extract_body(message))
    text = sanitize_text(f"subject: {subject}\n\n{body}" if subject else body)
    return subject, body, text


def main() -> int:
    if not RAW_DIR.is_dir():
        print("ERROR: data/raw/ not found. Run `python download_data.py` first.")
        return 1

    rows: list[dict[str, str]] = []
    failed = 0
    skipped = 0

    print("Parsing raw email files ...")
    for folder in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        label = label_for(folder)
        files = [
            p
            for p in sorted(folder.iterdir())
            if p.is_file() and p.name != "cmds" and not p.name.startswith(".")
        ]
        kept = 0
        for path in files:
            try:
                subject, body, text = parse_email(path)
            except Exception:
                failed += 1
                continue

            if len(re.sub(r"\s+", " ", text).strip()) < MIN_CHARS:
                skipped += 1
                continue

            rows.append({"subject": subject, "body": body, "text": text, "label": label})
            kept += 1
        print(f"  {folder.name:<14} {kept:>5} emails kept  (label: {label})")

    if not rows:
        print("ERROR: no usable emails were found.")
        return 1

    df = pd.DataFrame(rows)

    # Remove duplicate emails (same content, different files).
    before = len(df)
    dedup_key = (
        df["text"]
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    df = df.assign(_key=dedup_key).drop_duplicates("_key").drop(columns="_key")
    duplicates = before - len(df)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    counts = df["label"].value_counts()
    print("\nSummary")
    print("-------")
    print(f"Parsed files        : {before + failed + skipped}")
    print(f"Failed to parse     : {failed}")
    print(f"Skipped (empty/short): {skipped}")
    print(f"Removed duplicates  : {duplicates}")
    print(f"Saved {len(df)} unique emails to {OUTPUT_CSV.relative_to(ROOT)}")
    print("\nClass distribution:")
    for label in ("ham", "spam"):
        n = int(counts.get(label, 0))
        share = 100 * n / len(df)
        print(f"  {label:<5} {n:>5}  ({share:.1f}%)")
    print("\nNext step: python explore_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
