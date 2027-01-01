#!/usr/bin/env python3
"""Download Vietnamese Wikipedia plaintext shards and clean them into work/corpus/vi_clean.txt.

Source: ffatty/plaintext-wikipedia-full-vietnamese (CC BY-SA 4.0),
derived from Vietnamese Wikipedia dumps by Wikimedia Foundation.
"""
import glob
import gzip
import re
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "work" / "corpus"
REPO = "ffatty/plaintext-wikipedia-full-vietnamese"
PARTS = ["04", "06", "07", "08", "09", "10", "11", "13", "14"]


def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    for p in PARTS:
        out = CORPUS / f"viwiki_{p}.txt.gz"
        if not out.exists():
            url = f"https://huggingface.co/datasets/{REPO}/resolve/main/data/viwiki_{p}_of_16.txt.gz"
            print("Downloading", out.name, flush=True)
            urllib.request.urlretrieve(url, out)
    dst = CORPUS / "vi_clean.txt"
    n = chars = 0
    with dst.open("w", encoding="utf-8") as w:
        for gz in sorted(glob.glob(str(CORPUS / "viwiki_*.txt.gz"))):
            with gzip.open(gz, "rt", encoding="utf-8", errors="ignore") as f:
                lines = [l.strip() for l in f]
            for i in range(0, len(lines) - 1, 3):
                title, body = lines[i], lines[i + 1]
                if not body or len(body) < 120:
                    continue
                text = unicodedata.normalize("NFC", f"{title}\n{body}")
                text = re.sub(r"[ \t]+", " ", text)
                w.write(text + "\n\n")
                n += 1
                chars += len(text)
    print(f"Wrote {n:,} articles, {chars/1e6:.1f}M chars -> {dst}")


if __name__ == "__main__":
    main()
