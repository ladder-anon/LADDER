from __future__ import annotations

import re
import csv
import sys
from pathlib import Path

from safetensors import safe_open

sys.path.insert(0, "external_refs/f71ddc197a4286b5b9b8c19e")
from comfy.text_encoders.flux import Flux2Tokenizer, FluxTokenizer
from comfy.text_encoders.qwen_image import QwenImageTokenizer
from comfy.text_encoders.z_image import ZImageTokenizer


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "step1-choicePic/outputs/07_selected_base_data.csv"
OUTPUT = ROOT / "analysis/docci_token_counts.csv"
ERNIE_ENCODER = Path("external_refs/a8d63c05e0df84d0049cfb65.safetensors")


def count(tokenized):
    return {key: sum(sum(item[2] > 0 for item in block) for block in blocks)
            for key, blocks in tokenized.items()}


def main():
    with INPUT.open(newline="", encoding="utf-8") as stream:
        docci = list(csv.DictReader(stream))
    if len(docci) != 500 or any(not row.get("description") for row in docci) or len({row["example_id"] for row in docci}) != 500:
        raise ValueError("DOCCI description sanity failed")
    with safe_open(str(ERNIE_ENCODER), framework="pt", device="cpu") as file:
        tekken = file.get_tensor("tekken_model")
    tokenizers = {
        "zimage": ZImageTokenizer(), "qwen": QwenImageTokenizer(),
        "flux": FluxTokenizer(),
        "ernie": Flux2Tokenizer(tokenizer_data={"tekken_model": tekken}),
    }
    rows = []
    for row in docci:
        text = row["description"].strip()
        words = len(re.findall(r"\b[\w'-]+\b", text))
        for generator, tokenizer in tokenizers.items():
            tokenized = tokenizer.tokenize_with_weights(text, return_word_ids=True)
            n = count(tokenized)
            rows.append({
                "image_id": row["example_id"], "generator": generator, "words": words,
                "primary_tokens": n[{"zimage": "qwen3_4b", "qwen": "qwen25_7b",
                                     "flux": "t5xxl", "ernie": "mistral3_24b"}[generator]],
                "clip_l_tokens": n.get("l", 0),
                "clip_l_chunks": len(tokenized.get("l", [])),
                "t5_tokens": n.get("t5xxl", 0),
            })
    if len(rows) != 2000 or len({(row["image_id"], row["generator"]) for row in rows}) != 2000:
        raise ValueError("Token count coverage failed")
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    with OUTPUT.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
