#!/usr/bin/env python3
"""Report Atlas C++ transcript and intermediate parity against the local oracle."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np


def norm_en(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def edit(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: str, hyp: str) -> float:
    return edit(norm_en(ref).split(), norm_en(hyp).split()) / max(len(norm_en(ref).split()), 1)


def norm_cer(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if ('\u4e00' <= c <= '\u9fff') or ('\u3400' <= c <= '\u4dbf') or c.isalnum())


def cer(ref: str, hyp: str) -> float:
    return edit(list(norm_cer(ref)), list(norm_cer(hyp))) / max(len(norm_cer(ref)), 1)


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return {
        "cosine": float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)),
        "max_abs": float(np.max(np.abs(a - b))),
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
    }


def read_dump(directory: Path, stem: str) -> np.ndarray:
    meta = json.loads((directory / f"{stem}.json").read_text())
    return np.fromfile(directory / f"{stem}.f32", dtype="<f4").reshape(meta["shape"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--cpp-dir", type=Path, required=True)
    p.add_argument("--dump-dir", type=Path)
    p.add_argument("--reference-key", choices=["reference_greedy", "reference_beam4"], default="reference_greedy")
    args = p.parse_args()
    ref = json.loads((args.oracle / "reference.json").read_text())
    rows = []
    for clip in ref["clips"]:
        path = args.cpp_dir / f"{Path(clip['wav']).stem}.txt"
        text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        reference = clip[args.reference_key]
        row = {
            "index": clip["index"], "id": clip["id"], "cpp": text,
            "reference": reference,
            "exact_reference": text == reference,
            "wer_vs_reference": wer(reference, text),
            "cer_vs_reference": cer(reference, text),
            "wer_vs_gold": wer(clip["gold"], text),
            "cer_vs_gold": cer(clip["gold"], text),
            "reference_wer_vs_gold": wer(clip["gold"], reference),
            "reference_cer_vs_gold": cer(clip["gold"], reference),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    summary = {
        "n": len(rows), "exact": sum(r["exact_reference"] for r in rows),
        "aggregate_wer_vs_reference": wer(
            " ".join(c[args.reference_key] for c in ref["clips"]),
            " ".join(r["cpp"] for r in rows)),
        "aggregate_cer_vs_reference": cer(
            " ".join(c[args.reference_key] for c in ref["clips"]),
            " ".join(r["cpp"] for r in rows)),
        "aggregate_wer_vs_gold": wer(
            " ".join(c["gold"] for c in ref["clips"]), " ".join(r["cpp"] for r in rows)),
    }
    print("SUMMARY " + json.dumps(summary))
    if args.dump_dir:
        parity = {
            "sub_conv1": metrics(np.load(args.oracle / "reference-sub-conv1.npy"),
                                 read_dump(args.dump_dir, "enc.sub.conv1.out")),
            "sub_dw2": metrics(np.load(args.oracle / "reference-sub-dw2.npy"),
                               read_dump(args.dump_dir, "enc.sub.dw2.out")),
            "sub_pw2": metrics(np.load(args.oracle / "reference-sub-pw2.npy"),
                               read_dump(args.dump_dir, "enc.sub.pw2.out")),
            "mel": metrics(np.load(args.oracle / "reference-mel.npy").T,
                           read_dump(args.dump_dir, "frontend.mel_cmvn")),
            "subsampling": metrics(np.load(args.oracle / "reference-subsampling.npy"),
                                   read_dump(args.dump_dir, "enc.subsampling.out")),
            "encoder": metrics(np.load(args.oracle / "reference-encoder.npy"),
                               read_dump(args.dump_dir, "enc.final.out")),
            "ctc_logits": metrics(np.load(args.oracle / "reference-ctc-logits.npy"),
                                  read_dump(args.dump_dir, "ctc.logits.raw")),
        }
        print("PARITY " + json.dumps(parity))
        (args.cpp_dir / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    (args.cpp_dir / "comparison.json").write_text(
        json.dumps({"summary": summary, "clips": rows}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
