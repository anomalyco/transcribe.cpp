#!/usr/bin/env python3
"""Compare Atlas C++ long-audio transcripts with the reference and gold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_atlas_asr import cer, wer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--cpp-dir", type=Path, required=True)
    args = p.parse_args()
    records = json.loads((args.oracle / "reference-long.json").read_text())["clips"]
    rows = []
    for clip in records:
        path = args.cpp_dir / f"{clip['name']}.txt"
        text = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        row = {
            "name": clip["name"], "seconds": clip["seconds"], "cpp": text,
            "exact_reference_beam4": text == clip["reference_beam4"],
            "wer_vs_reference_beam4": wer(clip["reference_beam4"], text),
            "cer_vs_reference_beam4": cer(clip["reference_beam4"], text),
            "wer_vs_gold": wer(clip["gold"], text),
            "cer_vs_gold": cer(clip["gold"], text),
            "reference_beam4_wer_vs_gold": clip["reference_beam4_wer"],
            "reference_beam4_cer_vs_gold": clip["reference_beam4_cer"],
            "reference_chunk_samples": clip["chunk_samples"],
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    summary = {
        "n": len(rows), "exact": sum(r["exact_reference_beam4"] for r in rows),
        "aggregate_wer_vs_reference": wer(
            " ".join(c["reference_beam4"] for c in records), " ".join(r["cpp"] for r in rows)),
        "aggregate_wer_vs_gold": wer(
            " ".join(c["gold"] for c in records), " ".join(r["cpp"] for r in rows)),
    }
    print("SUMMARY " + json.dumps(summary))
    (args.cpp_dir / "comparison-long.json").write_text(
        json.dumps({"summary": summary, "clips": rows}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
