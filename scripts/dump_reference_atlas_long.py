#!/usr/bin/env python3
"""Build three >28 s real-audio concatenations and run the Atlas reference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--oracle-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    sys.path.insert(0, str(args.reference_dir.resolve()))
    from atlas_asr import (  # noqa: E402
        AtlasASR,
        _split_long_audio_16k,
        compute_cer,
        compute_wer,
        load_mono_16k,
    )

    oracle = json.loads((args.oracle_dir / "reference.json").read_text())
    by_index = {c["index"]: c for c in oracle["clips"]}
    pairs = [(317, 2619), (1301, 2619), (1621, 2619)]
    asr = AtlasASR(args.checkpoint, args.tokenizer, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for a, b in pairs:
        ca, cb = by_index[a], by_index[b]
        wa, sr = sf.read(args.oracle_dir / ca["wav"], dtype="float32")
        wb, sr_b = sf.read(args.oracle_dir / cb["wav"], dtype="float32")
        if sr != 16000 or sr_b != sr:
            raise ValueError("expected mono 16 kHz oracle WAVs")
        wav = np.concatenate([wa, wb]).astype(np.float32)
        if len(wav) <= 28 * sr:
            raise ValueError("long-audio fixture is not over 28 s")
        name = f"long-{a}-{b}"
        sf.write(args.out_dir / f"{name}.wav", wav, sr, subtype="PCM_16")
        gold = f"{ca['gold']} {cb['gold']}"
        greedy = asr.transcribe_batch([wav], language="en", beam_size=1, batch_size=1)[0]
        beam4 = asr.transcribe_batch([wav], language="en", beam_size=4, batch_size=1)[0]
        chunks = _split_long_audio_16k(load_mono_16k(wav, sr=sr))
        record = {
            "name": name, "wav": f"{name}.wav", "n_samples": len(wav),
            "seconds": len(wav) / sr, "gold": gold,
            "reference_greedy": greedy, "reference_beam4": beam4,
            "reference_greedy_wer": compute_wer(gold, greedy),
            "reference_beam4_wer": compute_wer(gold, beam4),
            "reference_greedy_cer": compute_cer(gold, greedy),
            "reference_beam4_cer": compute_cer(gold, beam4),
            "chunk_samples": [len(c) for c in chunks],
        }
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
    (args.out_dir / "reference-long.json").write_text(
        json.dumps({"clips": records}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
