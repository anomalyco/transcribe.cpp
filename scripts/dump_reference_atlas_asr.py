#!/usr/bin/env python3
"""Run the local AtlasFastConformerASR oracle on real audio and dump parity data."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torch.nn.functional as F


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--librispeech-parquet", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--indices", default="0,317,641,977,1301,1621,2003,2619")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dump-index", type=int, default=0)
    args = p.parse_args()

    sys.path.insert(0, str(args.reference_dir.resolve()))
    from atlas_asr import AtlasASR, compute_cer, compute_wer  # noqa: E402

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    indices = [int(x) for x in args.indices.split(",")]
    table = pq.read_table(args.librispeech_parquet)
    if len(table) != 2620:
        raise ValueError(f"expected 2620 test-clean rows, got {len(table)}")
    rows = table.take(indices).to_pylist()
    if any("audio" not in r or "text" not in r for r in rows):
        raise ValueError(f"unexpected parquet schema: {table.schema}")

    asr = AtlasASR(args.checkpoint, args.tokenizer, device=args.device)
    manifest = []
    for j, (index, row) in enumerate(zip(indices, rows)):
        audio = row["audio"]
        wav_bytes = audio["bytes"] if isinstance(audio, dict) else audio
        raw, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
        wav_path = out / f"ls-{index:04d}.wav"
        sf.write(wav_path, raw, sr, subtype="PCM_16")

        # Explicit beam_size=1 is the C++ port's CTC-length-capped greedy policy.
        greedy = asr.transcribe_batch(
            [raw], sr=sr, language="en", mode="aed", beam_size=1, batch_size=1
        )[0]
        ctc = asr.transcribe_batch(
            [raw], sr=sr, language="en", mode="ctc", batch_size=1
        )[0]
        beam = asr.transcribe_batch(
            [raw], sr=sr, language="en", mode="aed", beam_size=4, batch_size=1
        )[0]

        wav = asr._lang_to_id("en")  # Validate language mapping on the actual oracle object.
        assert wav == 4
        norm = __import__("atlas_asr").load_mono_16k(raw, sr=sr)
        wav_t = torch.from_numpy(norm).unsqueeze(0).to(asr.device)
        len_t = torch.tensor([len(norm)], device=asr.device)
        with torch.inference_mode():
            enc, valid, logits, _ = asr.model.encode_audio(wav_t, wav_lens=len_t)
            ctc_ids = asr.model.greedy_decode_ctc(logits, valid)[0]
            aed_ids = asr.model.greedy_decode_aed(
                enc, valid, lang_id=4, ctc_lens_hint=[len(ctc_ids)]
            )[0]
        aed_text = asr._decode_ids(aed_ids)
        if aed_text != greedy:
            raise AssertionError(f"direct greedy != transcribe_batch for row {index}")

        record = {
            "index": index,
            "id": row.get("id"),
            "wav": wav_path.name,
            "sample_rate": sr,
            "n_samples": len(raw),
            "normalized_samples": len(norm),
            "gold": row["text"],
            "reference_greedy": greedy,
            "reference_ctc": ctc,
            "reference_beam4": beam,
            "greedy_first5_ids": aed_ids[:5],
            "ctc_first5_ids": ctc_ids[:5],
            "reference_greedy_wer": compute_wer(row["text"], greedy),
            "reference_greedy_cer": compute_cer(row["text"], greedy),
        }
        manifest.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

        if index == args.dump_index:
            with torch.inference_mode():
                mel, t10 = asr.model.frontend(wav_t, wav_lens=len_t)
                sub, t40 = asr.model.subsampling(mel.to(asr.model.subsampling.conv1.weight.dtype), t10)
                sm = asr.model.subsampling
                c1 = F.silu(sm.conv1(mel.to(sm.conv1.weight.dtype).unsqueeze(1)))
                dw = sm.dw2(c1)
                pw = F.silu(sm.pw2(dw))
            np.save(out / "reference-mel.npy", mel[0].float().cpu().numpy())
            np.save(out / "reference-sub-conv1.npy", c1[0].float().cpu().numpy().transpose(0, 2, 1))
            np.save(out / "reference-sub-dw2.npy", dw[0].float().cpu().numpy().transpose(0, 2, 1))
            np.save(out / "reference-sub-pw2.npy", pw[0].float().cpu().numpy().transpose(0, 2, 1))
            np.save(out / "reference-subsampling.npy", sub[0].float().cpu().numpy())
            np.save(out / "reference-encoder.npy", enc[0].float().cpu().numpy())
            np.save(out / "reference-ctc-logits.npy", logits[0].float().cpu().numpy())
            np.save(out / "reference-pcm.npy", norm)
            np.save(out / "reference-valid.npy", valid[0].cpu().numpy())
            print(f"dumped row {index}: mel={tuple(mel.shape)} sub={tuple(sub.shape)} "
                  f"enc={tuple(enc.shape)} logits={tuple(logits.shape)}", flush=True)

    summary = {
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(args.tokenizer),
        "parquet": str(args.librispeech_parquet),
        "device": str(asr.device),
        "torch": torch.__version__,
        "n": len(manifest),
        "aggregate_greedy_wer": compute_wer(
            [r["gold"] for r in manifest], [r["reference_greedy"] for r in manifest]
        ),
        "aggregate_greedy_cer": compute_cer(
            [r["gold"] for r in manifest], [r["reference_greedy"] for r in manifest]
        ),
        "clips": manifest,
    }
    (out / "reference.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
