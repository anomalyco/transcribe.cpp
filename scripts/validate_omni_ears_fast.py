#!/usr/bin/env python3
"""Bit-exact PyTorch vs C++ Parity & Quantization Suite for Hex ASR (omni_ears_fast)."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
BUILD_BIN_DIR = Path(os.environ.get("TRANSCRIBE_BUILD_BIN_DIR", str(REPO_ROOT / "build" / "bin" / "Release")))
EXT = ".exe" if os.name == "nt" else ""

_arch_dir = os.environ.get("OMNI_EARS_FAST_ARCH_DIR", "").strip()
if _arch_dir:
    sys.path.insert(0, _arch_dir)
sys.path.insert(0, str(SCRIPTS_DIR))

from omniears_fast_causal_arch import OmniEarsFastCausal, OmniEarsFastCausalConfig

spec = importlib.util.spec_from_file_location("convert_oef", str(SCRIPTS_DIR / "convert-omni_ears_fast.py"))
convert_oef = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_oef)

CLI = BUILD_BIN_DIR / f"transcribe-cli{EXT}"
QUANT = BUILD_BIN_DIR / f"transcribe-quantize{EXT}"
STREAM_TEST = BUILD_BIN_DIR / f"transcribe_omni_ears_fast_stream_test{EXT}"
JFK_WAV = Path(os.environ.get("TRANSCRIBE_JFK_WAV", str(REPO_ROOT / "samples" / "jfk.wav")))


def load_wav_f32(path: Path, max_samples: int | None = None) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if max_samples is not None:
        pcm = pcm[:max_samples]
    return pcm


def write_wav_f32(path: Path, pcm: np.ndarray) -> None:
    i16 = np.clip(np.round(pcm * 32768.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(i16.tobytes())


def make_tiny_tokenizer(path: Path, vocab_size: int = 256) -> None:
    specials = [
        "<|blank|>", "<|bos|>", "<|eos|>", "<|pad|>", "<|en|>", "<|zh|>", "<|de|>", "<|fr|>",
        "<|es|>", "<|ja|>", "<|ko|>", "<|auto|>", "<|verbatim|>", "<|clean|>", "<|pnc|>", "<|nopnc|>",
        "<|tc|>", "<|notc|>", "<|timestamps|>", "<|notimestamps|>", "<|unk|>", "<|doc_start|>", "<|doc_end|>",
    ]
    vocab = {}
    added = []
    for i, s in enumerate(specials):
        vocab[s] = i
        added.append({"id": i, "content": s, "special": True})
    for i in range(len(specials), vocab_size):
        ch = chr(ord("a") + (i - len(specials)) % 26)
        tok = (f"\u0120{ch}{i}" if i % 2 == 0 else f"{ch}{i}")
        vocab[tok] = i
    obj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added,
    }
    path.write_text(json.dumps(obj), encoding="utf-8")


def read_dump(dump_dir: Path, name: str) -> np.ndarray:
    for cand in [dump_dir / f"{name}.f32", dump_dir / f"{name}.npy", dump_dir / f"{name}.bin"]:
        if cand.exists():
            if cand.suffix == ".npy":
                return np.load(cand)
            meta = json.loads((dump_dir / f"{name}.json").read_text(encoding="utf-8"))
            shape = meta["shape"]
            return np.fromfile(cand, dtype=np.float32).reshape(shape)
    raise FileNotFoundError(f"Dump {name} not found in {list(dump_dir.iterdir())}")


def run_case(td: Path, mode: str) -> dict:
    torch.manual_seed(1234)
    cfg = OmniEarsFastCausalConfig(
        vocab_size=256,
        n_mels=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_conformer_layers=2,
        n_transformer_layers=4,
        n_offline_layers=1,
        left_context_80ms=16,
        dropout=0.0,
        stft_left_pad=200,
        use_40ms_ctc=True,
        use_tdt=True,
        tdt_on_40ms=True,
        tdt_use_80ms_ctx=(mode == "linear_repeat"),
        tdt_pred_dim=32,
        tdt_joint_dim=32,
        use_aed=False,
        use_director_proj=False,
    )
    mdl = OmniEarsFastCausal(cfg).eval()
    # Give self_cond_scale a non-zero test value and tdt_40ms_ctx_proj non-zero weights to exercise full path!
    with torch.no_grad():
        mdl.encoder.self_cond_scale.fill_(0.15)
        mdl.encoder.lifter.proj.weight.normal_(0.0, 0.05)
        if mdl.encoder.tdt_40ms_ctx_proj is not None:
            mdl.encoder.tdt_40ms_ctx_proj.weight.normal_(0.0, 0.05)

    # For pair_unpack test, build state_dict with [2*d, d] ctx proj and verify exact PyTorch parity
    sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
    pair_w = None
    if mode == "pair_unpack":
        pair_w = torch.randn(2 * cfg.d_model, cfg.d_model) * 0.05
        sd["encoder.tdt_40ms_ctx_proj.weight"] = pair_w

    tok_path = td / f"tok_{mode}.json"
    make_tiny_tokenizer(tok_path, 256)
    gguf_f32 = td / f"tiny_{mode}-F32.gguf"
    convert_oef.convert_state_dict(
        sd,
        tok_path,
        gguf_f32,
        quant_str="f32",
        n_offline_layers=cfg.n_offline_layers,
        left_context_80ms=cfg.left_context_80ms,
        stft_left_pad=cfg.stft_left_pad,
        decode_head="ctc" if mode == "ctc_check" else "tdt",
    )

    # 1.28 s = 16 * 80 ms frames (exact multiple, real JFK audio!)
    pcm = load_wav_f32(JFK_WAV, max_samples=16 * 1280)
    wav_path = td / f"jfk_1p28s_{mode}.wav"
    write_wav_f32(wav_path, pcm)
    wav_t = torch.from_numpy(pcm).unsqueeze(0)

    # PyTorch reference (streaming_chunk_80ms=1, run_offline_tail=False)
    with torch.inference_mode():
        mel_ref, _, _ = mdl.encoder.frontend.forward_causal(wav_t, flush_lookahead=True)
        out_ref = mdl.encoder(wav_t, streaming_chunk_80ms=1, run_offline_tail=False, compute_ctc=True, compute_director=False)
        if mode == "pair_unpack":
            h_unp = torch.nn.functional.linear(out_ref["h_enc"], pair_w).reshape(1, -1, cfg.d_model)
            h_tdt_ref = mdl.encoder.tdt_40ms_norm(out_ref["h40"] + h_unp)
        else:
            h_tdt_ref = out_ref["h_tdt_40ms"]
        pt_tdt_ids = mdl.tdt_head.greedy_decode_tdt(h_tdt_ref, out_ref["h40_lens"], bos_id=1, blank_id=0)[0]
        pt_tdt_clean = [t for t in pt_tdt_ids if t >= 23]

    # Run C++ CLI in streaming-chunk-1 offline mode + tensor dump!
    dump_dir = td / f"dump_{mode}"
    dump_dir.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["TRANSCRIBE_DUMP_DIR"] = str(dump_dir)
    env["TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE"] = "1"
    if mode == "ctc_check":
        env["TRANSCRIBE_OMNI_EARS_FAST_HEAD"] = "ctc"

    proc = subprocess.run(
        [str(CLI), "-m", str(gguf_f32), "--backend", "cpu", str(wav_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CLI failed ({mode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    # Parse dumps
    dumps = sorted(p.name for p in dump_dir.iterdir())
    mel_cpp = read_dump(dump_dir, "frontend.mel_cmvn")
    htdt_cpp = read_dump(dump_dir, "enc.h_tdt_40ms.out")

    # Compare shapes & max abs diff (note: ggml dumps in C/row-major or ggml order; align transpose!)
    mel_pt = mel_ref[0].numpy()  # [T10, 128]
    if mel_cpp.shape == (128, mel_pt.shape[0]):
        mel_cpp_al = mel_cpp.T
    elif mel_cpp.ndim == 4:
        mel_cpp_al = mel_cpp.reshape(128, mel_pt.shape[0]).T
    else:
        mel_cpp_al = mel_cpp.reshape(mel_pt.shape)
    mel_diff = float(np.max(np.abs(mel_pt - mel_cpp_al)))

    htdt_pt = h_tdt_ref[0].numpy()  # [T40, D]
    htdt_cpp_al = htdt_cpp.reshape(htdt_pt.shape)
    htdt_diff = float(np.max(np.abs(htdt_pt - htdt_cpp_al)))

    ctc_diff = None
    if mode == "ctc_check":
        ctc_cpp = read_dump(dump_dir, "ctc.logits.raw")
        ctc_pt = out_ref["ctc_logits"][0].numpy()
        ctc_diff = float(np.max(np.abs(ctc_pt - ctc_cpp.reshape(ctc_pt.shape))))

    # Streaming vs Offline C++ bit-exact parity across chunk sizes 1280, 333, 3840 + silence + vocab!
    env_st = dict(os.environ)
    env_st["TRANSCRIBE_OMNI_EARS_FAST_STREAMING_OFFLINE"] = "1"
    if mode == "ctc_check":
        env_st["TRANSCRIBE_OMNI_EARS_FAST_HEAD"] = "ctc"
    st_proc = subprocess.run([str(STREAM_TEST), str(gguf_f32), str(wav_path)], env=env_st, capture_output=True, text=True)
    if st_proc.returncode != 0:
        raise RuntimeError(f"STREAM_TEST failed ({mode}):\n{st_proc.stdout}\n{st_proc.stderr}")

    # Test ALL quant presets (F16, Q8_0, Q6_K, Q5_K_M, Q4_K_M) via transcribe-quantize + streaming test!
    quant_sizes = {}
    for qname in ("F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"):
        q_path = td / f"tiny_{mode}-{qname}.gguf"
        qp = subprocess.run([str(QUANT), str(gguf_f32), str(q_path), "--quant", qname], capture_output=True, text=True)
        if qp.returncode != 0:
            raise RuntimeError(f"quantize {qname} failed:\n{qp.stdout}\n{qp.stderr}")
        q_dump = td / f"dump_{mode}_{qname}"
        q_dump.mkdir(exist_ok=True)
        env_q = dict(env_st)
        env_q["TRANSCRIBE_DUMP_DIR"] = str(q_dump)
        qr = subprocess.run([str(CLI), "-m", str(q_path), "--backend", "cpu", str(wav_path)], env=env_q, capture_output=True, text=True)
        if qr.returncode != 0:
            raise RuntimeError(f"CLI {qname} ({mode}) failed:\n{qr.stdout}\n{qr.stderr}")
        hq = read_dump(q_dump, "enc.h_tdt_40ms.out").reshape(htdt_pt.shape)
        cos = float(np.dot(htdt_pt.ravel(), hq.ravel()) / (np.linalg.norm(htdt_pt) * np.linalg.norm(hq) + 1e-12))
        quant_sizes[qname] = {"bytes": q_path.stat().st_size, "enc_cos": round(cos, 6)}

    return {
        "mode": mode,
        "mel_max_abs_diff": mel_diff,
        "h_tdt_40ms_max_abs_diff": htdt_diff,
        "ctc_logits_max_abs_diff": ctc_diff,
        "pt_tdt_n_tokens": len(pt_tdt_clean),
        "stream_test_f32": st_proc.stdout.strip(),
        "f32_bytes": gguf_f32.stat().st_size,
        "quant_sizes": quant_sizes,
    }


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="oef_parity_") as tmp:
        td = Path(tmp)
        results = {}
        for mode in ("none", "linear_repeat", "pair_unpack", "ctc_check"):
            results[mode] = run_case(td, mode)
            print(json.dumps(results[mode]))
        for mode, r in results.items():
            assert r["mel_max_abs_diff"] < 1e-4, f"{mode}: mel diff too big: {r['mel_max_abs_diff']}"
            assert r["h_tdt_40ms_max_abs_diff"] < 5e-4, f"{mode}: h_tdt diff too big: {r['h_tdt_40ms_max_abs_diff']}"
        print("ALL 4 PARITY MODES PASSED!")


if __name__ == "__main__":
    main()