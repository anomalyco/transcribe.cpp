#!/usr/bin/env python3
"""Convert AtlasFastConformerASR safetensors + HF tokenizers JSON to GGUF v3."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType, LlamaFileType
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.gguf_common import (  # noqa: E402
    TOKEN_TYPE_BYTE,
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    add_general_identity,
    gguf_writer,
)

SPECIAL_TOKENS = ["<blank>", "<bos>", "<eos>", "<|auto|>", "<|en|>", "<|zh|>", "<pad>"]


def load_reference(reference_dir: Path):
    sys.path.insert(0, str(reference_dir.resolve()))
    from atlas_fastconformer_asr import AtlasFastConformerASR

    return AtlasFastConformerASR


def extract_tokenizer(path: Path, vocab_size: int) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = data["model"]
    if model["type"] != "BPE" or not model.get("byte_fallback"):
        raise ValueError("Atlas tokenizer must be byte-fallback BPE")
    tok_by_id = {int(i): (s, False) for s, i in model["vocab"].items()}
    for item in data.get("added_tokens", []):
        tok_by_id[int(item["id"])] = (item["content"], bool(item.get("special")))
    if set(tok_by_id) != set(range(vocab_size)):
        raise ValueError(f"tokenizer ids are not exactly 0..{vocab_size - 1}")
    tokens, types = [], []
    for i in range(vocab_size):
        token, special = tok_by_id[i]
        tokens.append(token)
        types.append(TOKEN_TYPE_CONTROL if special else
                     TOKEN_TYPE_BYTE if token.startswith("<0x") else TOKEN_TYPE_NORMAL)
    if tokens[:7] != SPECIAL_TOKENS:
        raise ValueError(f"special-token layout mismatch: {tokens[:7]}")
    merges = [" ".join(pair) if isinstance(pair, list) else pair for pair in model["merges"]]
    return {"tokens": tokens, "types": types, "merges": merges}


def target_type(name: str, quant: GGMLQuantizationType) -> GGMLQuantizationType:
    # Norms and biases stay F32; CTC is F32 in export_state_dict. Conv kernels
    # are quantized too and promoted to F32 in the graph (they are tiny).
    if name.startswith("frontend.") or name.startswith("ctc_head.") or \
       name.endswith(".bias") or "norm" in name:
        return GGMLQuantizationType.F32
    # Q8_0 needs 32-element rows. The 3x3 conv kernels have row lengths
    # 3/9, so preserve those tiny kernels as Hex-compatible F16.
    if quant == GGMLQuantizationType.Q8_0 and (name in {
        "subsampling.conv1.weight", "subsampling.dw2.weight", "subsampling.pw2.weight"
    } or name.endswith(".conv_dw.weight")):
        return GGMLQuantizationType.F16
    return quant


def add_tensor(writer, name: str, tensor: torch.Tensor, quant: GGMLQuantizationType) -> None:
    arr = tensor.detach().cpu().float().contiguous().numpy()
    typ = target_type(name, quant)
    raw_shape = arr.shape
    import gguf
    if typ == GGMLQuantizationType.F32:
        encoded = arr
    elif typ == GGMLQuantizationType.F16:
        encoded = arr.astype(np.float16)
    elif typ == GGMLQuantizationType.Q8_0:
        # GGML quantizes one output row at a time. Flatten convolution
        # tails into that row instead of looking only at PyTorch's last kW.
        flat = arr.reshape(arr.shape[0], -1)
        if flat.shape[-1] % 32:
            raise ValueError(f"{name}: Q8_0 row size {flat.shape[-1]} is not divisible by 32")
        encoded = gguf.quants.quantize(flat, typ)
        raw_shape = encoded.shape
    else:
        raise ValueError(f"unsupported target type {typ}")
    writer.add_tensor(name, encoded, raw_shape=raw_shape, raw_dtype=typ)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("out_path", type=Path)
    p.add_argument("--reference-dir", type=Path, required=True)
    p.add_argument("--quant", choices=["q8_0", "f16", "f32"], default="q8_0")
    args = p.parse_args()
    quant = GGMLQuantizationType[args.quant.upper()]

    Atlas = load_reference(args.reference_dir)
    sd = load_file(str(args.checkpoint), device="cpu")
    vocab_size, d_model = sd["tok_emb.weight"].shape
    n_enc = len({k.split(".")[1] for k in sd if k.startswith("enc_layers.")})
    n_dec = len({k.split(".")[1] for k in sd if k.startswith("dec_layers.")})
    model = Atlas(vocab_size=vocab_size, d_model=d_model, n_enc_layers=n_enc,
                  n_dec_layers=n_dec, n_heads=d_model // 64, dropout=0.0)
    incompatible = model.load_state_dict(sd, strict=False)
    if incompatible.missing_keys != ["lm_head.weight"] or incompatible.unexpected_keys:
        raise ValueError(f"checkpoint/state-dict mismatch: {incompatible}")
    model.lm_head.weight = model.tok_emb.weight
    exported = model.export_state_dict()
    if set(exported) != set(sd) - {"lm_head.weight"}:
        raise ValueError("export_state_dict tensor set differs from checkpoint")
    for name, tensor in exported.items():
        expected = torch.float32 if "frontend" in name or "ctc_head" in name else torch.bfloat16
        if tensor.dtype != expected:
            raise TypeError(f"{name}: export dtype {tensor.dtype}, expected {expected}")

    tok = extract_tokenizer(args.tokenizer, vocab_size)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf_writer(str(args.out_path), "atlas_asr")
    file_type = {"q8_0": LlamaFileType.MOSTLY_Q8_0,
                 "f16": LlamaFileType.MOSTLY_F16,
                 "f32": LlamaFileType.ALL_F32}[args.quant]
    add_general_identity(writer, name="Atlas FastConformer ASR EN+ZH",
                         basename="atlas-fastconformer-asr", size_label="417M",
                         file_type=file_type, languages=["en", "zh"], author="Anomaly")
    writer.add_string("stt.variant", "en-zh")
    writer.add_array("stt.languages", ["en", "zh"])
    writer.add_bool("stt.capability.streaming", False)
    writer.add_bool("stt.capability.translate", False)
    writer.add_bool("stt.capability.lang_detect", False)
    writer.add_bool("stt.capability.speaker_diarization", False)

    hp = {
        "stt.atlas_asr.vocab_size": vocab_size,
        "stt.atlas_asr.d_model": d_model,
        "stt.atlas_asr.encoder.n_layers": n_enc,
        "stt.atlas_asr.decoder.n_layers": n_dec,
        "stt.atlas_asr.n_heads": d_model // 64,
        "stt.atlas_asr.head_dim": 64,
        "stt.atlas_asr.d_ff": d_model * 4,
        "stt.atlas_asr.conv_channels": 256,
        "stt.atlas_asr.conv_kernel": 9,
        "stt.atlas_asr.max_tokens": 256,
        "stt.frontend.num_mels": 80,
        "stt.frontend.sample_rate": 16000,
        "stt.frontend.n_fft": 400,
        "stt.frontend.win_length": 400,
        "stt.frontend.hop_length": 160,
    }
    for key, value in hp.items():
        writer.add_uint32(key, value)
    for key, value in {
        "stt.frontend.type": "slaney_log_mel",
        "stt.frontend.window": "hann_periodic",
        "stt.frontend.normalize": "atlas_cmvn",
        "stt.frontend.pad_mode": "reflect",
        "stt.frontend.mel_norm": "slaney",
    }.items():
        writer.add_string(key, value)
    writer.add_bool("stt.frontend.center", True)
    writer.add_float32("stt.frontend.log_clamp_min", 1e-6)
    writer.add_float32("stt.atlas_asr.rms_norm_eps", 1e-6)
    writer.add_float32("stt.atlas_asr.cmvn_eps", 1e-5)
    writer.add_float32("stt.atlas_asr.rope_theta", 10000.0)
    for key, value in {"blank": 0, "bos": 1, "eos": 2, "lang_auto": 3,
                       "lang_en": 4, "lang_zh": 5, "pad": 6}.items():
        writer.add_uint32(f"stt.atlas_asr.special.{key}", value)
    writer.add_string("tokenizer.ggml.model", "bpe")
    writer.add_string("tokenizer.ggml.pre", "metaspace_cjk")
    writer.add_bool("tokenizer.ggml.byte_fallback", True)
    writer.add_array("tokenizer.ggml.tokens", tok["tokens"])
    writer.add_array("tokenizer.ggml.token_type", tok["types"])
    writer.add_array("tokenizer.ggml.merges", tok["merges"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 2)
    writer.add_uint32("tokenizer.ggml.blank_token_id", 0)
    writer.add_uint32("tokenizer.ggml.padding_token_id", 6)

    # Bake the exact analytical buffers used by the PyTorch frontend.
    fb = model.frontend.mel_fb.float().numpy().T.copy()  # [80, 201]
    window = model.frontend.window.float().numpy()
    writer.add_tensor("frontend.mel_filterbank", np.ascontiguousarray(fb),
                      raw_dtype=GGMLQuantizationType.F32)
    writer.add_tensor("frontend.window", np.ascontiguousarray(window),
                      raw_dtype=GGMLQuantizationType.F32)
    for name in sorted(exported):
        add_tensor(writer, name, exported[name], quant)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    digest = hashlib.sha256()
    with args.out_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    receipt = {
        "path": str(args.out_path.resolve()), "size": args.out_path.stat().st_size,
        "sha256": digest.hexdigest(), "quant": args.quant,
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "tokenizer": str(args.tokenizer.resolve()), "tensors": len(exported) + 2,
    }
    receipt_path = args.out_path.with_suffix(args.out_path.suffix + ".receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
