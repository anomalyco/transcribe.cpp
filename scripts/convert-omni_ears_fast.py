#!/usr/bin/env python3
"""Convert Omni-Ears Fast (`OmniEarsFastCausal`) safetensors + HF ByteLevel BPE JSON to GGUF v3.

Supports:
  - Stage-1 checkpoints (`tdt_ctx_mode="none"`)
  - Stage-2 checkpoints (`tdt_ctx_mode="linear_repeat"` or `"pair_unpack"`)
  - Full-scale 603.5M and tiny synthetic parity checkpoints
  - Direct F32 / F16 / Q8_0 output (or feed F32 into `transcribe-quantize` for Q8_0 / Q6_K / Q5_K_M / Q4_K_M!)
  - Automatically strips training-only `director_proj.*`, `vad_head.*`, and `word_boundary_head.*`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import gguf
import numpy as np
import torch
from gguf import GGMLQuantizationType, LlamaFileType
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib.gguf_common import (  # noqa: E402
    TOKEN_TYPE_CONTROL,
    TOKEN_TYPE_NORMAL,
    TOKEN_TYPE_UNKNOWN,
    add_general_identity,
    gguf_writer,
)


def slaney_mel_fb(sr: int = 16000, n_fft: int = 512, n_mels: int = 128) -> np.ndarray:
    """Bit-exact replica of `omniears_v3_arch._slaney_mel_fb`, returned transposed as [n_mels, n_bins] F32."""
    n_freqs = n_fft // 2 + 1
    fmin = 0.0
    fmax = float(sr) / 2.0

    def hz_to_mel(hz: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, hz / f_sp)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        return np.where(mel >= min_log_mel, min_log_hz * np.exp(logstep * (mel - min_log_mel)), f_sp * mel)

    all_freqs = np.linspace(0.0, fmax, n_freqs, dtype=np.float64)
    m_min = float(hz_to_mel(np.array([fmin]))[0])
    m_max = float(hz_to_mel(np.array([fmax]))[0])
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = mel_to_hz(m_pts)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for m in range(n_mels):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        lower = (all_freqs - fl) / max(fc - fl, 1e-12)
        upper = (fr - all_freqs) / max(fr - fc, 1e-12)
        enorm = 2.0 / max(fr - fl, 1e-12)
        fb[:, m] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return fb.T.astype(np.float32)  # [n_mels, n_freqs]


def extract_tokenizer(tok_path: Path, vocab_size: int) -> dict:
    data = json.loads(tok_path.read_text(encoding="utf-8"))
    model = data["model"]
    tok_by_id: dict[int, tuple[str, bool]] = {int(i): (s, False) for s, i in model["vocab"].items()}
    for item in data.get("added_tokens", []):
        tok_by_id[int(item["id"])] = (item["content"], bool(item.get("special", False)))
    if len(tok_by_id) != vocab_size:
        raise ValueError(f"tokenizer size {len(tok_by_id)} != checkpoint vocab_size {vocab_size}")
    tokens, types = [], []
    blank_id, bos_id, eos_id, unk_id = 0, 1, 2, -1
    for i in range(vocab_size):
        piece, special = tok_by_id[i]
        tokens.append(piece)
        if piece == "<|blank|>":
            blank_id = i
        elif piece == "<|bos|>":
            bos_id = i
        elif piece == "<|eos|>":
            eos_id = i
        elif piece == "<|unk|>":
            unk_id = i
        if special:
            types.append(TOKEN_TYPE_UNKNOWN if piece == "<|unk|>" else TOKEN_TYPE_CONTROL)
        else:
            types.append(TOKEN_TYPE_NORMAL)
    # Count ONLY the contiguous leading special-token prefix (tail specials like <|pt|>/<|hi|> at 32768+
    # are tagged TOKEN_TYPE_CONTROL in tokenizer.ggml.token_type and stripped/masked per-token, so they
    # must NOT push n_special past normal vocab IDs 0..32767!).
    lead_spec = 0
    while lead_spec < vocab_size and types[lead_spec] != TOKEN_TYPE_NORMAL:
        lead_spec += 1
    merges = [" ".join(pair) if isinstance(pair, list) else pair for pair in model.get("merges", [])]
    return {
        "tokens": tokens,
        "types": types,
        "merges": merges,
        "blank_id": blank_id,
        "bos_id": bos_id,
        "eos_id": eos_id,
        "unk_id": unk_id,
        "n_special": lead_spec if lead_spec > 0 else 23,
    }


def target_dtype(name: str, quant: GGMLQuantizationType) -> GGMLQuantizationType:
    if (
        name.startswith("frontend.")
        or name.endswith(".bias")
        or name == "self_cond_scale"
        or name.endswith("norm.weight")
        or ".norm_" in name
        or name.endswith("_norm.weight")
        or name == "ctc_40ms_fuse.1.weight"
    ):
        return GGMLQuantizationType.F32
    if name in {"sub.conv1.weight", "sub.dw2.weight", "sub.pw2.weight", "down80.conv.weight"} or name.endswith(".conv_dw.weight"):
        return GGMLQuantizationType.F32 if quant == GGMLQuantizationType.F32 else GGMLQuantizationType.F16
    return quant


def add_tensor(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, quant: GGMLQuantizationType) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    typ = target_dtype(name, quant)
    if typ == GGMLQuantizationType.F32:
        writer.add_tensor(name, arr, raw_shape=arr.shape, raw_dtype=typ)
    elif typ == GGMLQuantizationType.F16:
        enc = arr.astype(np.float16)
        writer.add_tensor(name, enc, raw_shape=enc.shape, raw_dtype=typ)
    elif typ == GGMLQuantizationType.Q8_0:
        if arr.shape[-1] % 32 != 0:
            enc = arr.astype(np.float16)
            writer.add_tensor(name, enc, raw_shape=enc.shape, raw_dtype=GGMLQuantizationType.F16)
        else:
            enc = gguf.quants.quantize(arr, typ)
            writer.add_tensor(name, enc, raw_shape=enc.shape, raw_dtype=typ)
    else:
        raise ValueError(f"Direct converter supports f32/f16/q8_0; use transcribe-quantize for {typ}")


def convert_state_dict(
    sd: dict[str, torch.Tensor],
    tok_path: Path,
    out_path: Path,
    *,
    quant_str: str = "f32",
    n_offline_layers: int = 4,
    left_context_80ms: int = 128,
    stft_left_pad: int = 200,
    act_cap: float = 32.0,
    tdt_durations: tuple[int, ...] = (0, 1, 2, 3, 4, 8),
    decode_head: str = "tdt",
    variant: str = "v1",
    rescorer_n_heads: int = 12,
    rescorer_n_kv_heads: int | None = None,
    rescorer_alpha: float = 0.5,
    rescorer_len_penalty: float = 0.6,
    languages: list[str] | None = None,
) -> None:
    quant = GGMLQuantizationType[quant_str.upper()]
    file_type_map = {
        GGMLQuantizationType.F32: LlamaFileType.ALL_F32,
        GGMLQuantizationType.F16: LlamaFileType.MOSTLY_F16,
        GGMLQuantizationType.Q8_0: LlamaFileType.MOSTLY_Q8_0,
    }

    # Infer exact architecture dims from state_dict
    vocab_size, d_model = sd["encoder.ctc_head.weight"].shape
    conv_channels = int(sd["encoder.subsampling.conv1.weight"].shape[0])
    f_out = int(sd["encoder.subsampling.out_proj.weight"].shape[1]) // conv_channels
    n_mels = f_out * 4
    n_conf = len({int(k.split(".")[2]) for k in sd if k.startswith("encoder.conformer_layers.")})
    n_tx = len({int(k.split(".")[2]) for k in sd if k.startswith("encoder.transformer_layers.")})
    head_dim = int(sd["encoder.conformer_layers.0.q_norm.weight"].shape[0])
    has_fused_qkv = "encoder.conformer_layers.0.qkv.weight" in sd
    if has_fused_qkv:
        n_heads = d_model // head_dim
        n_kv_heads = n_heads
    else:
        n_heads = int(sd["encoder.conformer_layers.0.q_proj.weight"].shape[0]) // head_dim
        n_kv_heads = int(sd["encoder.conformer_layers.0.kv_proj.weight"].shape[0]) // (2 * head_dim)
    d_ff = int(sd["encoder.conformer_layers.0.ff1.w1.weight"].shape[0])
    conv_kernel = int(sd["encoder.conformer_layers.0.conv_dw.weight"].shape[-1])
    use_40ms_ctc = "encoder.ctc_40ms_fuse.0.weight" in sd
    tie_self_cond = "encoder.self_cond_scale" in sd
    tdt_on_40ms = "encoder.tdt_40ms_norm.weight" in sd

    tdt_ctx_mode = "none"
    if "encoder.tdt_40ms_ctx_proj.weight" in sd:
        ctx_out = int(sd["encoder.tdt_40ms_ctx_proj.weight"].shape[0])
        tdt_ctx_mode = "pair_unpack" if ctx_out == 2 * d_model else "linear_repeat"

    tdt_pred_dim = int(sd["tdt_head.pred_emb.weight"].shape[1])
    tdt_joint_dim = int(sd["tdt_head.enc_proj.weight"].shape[0])
    tdt_n_layers = sum(1 for k in sd if k.startswith("tdt_head.pred_rnn.weight_ih_l"))
    tdt_vocab_size = int(sd["tdt_head.out_tok.weight"].shape[0])
    if int(sd["tdt_head.pred_emb.weight"].shape[0]) != tdt_vocab_size:
        raise ValueError("tdt_head.pred_emb/out_tok vocabulary mismatch")

    rescorer_n_layers = len({int(k.split(".")[2]) for k in sd if k.startswith("rescorer.layers.")})
    rescorer_d_model = int(sd["rescorer.tok_emb.weight"].shape[1]) if "rescorer.tok_emb.weight" in sd else 768
    rescorer_vocab_size = int(sd["rescorer.tok_emb.weight"].shape[0]) if "rescorer.tok_emb.weight" in sd else tdt_vocab_size
    rescorer_d_ff = int(sd["rescorer.layers.0.ff.w1.weight"].shape[0]) if rescorer_n_layers else 2048
    rescorer_n_kv_heads = 4 if rescorer_n_kv_heads is None else rescorer_n_kv_heads

    tok_info = extract_tokenizer(tok_path, vocab_size)
    tok_set = set(tok_info["tokens"])
    if languages is not None:
        resolved_langs = languages
    elif tdt_vocab_size <= 8192 or "en4k" in variant.lower():
        resolved_langs = ["en"]
    else:
        resolved_langs = ["en", "zh", "de", "fr", "es", "ja", "ko"]
        for tag, code in (("<|pt|>", "pt"), ("<|hi|>", "hi")):
            if tag in tok_set and code not in resolved_langs:
                resolved_langs.append(code)

    w = gguf_writer(str(out_path), arch="omni_ears_fast")
    if True:
        add_general_identity(
            w,
            name="Hex ASR",
            basename="hex-asr",
            version=variant,
            size_label=f"{sum(v.numel() for k, v in sd.items() if not k.startswith('encoder.director_proj.')) / 1e9:.2f}B",
            file_type=file_type_map[quant],
            languages=resolved_langs,
            author="Anomaly",
            organization="anomalyco",
            description="Clean-room 80ms causal streaming Omni-Ears Fast (25Hz TDT + 40ms CTC).",
        )
        w.add_string("stt.variant", variant)
        w.add_bool("stt.capability.translate", False)
        w.add_bool("stt.capability.lang_detect", False)
        w.add_bool("stt.capability.streaming", True)

        # Tokenizer (HF ByteLevel BPE == GGUF gpt2)
        w.add_string("tokenizer.ggml.model", "gpt2")
        w.add_string("tokenizer.ggml.pre", "qwen2")
        w.add_array("tokenizer.ggml.tokens", tok_info["tokens"])
        w.add_array("tokenizer.ggml.token_type", [int(x) for x in tok_info["types"]])
        if tok_info["merges"]:
            w.add_array("tokenizer.ggml.merges", tok_info["merges"])
        w.add_uint32("tokenizer.ggml.blank_token_id", tok_info["blank_id"])
        w.add_uint32("tokenizer.ggml.bos_token_id", tok_info["bos_id"])
        w.add_uint32("tokenizer.ggml.eos_token_id", tok_info["eos_id"])
        if tok_info["unk_id"] >= 0:
            w.add_uint32("tokenizer.ggml.unknown_token_id", tok_info["unk_id"])

        # Architecture HParams
        w.add_uint32("stt.omni_ears_fast.vocab_size", vocab_size)
        w.add_uint32("stt.omni_ears_fast.d_model", d_model)
        w.add_uint32("stt.omni_ears_fast.n_heads", n_heads)
        w.add_uint32("stt.omni_ears_fast.n_kv_heads", n_kv_heads)
        w.add_uint32("stt.omni_ears_fast.d_ff", d_ff)
        w.add_float32("stt.omni_ears_fast.act_cap", float(act_cap))
        w.add_uint32("stt.omni_ears_fast.conv_channels", conv_channels)
        w.add_uint32("stt.omni_ears_fast.conv_kernel", conv_kernel)
        w.add_uint32("stt.omni_ears_fast.n_conformer_layers", n_conf)
        w.add_uint32("stt.omni_ears_fast.n_transformer_layers", n_tx)
        w.add_uint32("stt.omni_ears_fast.n_offline_layers", n_offline_layers)
        w.add_uint32("stt.omni_ears_fast.left_context_80ms", left_context_80ms)
        w.add_float32("stt.omni_ears_fast.rms_norm_eps", 1e-6)
        w.add_float32("stt.omni_ears_fast.rope_theta", 10000.0)
        w.add_bool("stt.omni_ears_fast.use_40ms_ctc", use_40ms_ctc)
        w.add_bool("stt.omni_ears_fast.tie_self_cond_proj", tie_self_cond)
        w.add_bool("stt.omni_ears_fast.tdt_on_40ms", tdt_on_40ms)
        w.add_string("stt.omni_ears_fast.tdt_ctx_mode", tdt_ctx_mode)
        w.add_string("stt.omni_ears_fast.decode_head", decode_head)

        w.add_uint32("stt.frontend.num_mels", n_mels)
        w.add_uint32("stt.frontend.sample_rate", 16000)
        w.add_uint32("stt.frontend.n_fft", 512)
        w.add_uint32("stt.frontend.win_length", 400)
        w.add_uint32("stt.frontend.hop_length", 160)
        w.add_uint32("stt.frontend.stft_left_pad", stft_left_pad)

        w.add_uint32("stt.omni_ears_fast.tdt.pred_dim", tdt_pred_dim)
        w.add_uint32("stt.omni_ears_fast.tdt.joint_dim", tdt_joint_dim)
        w.add_uint32("stt.omni_ears_fast.tdt.n_layers", tdt_n_layers)
        w.add_uint32("stt.omni_ears_fast.tdt_vocab_size", tdt_vocab_size)
        w.add_uint32("stt.omni_ears_fast.tdt_n_special", tok_info["n_special"])
        w.add_array("stt.omni_ears_fast.tdt.durations", [int(x) for x in tdt_durations])
        w.add_int32("stt.omni_ears_fast.special.blank", tok_info["blank_id"])
        w.add_int32("stt.omni_ears_fast.special.bos", tok_info["bos_id"])
        w.add_int32("stt.omni_ears_fast.special.eos", tok_info["eos_id"])
        w.add_int32("stt.omni_ears_fast.special.n_special", tok_info["n_special"])
        if rescorer_n_layers:
            w.add_uint32("stt.omni_ears_fast.rescorer_n_layers", rescorer_n_layers)
            w.add_uint32("stt.omni_ears_fast.rescorer_d_model", rescorer_d_model)
            w.add_uint32("stt.omni_ears_fast.rescorer_n_heads", rescorer_n_heads)
            w.add_uint32("stt.omni_ears_fast.rescorer_n_kv_heads", rescorer_n_kv_heads)
            w.add_uint32("stt.omni_ears_fast.rescorer_d_ff", rescorer_d_ff)
            w.add_uint32("stt.omni_ears_fast.rescorer_vocab_size", rescorer_vocab_size)
            w.add_float32("stt.omni_ears_fast.rescorer_alpha", float(rescorer_alpha))
            w.add_float32("stt.omni_ears_fast.rescorer_len_penalty", float(rescorer_len_penalty))

        # Frontend tables (bit-exact with PyTorch CausalLogMelEMA128Frontend)
        add_tensor(w, "frontend.window", torch.hann_window(400).numpy(), quant)
        add_tensor(w, "frontend.mel_filterbank", slaney_mel_fb(16000, 512, n_mels), quant)

        def get_np(key: str) -> np.ndarray:
            return sd[key].detach().cpu().float().contiguous().numpy()

        # Subsampling
        for src, dst in [
            ("encoder.subsampling.conv1.weight", "sub.conv1.weight"),
            ("encoder.subsampling.conv1.bias", "sub.conv1.bias"),
            ("encoder.subsampling.dw2.weight", "sub.dw2.weight"),
            ("encoder.subsampling.dw2.bias", "sub.dw2.bias"),
            ("encoder.subsampling.pw2.weight", "sub.pw2.weight"),
            ("encoder.subsampling.pw2.bias", "sub.pw2.bias"),
            ("encoder.subsampling.out_proj.weight", "sub.out_proj.weight"),
            ("encoder.subsampling.norm.weight", "sub.norm.weight"),
        ]:
            add_tensor(w, dst, get_np(src), quant)

        # Conformer layers (auto-splits Pro v2 fused qkv.weight -> q_proj.weight + kv_proj.weight!)
        for i in range(n_conf):
            sp = f"encoder.conformer_layers.{i}"
            dp = f"conf.{i}"
            for sfx in [
                "norm_ff1.weight", "ff1.w1.weight", "ff1.w3.weight", "ff1.w2.weight",
                "norm_attn.weight", "q_norm.weight", "k_norm.weight", "wo.weight",
                "norm_conv.weight", "conv_pw1.weight", "conv_dw.weight", "conv_dw.bias", "conv_norm.weight", "conv_pw2.weight",
                "norm_ff2.weight", "ff2.w1.weight", "ff2.w3.weight", "ff2.w2.weight",
            ]:
                add_tensor(w, f"{dp}.{sfx}", get_np(f"{sp}.{sfx}"), quant)
            if f"{sp}.qkv.weight" in sd:
                qkv_np = get_np(f"{sp}.qkv.weight")
                add_tensor(w, f"{dp}.q_proj.weight", qkv_np[:d_model], quant)
                add_tensor(w, f"{dp}.kv_proj.weight", qkv_np[d_model:], quant)
            else:
                add_tensor(w, f"{dp}.q_proj.weight", get_np(f"{sp}.q_proj.weight"), quant)
                add_tensor(w, f"{dp}.kv_proj.weight", get_np(f"{sp}.kv_proj.weight"), quant)

        # Downsampler 40ms -> 80ms
        for src, dst in [
            ("encoder.down_80ms_conv.weight", "down80.conv.weight"),
            ("encoder.down_80ms_conv.bias", "down80.conv.bias"),
            ("encoder.down_80ms_pair.norm.weight", "down80.pair.norm.weight"),
            ("encoder.down_80ms_pair.fc1.weight", "down80.pair.fc1.weight"),
            ("encoder.down_80ms_pair.fc2.weight", "down80.pair.fc2.weight"),
            ("encoder.down_80ms_norm.weight", "down80.norm.weight"),
        ]:
            add_tensor(w, dst, get_np(src), quant)

        # Transformer layers (auto-splits Pro v2 fused qkv.weight -> q_proj.weight + kv_proj.weight!)
        for i in range(n_tx):
            sp = f"encoder.transformer_layers.{i}"
            dp = f"tx.{i}"
            for sfx in [
                "norm_attn.weight", "q_norm.weight", "k_norm.weight", "wo.weight",
                "norm_ff.weight", "ff.w1.weight", "ff.w3.weight", "ff.w2.weight",
            ]:
                add_tensor(w, f"{dp}.{sfx}", get_np(f"{sp}.{sfx}"), quant)
            if f"{sp}.qkv.weight" in sd:
                qkv_np = get_np(f"{sp}.qkv.weight")
                add_tensor(w, f"{dp}.q_proj.weight", qkv_np[:d_model], quant)
                add_tensor(w, f"{dp}.kv_proj.weight", qkv_np[d_model:], quant)
            else:
                add_tensor(w, f"{dp}.q_proj.weight", get_np(f"{sp}.q_proj.weight"), quant)
                add_tensor(w, f"{dp}.kv_proj.weight", get_np(f"{sp}.kv_proj.weight"), quant)

        # Final norm, CTC, self-cond, lifter, TDT 40ms norm/ctx
        add_tensor(w, "final_norm.weight", get_np("encoder.final_norm.weight"), quant)
        add_tensor(w, "ctc_head.weight", get_np("encoder.ctc_head.weight"), quant)
        add_tensor(w, "ctc_head.bias", get_np("encoder.ctc_head.bias"), quant)
        if tie_self_cond:
            add_tensor(w, "self_cond_scale", get_np("encoder.self_cond_scale").reshape(1), quant)
        else:
            add_tensor(w, "self_cond_proj.weight", get_np("encoder.self_cond_proj.weight"), quant)
        lifter_key = "encoder.lifter.proj.weight" if "encoder.lifter.proj.weight" in sd else "encoder.lifter.fuse.weight"
        add_tensor(w, "lifter.proj.weight", get_np(lifter_key), quant)
        add_tensor(w, "lifter.norm.weight", get_np("encoder.lifter.norm.weight"), quant)
        if use_40ms_ctc:
            add_tensor(w, "ctc_40ms_fuse.0.weight", get_np("encoder.ctc_40ms_fuse.0.weight"), quant)
            add_tensor(w, "ctc_40ms_fuse.1.weight", get_np("encoder.ctc_40ms_fuse.1.weight"), quant)
        if tdt_on_40ms:
            add_tensor(w, "tdt_40ms_norm.weight", get_np("encoder.tdt_40ms_norm.weight"), quant)
        if tdt_ctx_mode != "none":
            add_tensor(w, "tdt_40ms_ctx_proj.weight", get_np("encoder.tdt_40ms_ctx_proj.weight"), quant)

        # FastTDTHead
        add_tensor(w, "tdt.pred_emb.weight", get_np("tdt_head.pred_emb.weight"), quant)
        for l in range(tdt_n_layers):
            add_tensor(w, f"tdt.lstm.{l}.wx.weight", get_np(f"tdt_head.pred_rnn.weight_ih_l{l}"), quant)
            add_tensor(w, f"tdt.lstm.{l}.wh.weight", get_np(f"tdt_head.pred_rnn.weight_hh_l{l}"), quant)
            b_sum = get_np(f"tdt_head.pred_rnn.bias_ih_l{l}") + get_np(f"tdt_head.pred_rnn.bias_hh_l{l}")
            add_tensor(w, f"tdt.lstm.{l}.bias", b_sum, quant)
        # Optional lightweight AED rescorer: names already match the GGUF contract exactly.
        for key in sorted(k for k in sd if k.startswith("rescorer.")):
            add_tensor(w, key, get_np(key), quant)

        for src, dst in [
            ("tdt_head.enc_proj.weight", "tdt.enc_proj.weight"),
            ("tdt_head.enc_proj.bias", "tdt.enc_proj.bias"),
            ("tdt_head.pred_proj.weight", "tdt.pred_proj.weight"),
            ("tdt_head.pred_proj.bias", "tdt.pred_proj.bias"),
            ("tdt_head.out_tok.weight", "tdt.out_tok.weight"),
            ("tdt_head.out_tok.bias", "tdt.out_tok.bias"),
            ("tdt_head.out_dur.weight", "tdt.out_dur.weight"),
            ("tdt_head.out_dur.bias", "tdt.out_dur.bias"),
        ]:
            add_tensor(w, dst, get_np(src), quant)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()



def convert_rescorer_state_dict(
    sd: dict[str, torch.Tensor],
    out_path: Path,
    *,
    quant_str: str = "f32",
    d_enc: int = 1280,
    n_heads: int = 12,
    n_kv_heads: int = 4,
    d_ff: int = 2048,
    alpha: float = 0.5,
    len_penalty: float = 0.6,
) -> None:
    """Export a standalone CompactAEDRescorer4L proof GGUF with the exact production tensor contract.

    Full Proof (A) checkpoints use convert_state_dict(), which writes both tdt_head.* and rescorer.*;
    this narrow entry point lets the Python/C++ parity harness test the rescorer without a multi-GB encoder.
    """
    quant = GGMLQuantizationType[quant_str.upper()]
    n_layers = len({int(k.split(".")[2]) for k in sd if k.startswith("rescorer.layers.")})
    if n_layers <= 0 or "rescorer.tok_emb.weight" not in sd or "rescorer.norm.weight" not in sd:
        raise ValueError("CompactAEDRescorer4L state_dict is incomplete")
    d_model = int(sd["rescorer.tok_emb.weight"].shape[1])
    vocab_size = int(sd["rescorer.tok_emb.weight"].shape[0])
    required = {"norm_sa", "sa_q", "sa_kv", "sa_q_norm", "sa_k_norm", "sa_wo",
                "norm_ca", "ca_q", "ca_kv", "ca_q_norm", "ca_k_norm", "ca_wo",
                "norm_ff", "ff.w1", "ff.w3", "ff.w2"}
    for layer in range(n_layers):
        missing = [f"rescorer.layers.{layer}.{name}.weight" for name in sorted(required)
                   if f"rescorer.layers.{layer}.{name}.weight" not in sd]
        if missing:
            raise ValueError(f"Missing CompactAEDRescorer4L tensors: {missing}")
    w = gguf_writer(str(out_path), arch="omni_ears_fast")
    w.add_string("general.name", "CompactAEDRescorer4L parity proof")
    for key, value in {
        "rescorer_n_layers": n_layers,
        "rescorer_d_model": d_model,
        "rescorer_n_heads": n_heads,
        "rescorer_n_kv_heads": n_kv_heads,
        "rescorer_d_ff": d_ff,
        "rescorer_vocab_size": vocab_size,
        # Standalone proof loaders use the same hparam struct; d_model is the native encoder width.
        "d_model": d_enc,
    }.items():
        w.add_uint32(f"stt.omni_ears_fast.{key}", value)
    w.add_float32("stt.omni_ears_fast.rescorer_alpha", float(alpha))
    w.add_float32("stt.omni_ears_fast.rescorer_len_penalty", float(len_penalty))
    for key in sorted(k for k in sd if k.startswith("rescorer.")):
        add_tensor(w, key, sd[key].detach().cpu().float().contiguous().numpy(), quant)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Omni-Ears Fast safetensors to GGUF v3")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("tokenizer", type=Path)
    ap.add_argument("out_path", type=Path)
    ap.add_argument("--quant", choices=["f32", "f16", "q8_0"], default="f32")
    ap.add_argument("--n-offline-layers", type=int, default=4)
    ap.add_argument("--left-context-80ms", type=int, default=128)
    ap.add_argument("--stft-left-pad", type=int, default=200)
    ap.add_argument("--decode-head", choices=["tdt", "ctc"], default="tdt")
    ap.add_argument("--variant", default="v1")
    ap.add_argument("--rescorer-n-heads", type=int, default=12)
    ap.add_argument("--rescorer-n-kv-heads", type=int, default=4)
    ap.add_argument("--rescorer-alpha", type=float, default=0.5)
    ap.add_argument("--rescorer-len-penalty", type=float, default=0.6)
    ap.add_argument("--languages", type=str, default=None, help="Comma-separated language list (default: ['en'] for 4K EN, else 7-lang)")
    args = ap.parse_args()

    sd = load_file(str(args.checkpoint), device="cpu")
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    convert_state_dict(
        sd,
        args.tokenizer,
        args.out_path,
        quant_str=args.quant,
        n_offline_layers=args.n_offline_layers,
        left_context_80ms=args.left_context_80ms,
        stft_left_pad=args.stft_left_pad,
        decode_head=args.decode_head,
        variant=args.variant,
        rescorer_n_heads=args.rescorer_n_heads,
        rescorer_n_kv_heads=args.rescorer_n_kv_heads,
        rescorer_alpha=args.rescorer_alpha,
        rescorer_len_penalty=args.rescorer_len_penalty,
        languages=[x.strip() for x in args.languages.split(",") if x.strip()] if args.languages else None,
    )
    print(f"Wrote {args.out_path} ({args.out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()