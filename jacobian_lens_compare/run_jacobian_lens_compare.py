"""Compare the public Jacobian lens with this project's logit lens and ultimate attention lens.

One generated continuation is read in the selected ways:

- ``library_jacobian``: the fitted Jacobian lens (``compute_slice``). The
  interactive flag writes ``library_j_lens.html``. By default that page keeps
  every token, including emoji and punctuation. ``--no-show_all_tokens``
  restricts it to letter-or-digit tokens. There is no static table.
- ``library_logit``: the library logit-lens baseline (Jacobian transport
  disabled). The interactive flag writes ``library_logit_lens.html``, with the
  same token filter as ``library_jacobian``. The static table is always the
  unmasked logit lens at the last prompt token.
- ``logit``: the residual logit lens from ``logit_lens_improved``. Row 0 is the
  embedding. The last row is ``hidden_states[-1]``, which already includes the
  final RMSNorm, so that row is not normalized again.
- ``attn_gain``: ultimate attention-OV lens with gain. Each earlier residual row
  averages the plain lens with every later 100% attention read of the residual
  plus that attention output.
- ``attn_nogain``: the same ultimate average, but each attention read is the
  attention output alone.
- ``attn_aggr_gain``: ultimate attention-OV lens with gain and aggregation.
  Each earlier residual row adds every later attention output onto the source
  residual, then applies one final-norm logit lens.
- ``attn_aggr_nogain``: the same sum of later attention outputs, without the
  source residual, then one final-norm logit lens.
- ``attn_aggr_rms``: that no-gain sum plus the residual divided by its RMS,
  with no learned gain, then one final-norm logit lens. The last row is only
  that unit-RMS residual.
- ``attn_aggr_ov``: aggregate gain whose attention addends skip RMSNorm.
  Each row is the residual plus ``W_O W_V`` of that residual through every
  later block. The last row is the residual alone.
- ``attn_aggr_ov_frob``: the same residual plus each later ``W_O W_V`` of that
  residual, with that matrix divided by its Frobenius norm and with no bias.
  The last row is the residual alone.
- ``attn_aggr_ov_frob_l2``: the same Frobenius-normalized addends, but the
  residual addend is ``x / ||x||_2``. A zero residual stays zero. The OV
  addends still multiply the original residual. The last row is that unit
  residual alone.
- ``attn_aggr_ov_frob_l2_rms``: the residual addend is ``x / ||x||_2``. Each
  later addend is the Frobenius-normalized ``W_O W_V`` applied to ``x / rms(x)``,
  with no learned gain and no bias. A zero residual stays zero. The last row is
  that unit residual alone.

The last residual row has no later block. The average lenses reduce to the plain
lens there. Aggregate gain is the residual alone. Aggregate no-gain uses the
plain residual too, because an empty attention sum cannot be normalized.
Aggregate RMS does not need that fallback. The unit-L2 Frobenius lenses are the
unit residual alone. The library's layer 0 is the first block output, not the
embedding.

``--chat_template`` (default) wraps the prompt when the tokenizer has a chat
template. ``--no-chat_template`` tokenizes the raw prompt. ``--enable_thinking``
(default) is passed only when that template is applied. ``--no-enable_thinking``
asks Qwen-style templates to close an empty think block before the answer.
``--no-generate`` keeps that tokenized prompt and runs the lenses on it,
without sampling any tokens after the prompt. A failed lens is listed in
``lens_errors`` in ``config.json``, and the other selected lenses still run.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import traceback
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jlens
from jlens.vis import SliceData, build_page, compute_slice

from attn_logit_lens.run_attn_logit_lens import (
    AttnOVBlock,
    apply_attn_ov,
    logit_lens_topk,
)
from logit_lens_improved.run_logit_lens_improved import (
    _disable_table_mathtext,
    _format_token_decoded,
    _get_run_base_dir,
    _probs_from_hidden,
)

LENS_REPO = "neuronpedia/jacobian-lens"
LENS_REVISION = "qwen-n1000"
LENS_CHOICES = (
    "library_jacobian",
    "library_logit",
    "logit",
    "attn_gain",
    "attn_nogain",
    "attn_aggr_gain",
    "attn_aggr_nogain",
    "attn_aggr_rms",
    "attn_aggr_ov",
    "attn_aggr_ov_frob",
    "attn_aggr_ov_frob_l2",
    "attn_aggr_ov_frob_l2_rms",
)
# name -> (gain, aggregate, unit_rms, raw_ov, ov_frob, residual_l2, ov_rms).
# Aggregate sums attention outputs before one lens.
# unit_rms adds x / rms(x), with no learned gain, to that sum.
# raw_ov skips the block RMSNorms, so each addend is W_O W_V x.
# ov_frob divides the bias-free map by its Frobenius norm.
# residual_l2 replaces the residual addend with x / ||x||_2.
# ov_rms feeds x / rms(x), with no learned gain, into that Frobenius map.
_AttnSpec = tuple[bool, bool, bool, bool, bool, bool, bool]
_OV_FROB_CHUNK = 256
ATTN_LENSES: dict[str, _AttnSpec] = {
    "attn_gain": (True, False, False, False, False, False, False),
    "attn_nogain": (False, False, False, False, False, False, False),
    "attn_aggr_gain": (True, True, False, False, False, False, False),
    "attn_aggr_nogain": (False, True, False, False, False, False, False),
    "attn_aggr_rms": (False, True, True, False, False, False, False),
    "attn_aggr_ov": (True, True, False, True, False, False, False),
    "attn_aggr_ov_frob": (True, True, False, True, True, False, False),
    "attn_aggr_ov_frob_l2": (True, True, False, True, True, True, False),
    "attn_aggr_ov_frob_l2_rms": (True, True, False, True, True, True, True),
}
_HF_MODEL_NAME = re.compile(r'^hf_model_name:\s*"([^"]+)"\s*$', re.MULTILINE)


class _IdentityTransportLens:
    """Same fitted layers as a Jacobian lens, with transport left as the identity.

    ``compute_slice`` has no logit-lens switch. It calls ``transport`` whenever
    the layer is in ``jacobians``, so keeping those keys and returning the
    residual unchanged is the library logit lens.
    """

    def __init__(self, lens) -> None:
        self.jacobians = lens.jacobians
        self.source_layers = lens.source_layers

    def transport(self, residual: torch.Tensor, layer: int) -> torch.Tensor:
        del layer
        return residual


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, required=True, help="Hugging Face model id.")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt text.")
    parser.add_argument(
        "--chat_template",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Wrap the prompt with the tokenizer chat template when one exists "
            "(default: on). --no-chat_template tokenizes the raw prompt."
        ),
    )
    parser.add_argument(
        "--enable_thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Pass enable_thinking to the chat template (default: on). "
            "--no-enable_thinking asks Qwen-style templates to close an empty "
            "think block before the answer. Ignored when the chat template is off."
        ),
    )
    parser.add_argument(
        "--lenses",
        nargs="+",
        required=True,
        choices=LENS_CHOICES,
        help=f"Up to {len(LENS_CHOICES)} of: {', '.join(LENS_CHOICES)}.",
    )
    parser.add_argument(
        "--interactive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write an interactive HTML page for each selected lens (default: on).",
    )
    parser.add_argument(
        "--show_all_tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "On the library interactive pages, keep emoji, punctuation, and other "
            "non-letter tokens in the displayed top-k (default: on). "
            "--no-show_all_tokens restricts that list to letter-or-digit tokens."
        ),
    )
    parser.add_argument(
        "--generate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Sample a continuation after the prompt (default: on). "
            "--no-generate runs the lenses on the tokenized prompt alone."
        ),
    )
    parser.add_argument("--max_new_tokens", type=int, default=50)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR / "results"),
        help="Parent directory. A new numbered run folder is created inside it.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not args.lenses:
        raise ValueError("Pass at least one --lenses value.")
    if len(args.lenses) > len(LENS_CHOICES):
        raise ValueError(
            f"--lenses accepts at most {len(LENS_CHOICES)} values, got {args.lenses}."
        )
    if len(set(args.lenses)) != len(args.lenses):
        raise ValueError(f"--lenses values must be unique, got {args.lenses}.")
    if args.generate and args.max_new_tokens < 1:
        raise ValueError("--max_new_tokens must be >= 1.")
    if args.top_k < 1:
        raise ValueError("--top_k must be >= 1.")


def _resolve_lens_file(model_name: str) -> str:
    """Return the Hub path of the fitted lens for ``model_name``."""
    files = HfApi().list_repo_files(LENS_REPO, revision=LENS_REVISION)
    configs = [path for path in files if path.endswith("config.yaml") and "/jlens/" in path]
    found: dict[str, str] = {}
    for config_path in configs:
        local = hf_hub_download(LENS_REPO, config_path, revision=LENS_REVISION)
        match = _HF_MODEL_NAME.search(Path(local).read_text(encoding="utf-8"))
        if match is None:
            continue
        parent = str(Path(config_path).parent).replace("\\", "/")
        pts = [
            path
            for path in files
            if path.endswith(".pt") and str(Path(path).parent).replace("\\", "/") == parent
        ]
        pts.sort(key=lambda path: (0 if "jacobian_lens" in Path(path).name else 1, path))
        if not pts:
            continue
        found[match.group(1)] = pts[0]
    filename = found.get(model_name)
    if filename is None:
        known = "\n".join(f"  {name}" for name in sorted(found))
        raise ValueError(
            f"{model_name!r} has no fitted lens in {LENS_REPO}@{LENS_REVISION}.\n"
            f"Available models:\n{known}"
        )
    return filename


def _input_ids_from_prompt(
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    use_chat_template: bool,
    enable_thinking: bool,
) -> torch.Tensor:
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            return_tensors="pt",
        )
        if hasattr(encoded, "input_ids"):
            input_ids = encoded["input_ids"]
        elif isinstance(encoded, dict):
            input_ids = encoded["input_ids"]
        else:
            input_ids = encoded
    else:
        if use_chat_template:
            print("Tokenizer has no chat template; tokenizing the raw prompt.")
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Expected a single prompt batch, got shape {tuple(input_ids.shape)}.")
    return input_ids.to(device)


def _load_hf_model(model_name: str, device: torch.device):
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, token=token
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {"trust_remote_code": True, "torch_dtype": torch.bfloat16, "token": token}
    if device.type == "cuda":
        kwargs["device_map"] = str(device)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    return tokenizer, model


def _generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
    *,
    use_chat_template: bool,
    enable_thinking: bool,
    generate: bool,
):
    input_ids = _input_ids_from_prompt(
        tokenizer,
        prompt,
        device,
        use_chat_template=use_chat_template,
        enable_thinking=enable_thinking,
    )
    prompt_ids = input_ids[0].detach().to("cpu")
    prompt_len = int(prompt_ids.shape[0])
    if not generate:
        return prompt_ids, prompt_ids, prompt_len
    with torch.no_grad():
        sequences = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    full_ids = sequences[0].detach().to("cpu")
    if int(full_ids.shape[0]) < prompt_len:
        raise RuntimeError(
            f"Generation is shorter than the prompt ({full_ids.shape[0]} < {prompt_len})."
        )
    return prompt_ids, full_ids, prompt_len


def _stack_hidden_states(hidden_states) -> np.ndarray:
    if not hidden_states:
        raise RuntimeError("Model forward returned no hidden states.")
    rows = []
    for layer in hidden_states:
        tensor = layer[0] if isinstance(layer, (tuple, list)) else layer
        if tensor.ndim == 3:
            tensor = tensor[0]
        if tensor.ndim != 2:
            raise RuntimeError(f"Hidden state rank {tensor.ndim}, expected [seq, hidden] or [1, seq, hidden].")
        rows.append(tensor.detach().float().cpu().numpy())
    stacked = np.stack(rows, axis=0).astype(np.float32, copy=False)
    return stacked


def _text_config(model):
    if hasattr(model.config, "get_text_config"):
        return model.config.get_text_config()
    return model.config


def _gemma_offset_norm(module: torch.nn.Module) -> bool:
    return "gemma" in type(module).__name__.lower()


def _norm_gamma(module: torch.nn.Module, device: torch.device) -> torch.Tensor:
    weight = module.weight.detach().float()
    if _gemma_offset_norm(module):
        weight = 1.0 + weight
    return weight.to(device=device, dtype=torch.float32)


def _norm_eps(module: torch.nn.Module) -> float:
    eps = getattr(module, "variance_epsilon", None)
    if eps is None:
        eps = getattr(module, "eps", 1e-6)
    return float(eps)


def _linear_weight(linear: torch.nn.Module, device: torch.device) -> torch.Tensor:
    return linear.weight.detach().to(device=device, dtype=torch.float32)


def _linear_bias(linear: torch.nn.Module, device: torch.device) -> torch.Tensor | None:
    if getattr(linear, "bias", None) is None:
        return None
    return linear.bias.detach().to(device=device, dtype=torch.float32)


def _cfg_int(cfg, *names: str, default: int | None = None) -> int:
    for name in names:
        value = getattr(cfg, name, None)
        if value is not None:
            return int(value)
    if default is not None:
        return int(default)
    raise ValueError(f"None of {names} found on {type(cfg).__name__}.")


def _readout_params(lens_model, device: torch.device):
    text = _text_config(lens_model._hf_model)
    softcap = getattr(text, "final_logit_softcapping", None)
    if softcap is not None and float(softcap) == 0.0:
        softcap = None
    elif softcap is not None:
        softcap = float(softcap)
    norm = lens_model._final_norm
    lm_head = lens_model._lm_head
    return {
        "w_u": _linear_weight(lm_head, device),
        "b_u": _linear_bias(lm_head, device),
        "norm_weight": _norm_gamma(norm, device),
        "norm_eps": _norm_eps(norm),
        "softcap": softcap,
        "n_blocks": int(len(lens_model.layers)),
        "text_config": text,
        "use_post_attention_norm": all(
            hasattr(layer, "post_feedforward_layernorm") and hasattr(layer, "post_attention_layernorm")
            for layer in lens_model.layers
        ),
    }


def _attention_arch(lens_model, params: dict) -> SimpleNamespace:
    """Query/KV head sizes for the OV lens, checked against block 0's V projection."""
    text = params["text_config"]
    n_query = _cfg_int(text, "num_attention_heads", "n_head")
    n_kv = _cfg_int(
        text,
        "num_key_value_heads",
        "n_key_value_heads",
        "num_kv_heads",
        "n_kv_heads",
        default=n_query,
    )
    if n_query % n_kv != 0:
        raise RuntimeError(f"n_query_heads={n_query} is not divisible by n_kv_heads={n_kv}.")
    layer0 = lens_model.layers[0]
    attn = getattr(layer0, "self_attn", None)
    if attn is None or not hasattr(attn, "v_proj"):
        raise RuntimeError(
            "The attention lens needs self_attn.v_proj/o_proj "
            "(Llama, Mistral, Qwen, Gemma, OLMo)."
        )
    v_out = int(attn.v_proj.weight.shape[0])
    if v_out % n_kv != 0:
        raise RuntimeError(f"v_proj out features {v_out} are not divisible by n_kv_heads={n_kv}.")
    head_dim = v_out // n_kv
    config_head_dim = getattr(text, "head_dim", None)
    if config_head_dim is not None and int(config_head_dim) != head_dim:
        raise RuntimeError(
            f"config.head_dim={int(config_head_dim)} but v_proj implies head_dim={head_dim}."
        )
    o_in = int(attn.o_proj.weight.shape[1])
    if o_in != n_query * head_dim:
        raise RuntimeError(
            f"o_proj in_features {o_in} != n_query_heads * head_dim ({n_query * head_dim})."
        )
    params["n_query_heads"] = n_query
    params["n_kv_heads"] = n_kv
    params["head_dim"] = head_dim
    return SimpleNamespace(n_query_heads=n_query, n_kv_heads=n_kv, head_dim=head_dim)


def _ov_block(layer, layer_idx: int, params: dict, device: torch.device) -> AttnOVBlock:
    attn = getattr(layer, "self_attn", None)
    if attn is None or not hasattr(attn, "v_proj") or not hasattr(attn, "o_proj"):
        raise RuntimeError(
            f"Layer {layer_idx} has no self_attn.v_proj/o_proj. "
            "The attention lens supports the Llama-style block layout "
            "(Llama, Mistral, Qwen, Gemma, OLMo)."
        )
    if not hasattr(layer, "input_layernorm"):
        raise RuntimeError(f"Layer {layer_idx} has no input_layernorm.")
    v_weight = _linear_weight(attn.v_proj, device)
    expected = params["n_kv_heads"] * params["head_dim"]
    if int(v_weight.shape[0]) != expected:
        raise RuntimeError(
            f"Layer {layer_idx} v_proj out features {int(v_weight.shape[0])} != {expected}."
        )
    post = None
    if params["use_post_attention_norm"]:
        post = _norm_gamma(layer.post_attention_layernorm, device)
    return AttnOVBlock(
        layer_idx=layer_idx,
        input_norm=_norm_gamma(layer.input_layernorm, device),
        v_weight=v_weight,
        v_bias=_linear_bias(attn.v_proj, device),
        o_weight=_linear_weight(attn.o_proj, device),
        o_bias=_linear_bias(attn.o_proj, device),
        post_attn_norm=post,
        norm_eps=_norm_eps(layer.input_layernorm),
    )


def _expanded_v_weight(block: AttnOVBlock, arch) -> torch.Tensor:
    """V weight with KV heads repeated to query heads. Shape ``[n_query * head_dim, H]``."""
    n_rep = arch.n_query_heads // arch.n_kv_heads
    if n_rep == 1:
        return block.v_weight
    expanded = block.v_weight.view(arch.n_kv_heads, arch.head_dim, -1)
    expanded = expanded.repeat_interleave(n_rep, dim=0)
    return expanded.reshape(arch.n_query_heads * arch.head_dim, -1)


def _ov_frobenius(block: AttnOVBlock, arch) -> torch.Tensor:
    """Frobenius norm of ``W_O @ W_V`` after the grouped-query head repeat.

    Column chunks avoid storing the full hidden-by-hidden matrix. The scalar
    matches ``apply_attn_ov(..., skip_rms=True, skip_bias=True)``.
    """
    expanded_v = _expanded_v_weight(block, arch)
    hidden = int(expanded_v.shape[1])
    acc = torch.zeros((), dtype=expanded_v.dtype, device=expanded_v.device)
    for start in range(0, hidden, _OV_FROB_CHUNK):
        columns = expanded_v[:, start : start + _OV_FROB_CHUNK]
        acc = acc + torch.matmul(block.o_weight, columns).square().sum()
    return torch.sqrt(acc)


def _residual_row_label(row: int, n_rows: int) -> str:
    if row == 0:
        return "row_0_embedding"
    if row == n_rows - 1:
        return f"row_{row}_final_norm"
    return f"row_{row}_after_block_{row - 1}"


def _library_row_label(layer: int, n_layers: int) -> str:
    if layer == n_layers - 1:
        return f"layer_{layer}_final_block"
    return f"layer_{layer}_block_output"


def _save_labeled_table(path: Path, tokenizer, labels: Sequence[str], top_ids: np.ndarray, top_vals: np.ndarray) -> None:
    n_rows, top_k = top_ids.shape
    if len(labels) != n_rows:
        raise ValueError(f"{len(labels)} labels for {n_rows} rows.")
    col_labels = ["Row"]
    for k in range(top_k):
        col_labels.append(f"Top-{k + 1} token")
        col_labels.append(f"Top-{k + 1} prob")
    cells = []
    for row_idx, label in enumerate(labels):
        row = [label]
        for k in range(top_k):
            row.append(_format_token_decoded(tokenizer, int(top_ids[row_idx, k])))
            row.append(f"{float(top_vals[row_idx, k]):.6f}")
        cells.append(row)
    fig_w = max(12.0, 2.2 * len(col_labels))
    fig_h = max(6.0, 0.4 * n_rows + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    table = ax.table(
        cellText=cells,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)
    for col in range(len(col_labels)):
        header = table[(0, col)]
        header.set_facecolor((0.85, 0.9, 1.0, 1.0))
        header.set_text_props(weight="bold")
    for row_idx in range(n_rows):
        alpha = float(np.clip(top_vals[row_idx, 0], 0.0, 1.0))
        for col in range(1, len(col_labels)):
            table[(row_idx + 1, col)].set_facecolor((0.1, 0.3, 1.0, alpha))
    _disable_table_mathtext(table)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _topk_records(tokenizer, token_ids: np.ndarray, probs: np.ndarray) -> list[dict]:
    records = []
    for rank, (token_id, prob) in enumerate(zip(token_ids, probs), start=1):
        tid = int(token_id)
        records.append(
            {
                "rank": rank,
                "token_id": tid,
                "token": _format_token_decoded(tokenizer, tid),
                "probability": float(prob),
            }
        )
    return records


def _write_json(path: Path, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_table_pair(
    table_dir: Path,
    stem: str,
    tokenizer,
    labels: Sequence[str],
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    payload: dict,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    _save_labeled_table(table_dir / f"{stem}.png", tokenizer, labels, top_ids, top_vals)
    _write_json(table_dir / f"{stem}.json", payload)


OWN_INDEXING = (
    "Row 0 is the input embedding. Row k for 0 < k < n-1 is the residual after "
    "block k-1, before the model's final RMSNorm. The last row is "
    "hidden_states[-1] from output_hidden_states, which already passed through "
    "that norm, so the logit lens does not normalize it again."
)


def _forward_hidden(model, full_ids: torch.Tensor, device: torch.device) -> np.ndarray:
    input_ids = full_ids.to(device).unsqueeze(0)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
    hidden = getattr(outputs, "hidden_states", None)
    if hidden is None:
        raise RuntimeError("Forward pass did not return hidden_states.")
    return _stack_hidden_states(hidden)


def _selected_rows(hidden: np.ndarray, positions: Sequence[int]) -> np.ndarray:
    """``hidden`` is ``[n_rows, seq, H]``. Return ``[n_positions, n_rows, H]``."""
    return np.stack([hidden[:, pos, :] for pos in positions], axis=0)


def _logit_topk_positions(
    hidden: np.ndarray,
    positions: Sequence[int],
    top_k: int,
    device: torch.device,
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    rows = _selected_rows(hidden, positions)
    n_pos, n_rows, _hidden_dim = rows.shape
    norm_rows = np.ones((n_pos, n_rows), dtype=bool)
    norm_rows[:, -1] = False
    top_ids, top_vals = logit_lens_topk(
        rows.reshape(n_pos * n_rows, _hidden_dim),
        top_k=top_k,
        device=device,
        w_u=params["w_u"],
        b_u=params["b_u"],
        norm_weight=params["norm_weight"],
        norm_eps=params["norm_eps"],
        softcap=params["softcap"],
        norm_rows=norm_rows.reshape(-1),
    )
    return top_ids.reshape(n_pos, n_rows, top_k), top_vals.reshape(n_pos, n_rows, top_k)


def _unit_rms(hidden: torch.Tensor, norm_eps: float) -> torch.Tensor:
    """RMSNorm of ``hidden`` ``[N, H]`` with no learned gain."""
    inv_rms = torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
    return hidden * inv_rms


def _unit_l2(hidden: torch.Tensor) -> torch.Tensor:
    """Scale each row of ``hidden`` ``[N, H]`` to L2 norm 1. A zero row stays zero."""
    norms = torch.linalg.vector_norm(hidden, ord=2, dim=-1, keepdim=True)
    return torch.where(norms > 0, hidden / norms, hidden)


def _l2_rows(hidden: torch.Tensor) -> np.ndarray:
    return (
        torch.linalg.vector_norm(hidden, ord=2, dim=-1)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32, copy=False)
    )


@dataclass
class _PromptMagnitudes:
    """L2 norms at the last prompt token. Attention rows are ``[block, source]``."""

    residual_l2: np.ndarray
    unit_l2: np.ndarray | None
    residual_unit_l2: np.ndarray | None
    normed_attn_l2: np.ndarray | None
    raw_attn_l2: np.ndarray | None
    frob_attn_l2: np.ndarray | None
    frob_rms_attn_l2: np.ndarray | None
    prenorm_l2: np.ndarray
    postnorm_l2: np.ndarray
    final_norm_l2: float


def _lens_probs(
    lens_input: torch.Tensor,
    params: dict,
    apply_norm: bool | torch.Tensor,
) -> torch.Tensor:
    return _probs_from_hidden(
        lens_input,
        w_u=params["w_u"],
        b_u=params["b_u"],
        norm_weight=params["norm_weight"],
        norm_eps=params["norm_eps"],
        softcap=params["softcap"],
        apply_norm=apply_norm,
    )


def _store_topk(
    results: dict[_AttnSpec, tuple[np.ndarray, np.ndarray]],
    spec: _AttnSpec,
    out_idx: int,
    probs: torch.Tensor,
    top_k: int,
) -> None:
    vals, ids = torch.topk(probs, k=top_k, dim=-1)
    top_ids, top_vals = results[spec]
    top_ids[out_idx] = ids.detach().cpu().numpy().astype(np.int64, copy=False)
    top_vals[out_idx] = vals.detach().cpu().numpy().astype(np.float32, copy=False)


def _ultimate_topk_positions(
    lens_model,
    hidden: np.ndarray,
    positions: Sequence[int],
    top_k: int,
    device: torch.device,
    params: dict,
    specs: Sequence[_AttnSpec],
    magnitude_index: int,
) -> tuple[dict[_AttnSpec, tuple[np.ndarray, np.ndarray]], _PromptMagnitudes]:
    """Ultimate top-k for each attention-lens flag tuple.

    Each block's normalized attention output is computed once. Aggregate modes
    sum those outputs in residual space and run one final-norm lens. Gain on
    includes the source residual once; gain off reads the attention sum, and a
    row with no later block uses the plain residual. ``unit_rms`` adds
    ``x / rms(x)`` to that sum, including the last row. ``raw_ov`` sums
    ``W_O W_V x`` instead, with no block RMSNorm, then adds the residual.
    ``ov_frob`` sums the bias-free map divided by its Frobenius norm.
    ``residual_l2`` replaces the residual addend with ``x / ||x||_2``.
    ``ov_rms`` feeds ``x / rms(x)`` into that Frobenius map.
    Other modes softmax each read and average those distributions with the
    plain lens. Full softmaxes are dropped after each position.
    """
    if not specs:
        raise ValueError("Pass at least one attention-lens setting.")
    if not 0 <= magnitude_index < len(positions):
        raise ValueError(f"magnitude_index {magnitude_index} is outside {len(positions)} positions.")
    requested = tuple(
        dict.fromkeys(
            (
                bool(gain),
                bool(aggregate),
                bool(unit_rms),
                bool(raw_ov),
                bool(ov_frob),
                bool(residual_l2),
                bool(ov_rms),
            )
            for gain, aggregate, unit_rms, raw_ov, ov_frob, residual_l2, ov_rms in specs
        )
    )
    average_gains = tuple(
        dict.fromkeys(
            gain
            for gain, aggregate, _unit, _raw, _frob, _l2, _rms in requested
            if not aggregate
        )
    )
    normed_aggregate = tuple(spec for spec in requested if spec[1] and not spec[3] and not spec[4])
    raw_aggregate = tuple(spec for spec in requested if spec[3] and not spec[4])
    frob_aggregate = tuple(spec for spec in requested if spec[4] and not spec[6])
    frob_rms_aggregate = tuple(spec for spec in requested if spec[6])
    need_normed = any(not spec[3] and not spec[4] for spec in requested)
    need_raw = bool(raw_aggregate)
    need_frob = bool(frob_aggregate)
    need_frob_rms = bool(frob_rms_aggregate)
    need_unit = any(spec[2] for spec in requested)
    need_residual_l2 = any(spec[5] or spec[6] for spec in requested)
    n_rows = int(hidden.shape[0])
    n_blocks = int(params["n_blocks"])
    if n_rows != n_blocks + 1:
        raise RuntimeError(
            f"Expected {n_blocks + 1} residual rows (embedding plus each block, "
            f"last row post-norm), got {n_rows}."
        )
    arch = _attention_arch(lens_model, params)
    results: dict[_AttnSpec, tuple[np.ndarray, np.ndarray]] = {
        spec: (
            np.zeros((len(positions), n_rows, top_k), dtype=np.int64),
            np.zeros((len(positions), n_rows, top_k), dtype=np.float32),
        )
        for spec in requested
    }
    magnitudes = _PromptMagnitudes(
        residual_l2=np.zeros(n_rows, dtype=np.float32),
        unit_l2=np.zeros(n_rows, dtype=np.float32) if need_unit else None,
        residual_unit_l2=np.zeros(n_rows, dtype=np.float32) if need_residual_l2 else None,
        normed_attn_l2=np.full((n_blocks, n_rows), np.nan, dtype=np.float32) if need_normed else None,
        raw_attn_l2=np.full((n_blocks, n_rows), np.nan, dtype=np.float32) if need_raw else None,
        frob_attn_l2=np.full((n_blocks, n_rows), np.nan, dtype=np.float32) if need_frob else None,
        frob_rms_attn_l2=np.full((n_blocks, n_rows), np.nan, dtype=np.float32) if need_frob_rms else None,
        prenorm_l2=np.full(n_blocks, np.nan, dtype=np.float32),
        postnorm_l2=np.full(n_blocks, np.nan, dtype=np.float32),
        final_norm_l2=float(torch.linalg.vector_norm(params["norm_weight"], ord=2)),
    )
    apply_norm_plain = torch.ones(n_rows, dtype=torch.bool, device=device)
    apply_norm_plain[-1] = False
    frob_norms: list[torch.Tensor | None] = [None] * n_blocks
    for out_idx, pos in enumerate(positions):
        hidden_t = torch.as_tensor(hidden[:, pos, :], dtype=torch.float32, device=device)
        record = out_idx == magnitude_index
        with torch.no_grad():
            totals: dict[bool, torch.Tensor] = {}
            count: torch.Tensor | None = None
            if average_gains:
                plain = _lens_probs(hidden_t, params, apply_norm_plain)
                totals = {gain: plain.clone() for gain in average_gains}
                del plain
                count = torch.ones(n_rows, dtype=torch.float32, device=device)
            attn_sum = torch.zeros_like(hidden_t) if normed_aggregate else None
            raw_sum = torch.zeros_like(hidden_t) if raw_aggregate else None
            frob_sum = torch.zeros_like(hidden_t) if frob_aggregate else None
            frob_rms_sum = torch.zeros_like(hidden_t) if frob_rms_aggregate else None
            rms_hidden = (
                _unit_rms(hidden_t, float(params["norm_eps"])) if need_frob_rms else None
            )
            if record:
                magnitudes.residual_l2 = _l2_rows(hidden_t)
            for block_idx, layer in enumerate(lens_model.layers):
                block = _ov_block(layer, block_idx, params, device)
                try:
                    n_src = block_idx + 1
                    sources = hidden_t[:n_src]
                    if need_normed:
                        attn_out = apply_attn_ov(sources, block, arch)
                        if attn_sum is not None:
                            attn_sum[:n_src] = attn_sum[:n_src] + attn_out
                        if count is not None:
                            for gain in average_gains:
                                lens_input = sources + attn_out if gain else attn_out
                                ov_probs = _lens_probs(lens_input, params, True)
                                totals[gain][:n_src] = totals[gain][:n_src] + ov_probs
                                del lens_input, ov_probs
                            count[:n_src] = count[:n_src] + 1
                        if record and magnitudes.normed_attn_l2 is not None:
                            magnitudes.normed_attn_l2[block_idx, :n_src] = _l2_rows(attn_out)
                        del attn_out
                    if need_raw:
                        raw_out = apply_attn_ov(sources, block, arch, skip_rms=True)
                        if raw_sum is not None:
                            raw_sum[:n_src] = raw_sum[:n_src] + raw_out
                        if record and magnitudes.raw_attn_l2 is not None:
                            magnitudes.raw_attn_l2[block_idx, :n_src] = _l2_rows(raw_out)
                        del raw_out
                    if need_frob or need_frob_rms:
                        if frob_norms[block_idx] is None:
                            frob_norms[block_idx] = _ov_frobenius(block, arch)
                        denom = frob_norms[block_idx]
                        if denom is None:
                            raise RuntimeError(f"Block {block_idx} has no cached OV Frobenius norm.")
                        scale = denom.clamp_min(torch.finfo(sources.dtype).tiny)
                        if need_frob:
                            linear = apply_attn_ov(sources, block, arch, skip_rms=True, skip_bias=True)
                            scaled = linear / scale
                            if frob_sum is not None:
                                frob_sum[:n_src] = frob_sum[:n_src] + scaled
                            if record and magnitudes.frob_attn_l2 is not None:
                                magnitudes.frob_attn_l2[block_idx, :n_src] = _l2_rows(scaled)
                            del linear, scaled
                        if need_frob_rms:
                            if rms_hidden is None:
                                raise RuntimeError("The unit-RMS residual was not computed.")
                            linear = apply_attn_ov(
                                rms_hidden[:n_src], block, arch, skip_rms=True, skip_bias=True
                            )
                            scaled = linear / scale
                            if frob_rms_sum is not None:
                                frob_rms_sum[:n_src] = frob_rms_sum[:n_src] + scaled
                            if record and magnitudes.frob_rms_attn_l2 is not None:
                                magnitudes.frob_rms_attn_l2[block_idx, :n_src] = _l2_rows(scaled)
                            del linear, scaled
                    if record:
                        if hasattr(layer, "input_layernorm"):
                            magnitudes.prenorm_l2[block_idx] = float(
                                torch.linalg.vector_norm(
                                    _norm_gamma(layer.input_layernorm, device), ord=2
                                )
                            )
                        if hasattr(layer, "post_attention_layernorm"):
                            magnitudes.postnorm_l2[block_idx] = float(
                                torch.linalg.vector_norm(
                                    _norm_gamma(layer.post_attention_layernorm, device), ord=2
                                )
                            )
                finally:
                    del block
            if count is not None:
                for gain in average_gains:
                    average = totals[gain] / count[:, None]
                    _store_topk(
                        results,
                        (gain, False, False, False, False, False, False),
                        out_idx,
                        average,
                        top_k,
                    )
                    del average
            if attn_sum is not None:
                unit = _unit_rms(hidden_t, float(params["norm_eps"])) if need_unit else None
                if record and unit is not None and magnitudes.unit_l2 is not None:
                    magnitudes.unit_l2 = _l2_rows(unit)
                for spec in normed_aggregate:
                    gain, _aggregate, unit_rms, _raw_ov, _ov_frob, _residual_l2, _ov_rms = spec
                    if unit_rms:
                        if unit is None:
                            raise RuntimeError("The unit-RMS residual was not computed.")
                        lens_input = attn_sum + unit
                    elif gain:
                        lens_input = hidden_t + attn_sum
                    else:
                        lens_input = attn_sum.clone()
                        lens_input[n_blocks:] = hidden_t[n_blocks:]
                    probs = _lens_probs(lens_input, params, apply_norm_plain)
                    _store_topk(results, spec, out_idx, probs, top_k)
                    del lens_input, probs
                del attn_sum, unit
            if raw_sum is not None:
                for spec in raw_aggregate:
                    if not spec[0]:
                        raise RuntimeError("raw_ov is only defined as a gain aggregate.")
                    lens_input = hidden_t + raw_sum
                    probs = _lens_probs(lens_input, params, apply_norm_plain)
                    _store_topk(results, spec, out_idx, probs, top_k)
                    del lens_input, probs
                del raw_sum
            if frob_sum is not None:
                unit_residual = _unit_l2(hidden_t) if need_residual_l2 else None
                if record and unit_residual is not None and magnitudes.residual_unit_l2 is not None:
                    magnitudes.residual_unit_l2 = _l2_rows(unit_residual)
                for spec in frob_aggregate:
                    gain, _aggregate, _spec_unit_rms, _raw_ov, ov_frob, residual_l2, ov_rms = spec
                    if not gain or not ov_frob or ov_rms:
                        raise RuntimeError("ov_frob is only defined as a gain aggregate.")
                    if residual_l2:
                        if unit_residual is None:
                            raise RuntimeError("The unit-L2 residual was not computed.")
                        base = unit_residual
                    else:
                        base = hidden_t
                    lens_input = base + frob_sum
                    probs = _lens_probs(lens_input, params, apply_norm_plain)
                    _store_topk(results, spec, out_idx, probs, top_k)
                    del lens_input, probs
                del frob_sum, unit_residual
            if frob_rms_sum is not None:
                unit_residual = _unit_l2(hidden_t) if need_residual_l2 else None
                if record and unit_residual is not None and magnitudes.residual_unit_l2 is not None:
                    magnitudes.residual_unit_l2 = _l2_rows(unit_residual)
                for spec in frob_rms_aggregate:
                    gain, _aggregate, _spec_unit_rms, _raw_ov, ov_frob, residual_l2, ov_rms = spec
                    if not gain or not ov_frob or not ov_rms or not residual_l2:
                        raise RuntimeError(
                            "ov_rms is only defined as a gain aggregate with a unit-L2 residual."
                        )
                    if unit_residual is None:
                        raise RuntimeError("The unit-L2 residual was not computed.")
                    lens_input = unit_residual + frob_rms_sum
                    probs = _lens_probs(lens_input, params, apply_norm_plain)
                    _store_topk(results, spec, out_idx, probs, top_k)
                    del lens_input, probs
                del frob_rms_sum, unit_residual, rms_hidden
        del hidden_t, totals, count
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results, magnitudes


def _slice_from_topk(
    tokenizer,
    full_ids: Sequence[int],
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    vocab_size: int,
) -> SliceData:
    """Build a page from stored top-k ids only.

    Ranks are exact for tokens inside each cell's top-k. Other tracked-token
    ranks stay -1 because the full distribution is not kept.
    """
    del top_vals
    seq_len, n_rows, top_k = top_ids.shape
    top_ids_i32 = top_ids.astype(np.int32, copy=False)
    top_ranks = np.broadcast_to(np.arange(top_k, dtype=np.int32), top_ids_i32.shape).copy()
    tracked = sorted({int(token_id) for token_id in top_ids_i32.reshape(-1)})
    index_of = {token_id: idx for idx, token_id in enumerate(tracked)}
    rank_tensor = np.full((seq_len, n_rows, len(tracked)), -1, dtype=np.int32)
    for pos in range(seq_len):
        for row in range(n_rows):
            for rank, token_id in enumerate(top_ids_i32[pos, row]):
                slot = index_of[int(token_id)]
                if rank_tensor[pos, row, slot] < 0:
                    rank_tensor[pos, row, slot] = rank
    context_ids = [int(token_id) for token_id in full_ids]
    context_strs = [
        tokenizer.decode([token_id], clean_up_tokenization_spaces=False) for token_id in context_ids
    ]
    vocab_ids = set(tracked) | set(context_ids)
    vocab_fragment = {
        token_id: tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        for token_id in vocab_ids
    }
    return SliceData(
        seq_len=seq_len,
        layers=list(range(n_rows)),
        context_token_ids=context_ids,
        context_token_strs=context_strs,
        top_ids=top_ids_i32,
        top_ranks=top_ranks,
        tracked_token_ids=tracked,
        rank_tensor=rank_tensor,
        vocab_fragment=vocab_fragment,
        vocab_size=int(vocab_size),
        pinned_token_ids=[],
        ctx_offset=0,
    )


def _write_page(path: Path, slice_data: SliceData, prompt: str, title: str, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        page, _, _ = build_page(
            slice_data,
            prompt,
            title=title,
            description=description,
            mode="embed",
        )
        path.write_text(page, encoding="utf-8")
        print(f"Wrote {path}")
        return
    except RuntimeError as exc:
        print(f"Self-contained page failed ({exc}). Writing a fetch-mode page instead.")
    out_dir = path.with_suffix("")
    page, _, _ = build_page(
        slice_data,
        prompt,
        title=title,
        description=description,
        mode="fetch",
        out_dir=out_dir,
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"Wrote {out_dir / 'index.html'}")


def _own_table_payload(
    lens_name: str,
    tokenizer,
    labels: Sequence[str],
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    prompt_pos: int,
    n_rows: int,
    extra: dict,
) -> dict:
    rows = []
    for row, label in enumerate(labels):
        rows.append(
            {
                "row": label,
                "layer_index": row,
                "final_norm_applied": row != n_rows - 1,
                "topk": _topk_records(tokenizer, top_ids[row], top_vals[row]),
            }
        )
    return {
        "lens": lens_name,
        "position": "last_prompt_token",
        "position_index": prompt_pos,
        "indexing": OWN_INDEXING,
        "rows": rows,
        **extra,
    }


def _save_magnitude_png(
    path: Path,
    row_labels: Sequence[str],
    lens_name: str,
    *,
    gain: bool,
    unit_rms: bool,
    raw_ov: bool,
    ov_frob: bool,
    residual_l2: bool,
    ov_rms: bool,
    magnitudes: _PromptMagnitudes,
) -> None:
    """Triangular L2 table. Attention cells stack activation, pre-norm, then post-norm."""
    n_rows = len(row_labels)
    show_none = gain or unit_rms or residual_l2
    if ov_rms:
        attn_l2 = magnitudes.frob_rms_attn_l2
    elif ov_frob:
        attn_l2 = magnitudes.frob_attn_l2
    elif raw_ov:
        attn_l2 = magnitudes.raw_attn_l2
    else:
        attn_l2 = magnitudes.normed_attn_l2
    if attn_l2 is None:
        raise RuntimeError(f"{lens_name} has no attention-output magnitudes.")
    n_blocks = int(attn_l2.shape[0])
    if (
        int(attn_l2.shape[1]) != n_rows
        or len(magnitudes.prenorm_l2) != n_blocks
        or len(magnitudes.postnorm_l2) != n_blocks
    ):
        raise RuntimeError(f"{lens_name} magnitude shape does not match {n_rows} rows.")
    has_pre = bool(np.isfinite(magnitudes.prenorm_l2).any())
    has_post = bool(np.isfinite(magnitudes.postnorm_l2).any())
    column_labels = [*(["None"] if show_none else []), *[f"attn_{j}" for j in range(n_blocks)]]
    header = ["Layer", *column_labels]
    cell_text: list[list[str]] = []
    for row_idx, row_label in enumerate(row_labels):
        rendered = [row_label]
        if show_none:
            if residual_l2:
                if magnitudes.residual_unit_l2 is None:
                    raise RuntimeError(f"{lens_name} has no unit-L2 residual magnitudes.")
                activation = float(magnitudes.residual_unit_l2[row_idx])
            elif unit_rms:
                if magnitudes.unit_l2 is None:
                    raise RuntimeError(f"{lens_name} has no unit-RMS magnitudes.")
                activation = float(magnitudes.unit_l2[row_idx])
            else:
                activation = float(magnitudes.residual_l2[row_idx])
            rendered.append(f"{activation:.3g}\n{magnitudes.final_norm_l2:.3g}")
        for block_idx in range(n_blocks):
            if block_idx < row_idx:
                rendered.append("")
                continue
            lines = [f"{float(attn_l2[block_idx, row_idx]):.3g}"]
            pre = float(magnitudes.prenorm_l2[block_idx])
            post = float(magnitudes.postnorm_l2[block_idx])
            if np.isfinite(pre):
                lines.append(f"{pre:.3g}")
            if np.isfinite(post):
                lines.append(f"{post:.3g}")
            rendered.append("\n".join(lines))
        cell_text.append(rendered)

    attn_lines = ["activation norm"]
    if has_pre:
        attn_lines.append("pre-norm weight")
    if has_post:
        attn_lines.append("post-norm weight")
    legend_lines = ["Attention cells, top to bottom:"]
    legend_lines.extend(f"{index}. {label}" for index, label in enumerate(attn_lines, start=1))
    if show_none:
        legend_lines.append("None column, second line: final-norm weight")
    legend = "\n".join(legend_lines)
    n_cell_lines = 1 + int(has_pre) + int(has_post)

    n_cols = len(header)
    fig_w = max(12.0, 0.72 * n_cols + 2.0)
    fig_h = max(6.0, (0.42 + 0.12 * n_cell_lines) * (n_rows + 1) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(
        f"{lens_name} magnitudes at the last prompt token",
        fontsize=11,
        pad=12,
    )
    table = ax.table(
        cellText=cell_text,
        colLabels=header,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7 if n_cols <= 40 else 5)
    if hasattr(table, "auto_set_column_width"):
        table.auto_set_column_width(list(range(n_cols)))
    table.scale(1.0, 1.15 + 0.45 * n_cell_lines)
    for col in range(n_cols):
        table[(0, col)].set_facecolor((0.85, 0.9, 1.0, 1.0))
        table[(0, col)].set_text_props(weight="bold")
    _disable_table_mathtext(table)
    fig.text(
        0.01,
        0.01,
        legend,
        ha="left",
        va="bottom",
        fontsize=8,
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": "0.6", "alpha": 0.95},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def _lens_failure(names: str, exc: Exception) -> str:
    """Print ``exc`` and return ``"{Type}: {message}"`` for ``config.json``."""
    message = f"{type(exc).__name__}: {exc}"
    print(f"Lens failed ({names}): {message}")
    traceback.print_exc()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return message


def _run_own_lenses(
    args: argparse.Namespace,
    lens_model,
    tokenizer,
    full_ids: torch.Tensor,
    prompt_len: int,
    full_text: str,
    device: torch.device,
    table_dir: Path,
    page_dir: Path,
) -> dict[str, str]:
    errors: dict[str, str] = {}
    selected = set(args.lenses)
    chosen = [name for name in ATTN_LENSES if name in selected]
    own_names = (["logit"] if "logit" in selected else []) + chosen
    try:
        hidden = _forward_hidden(lens_model._hf_model, full_ids, device)
        n_rows, seq_len, _hidden_dim = hidden.shape
        if seq_len != int(full_ids.shape[0]):
            raise RuntimeError(
                f"Hidden sequence length {seq_len} != generated length {int(full_ids.shape[0])}."
            )
        prompt_pos = prompt_len - 1
        params = _readout_params(lens_model, device)
        if n_rows != params["n_blocks"] + 1:
            raise RuntimeError(
                f"output_hidden_states has {n_rows} rows; expected {params['n_blocks'] + 1} "
                "(embedding, each block, and the post-norm final state as the last row)."
            )
    except Exception as exc:
        message = _lens_failure(", ".join(own_names), exc)
        for name in own_names:
            errors[name] = message
        return errors
    positions = list(range(seq_len)) if args.interactive else [prompt_pos]
    labels = [_residual_row_label(row, n_rows) for row in range(n_rows)]

    if "logit" in selected:
        try:
            top_ids, top_vals = _logit_topk_positions(hidden, positions, args.top_k, device, params)
            local = positions.index(prompt_pos)
            _write_table_pair(
                table_dir,
                "logit_last_prompt",
                tokenizer,
                labels,
                top_ids[local],
                top_vals[local],
                _own_table_payload(
                    "logit",
                    tokenizer,
                    labels,
                    top_ids[local],
                    top_vals[local],
                    prompt_pos,
                    n_rows,
                    {},
                ),
            )
            if args.interactive:
                _write_page(
                    page_dir / "logit.html",
                    _slice_from_topk(tokenizer, full_ids.tolist(), top_ids, top_vals, int(params["w_u"].shape[0])),
                    full_text,
                    title="Project logit lens",
                    description=OWN_INDEXING,
                )
        except Exception as exc:
            errors["logit"] = _lens_failure("logit", exc)

    if chosen:
        local = positions.index(prompt_pos)
        try:
            computed, magnitudes = _ultimate_topk_positions(
                lens_model,
                hidden,
                positions,
                args.top_k,
                device,
                params,
                [ATTN_LENSES[name] for name in chosen],
                magnitude_index=local,
            )
        except Exception as exc:
            message = _lens_failure(", ".join(chosen), exc)
            for name in chosen:
                errors[name] = message
        else:
            vocab_size = int(params["w_u"].shape[0])
            magnitude_dir = table_dir.parent / "magnitudes"
            for name in chosen:
                try:
                    _emit_attn_lens(
                        name,
                        computed,
                        magnitudes,
                        local=local,
                        labels=labels,
                        tokenizer=tokenizer,
                        full_ids=full_ids,
                        full_text=full_text,
                        prompt_pos=prompt_pos,
                        n_rows=n_rows,
                        vocab_size=vocab_size,
                        interactive=bool(args.interactive),
                        table_dir=table_dir,
                        page_dir=page_dir,
                        magnitude_dir=magnitude_dir,
                    )
                except Exception as exc:
                    errors[name] = _lens_failure(name, exc)
    return errors


def _emit_attn_lens(
    name: str,
    computed: dict,
    magnitudes,
    *,
    local: int,
    labels: Sequence[str],
    tokenizer,
    full_ids: torch.Tensor,
    full_text: str,
    prompt_pos: int,
    n_rows: int,
    vocab_size: int,
    interactive: bool,
    table_dir: Path,
    page_dir: Path,
    magnitude_dir: Path,
) -> None:
    gain, aggregate, unit_rms, raw_ov, ov_frob, residual_l2, ov_rms = ATTN_LENSES[name]
    top_ids, top_vals = computed[(gain, aggregate, unit_rms, raw_ov, ov_frob, residual_l2, ov_rms)]
    if ov_rms:
        stem = "attn_ultimate_aggr_ov_frob_l2_rms_last_prompt"
        page_name = "attn_ultimate_aggr_ov_frob_l2_rms.html"
        title = "Project ultimate attention lens (aggregate, Frobenius OV, unit residual, unit RMS)"
        note = (
            "ultimate=True, gain=True, aggregate=True, raw_ov=True, ov_frob=True, "
            "residual_l2=True, and ov_rms=True. Each row adds W_O W_V of the residual "
            "divided by its RMS, with no learned gain, through every later block. That "
            "matrix is divided by its Frobenius norm, and bias and the block RMSNorms "
            "are left out. The residual addend is x divided by its L2 norm. A zero "
            "residual stays zero. One final-norm logit lens is applied. The last row "
            "has no later block, so it is only that unit residual."
        )
    elif ov_frob and residual_l2:
        stem = "attn_ultimate_aggr_ov_frob_l2_last_prompt"
        page_name = "attn_ultimate_aggr_ov_frob_l2.html"
        title = "Project ultimate attention lens (aggregate, Frobenius OV, unit residual)"
        note = (
            "ultimate=True, gain=True, aggregate=True, raw_ov=True, ov_frob=True, "
            "and residual_l2=True. Each row adds W_O W_V of that residual through every "
            "later block, with no block RMSNorm and no bias, after dividing that matrix "
            "by its Frobenius norm. The residual addend is x divided by its L2 norm. "
            "A zero residual stays zero. The OV addends still multiply the original "
            "residual. One final-norm logit lens is applied. The last row has no later "
            "block, so it is only that unit residual."
        )
    elif ov_frob:
        stem = "attn_ultimate_aggr_ov_frob_last_prompt"
        page_name = "attn_ultimate_aggr_ov_frob.html"
        title = "Project ultimate attention lens (aggregate, Frobenius OV)"
        note = (
            "ultimate=True, gain=True, aggregate=True, raw_ov=True, and ov_frob=True. "
            "Each row adds W_O W_V of that residual through every later block, with no "
            "block RMSNorm and no bias, after dividing that matrix by its Frobenius "
            "norm, onto the source residual, then applies one final-norm logit lens. "
            "The last row has no later block, so it is the residual alone."
        )
    elif raw_ov:
        stem = "attn_ultimate_aggr_ov_last_prompt"
        page_name = "attn_ultimate_aggr_ov.html"
        title = "Project ultimate attention lens (aggregate, raw OV)"
        note = (
            "ultimate=True, gain=True, aggregate=True, and raw_ov=True. Each row adds "
            "W_O W_V of that residual through every later block, with no block RMSNorm, "
            "onto the source residual, then applies one final-norm logit lens. The last "
            "row has no later block, so it is the residual alone."
        )
    elif unit_rms:
        stem = "attn_ultimate_aggr_rms_last_prompt"
        page_name = "attn_ultimate_aggr_rms.html"
        title = "Project ultimate attention lens (aggregate, unit RMS)"
        note = (
            "ultimate=True, gain=False, aggregate=True, and unit_rms=True. Each row "
            "sums every later attention output and adds the residual divided by its "
            "RMS, with no learned gain, then applies one final-norm logit lens. The "
            "last row has no later block, so it is only that unit-RMS residual."
        )
    elif aggregate and gain:
        stem = "attn_ultimate_aggr_gain_last_prompt"
        page_name = "attn_ultimate_aggr_gain.html"
        title = "Project ultimate attention lens (aggregate, gain)"
        note = (
            "ultimate=True, gain=True, and aggregate=True. Each row sums every later "
            "attention read (pre-norm, V, repeat KV heads, O, optional Gemma "
            "post-attention norm) onto the source residual, then applies one "
            "final-norm logit lens. The last row has no later block."
        )
    elif aggregate:
        stem = "attn_ultimate_aggr_nogain_last_prompt"
        page_name = "attn_ultimate_aggr_nogain.html"
        title = "Project ultimate attention lens (aggregate, no gain)"
        note = (
            "ultimate=True, gain=False, and aggregate=True. Each row sums every later "
            "attention output and applies one final-norm logit lens. The last row has "
            "no later block, so it uses the plain residual."
        )
    elif gain:
        stem = "attn_ultimate_gain_last_prompt"
        page_name = "attn_ultimate_gain.html"
        title = "Project ultimate attention lens (gain)"
        note = (
            "ultimate=True, gain=True, and aggregate=False. Each row averages the plain "
            "logit lens with every later attention read of that residual (pre-norm, V, "
            "repeat KV heads, O, optional Gemma post-attention norm, then the residual "
            "plus that output). The last row has no later block."
        )
    else:
        stem = "attn_ultimate_nogain_last_prompt"
        page_name = "attn_ultimate_nogain.html"
        title = "Project ultimate attention lens (no gain)"
        note = (
            "ultimate=True, gain=False, and aggregate=False. Each row averages the plain "
            "logit lens with every later attention read of that residual (pre-norm, V, "
            "repeat KV heads, O, optional Gemma post-attention norm, then the attention "
            "output alone). The last row has no later block."
        )
    _write_table_pair(
        table_dir,
        stem,
        tokenizer,
        labels,
        top_ids[local],
        top_vals[local],
        _own_table_payload(
            name,
            tokenizer,
            labels,
            top_ids[local],
            top_vals[local],
            prompt_pos,
            n_rows,
            {
                "ultimate": True,
                "gain": gain,
                "aggregate": aggregate,
                "unit_rms": unit_rms,
                "raw_ov": raw_ov,
                "ov_frob": ov_frob,
                "residual_l2": residual_l2,
                "ov_rms": ov_rms,
                "note": note,
            },
        ),
    )
    if interactive:
        _write_page(
            page_dir / page_name,
            _slice_from_topk(tokenizer, full_ids.tolist(), top_ids, top_vals, vocab_size),
            full_text,
            title=title,
            description=OWN_INDEXING + " " + note,
        )
    _save_magnitude_png(
        magnitude_dir / f"{name}.png",
        labels,
        name,
        gain=gain,
        unit_rms=unit_rms,
        raw_ov=raw_ov,
        ov_frob=ov_frob,
        residual_l2=residual_l2,
        ov_rms=ov_rms,
        magnitudes=magnitudes,
    )


def _last_prompt_index(lens_model, prompt_text: str, full_text: str, max_seq_len: int, fallback: int) -> int:
    prompt_ids = lens_model.encode(prompt_text, max_length=max_seq_len)[0].tolist()
    full_ids = lens_model.encode(full_text, max_length=max_seq_len)[0].tolist()
    if prompt_ids and full_ids[: len(prompt_ids)] == prompt_ids:
        return len(prompt_ids) - 1
    matched = 0
    for left, right in zip(prompt_ids, full_ids):
        if left != right:
            break
        matched += 1
    if matched > 0:
        print(
            "Library re-encode of the prompt is not a prefix of the full text. "
            f"Using the longest matching prefix ({matched} tokens) for the last prompt token."
        )
        return matched - 1
    if 0 <= fallback < len(full_ids):
        print(
            "Library re-encode does not share a prefix with the prompt. "
            f"Falling back to generated prompt index {fallback}."
        )
        return fallback
    raise RuntimeError("Could not locate the last prompt token in the library encoding.")


def _library_logit_table(
    lens,
    lens_model,
    tokenizer,
    full_text: str,
    prompt_pos: int,
    top_k: int,
    max_seq_len: int,
    table_dir: Path,
) -> None:
    n_layers = int(lens_model.n_layers)
    layers = list(range(n_layers))
    lens_logits, _model_logits, _input_ids = lens.apply(
        lens_model,
        full_text,
        layers=layers,
        positions=[prompt_pos],
        max_seq_len=max_seq_len,
        use_jacobian=False,
    )
    labels = [_library_row_label(layer, n_layers) for layer in layers]
    top_ids = np.zeros((n_layers, top_k), dtype=np.int64)
    top_vals = np.zeros((n_layers, top_k), dtype=np.float32)
    for row, layer in enumerate(layers):
        probs = torch.softmax(lens_logits[layer][0].float(), dim=-1)
        vals, ids = torch.topk(probs, k=min(top_k, int(probs.shape[0])))
        top_ids[row] = ids.cpu().numpy()
        top_vals[row] = vals.cpu().numpy()
    rows = []
    for row, (layer, label) in enumerate(zip(layers, labels)):
        rows.append(
            {
                "row": label,
                "layer_index": layer,
                "final_norm_applied": True,
                "topk": _topk_records(tokenizer, top_ids[row], top_vals[row]),
            }
        )
    _write_table_pair(
        table_dir,
        "library_logit_lens_last_prompt",
        tokenizer,
        labels,
        top_ids,
        top_vals,
        {
            "lens": "library_logit",
            "position": "last_prompt_token",
            "position_index": prompt_pos,
            "indexing": (
                "Library layer i is the output of transformer block i. "
                "The lens unembed applies the final RMSNorm. There is no embedding row. "
                "Layer 0 here corresponds to project residual row 1."
            ),
            "rows": rows,
        },
    )


def _run_library(
    args: argparse.Namespace,
    lens_model,
    tokenizer,
    prompt_text: str,
    full_text: str,
    full_ids: torch.Tensor,
    prompt_len: int,
    table_dir: Path,
    page_dir: Path,
    lens_filename: str,
    *,
    run_jacobian: bool,
    run_logit: bool,
) -> dict[str, str]:
    errors: dict[str, str] = {}
    requested = []
    if run_jacobian:
        requested.append("library_jacobian")
    if run_logit:
        requested.append("library_logit")
    try:
        max_seq_len = max(int(full_ids.shape[0]) + 32, 512)
        lens = jlens.JacobianLens.from_pretrained(
            LENS_REPO, filename=lens_filename, revision=LENS_REVISION
        )
        prompt_pos = _last_prompt_index(
            lens_model, prompt_text, full_text, max_seq_len, fallback=prompt_len - 1
        )
        encoded = lens_model.encode(full_text, max_length=max_seq_len)[0].tolist()
        if encoded != full_ids.tolist():
            print(
                "Library encode of the decoded generation differs from the generated token ids "
                f"({len(encoded)} vs {int(full_ids.shape[0])} tokens). "
                "compute_slice lenses the decoded text, as requested."
            )
    except Exception as exc:
        message = _lens_failure(", ".join(requested), exc)
        for name in requested:
            errors[name] = message
        return errors
    mask_display = not args.show_all_tokens
    if run_jacobian and args.interactive:
        try:
            slice_data = compute_slice(
                lens_model,
                lens,
                full_text,
                top_n=args.top_k,
                max_seq_len=max_seq_len,
                mask_display=mask_display,
            )
            _write_page(
                page_dir / "library_j_lens.html",
                slice_data,
                full_text,
                title="library j lens",
                description=(
                    "Jacobian lens. Layer i is block i, not the embedding. "
                    "The bottom fitted layer is transported with J = I and then final-normalized."
                ),
            )
        except Exception as exc:
            errors["library_jacobian"] = _lens_failure("library_jacobian", exc)
    if run_logit:
        try:
            _library_logit_table(
                lens, lens_model, tokenizer, full_text, prompt_pos, args.top_k, max_seq_len, table_dir
            )
            if args.interactive:
                slice_data = compute_slice(
                    lens_model,
                    _IdentityTransportLens(lens),
                    full_text,
                    top_n=args.top_k,
                    max_seq_len=max_seq_len,
                    mask_display=mask_display,
                )
                _write_page(
                    page_dir / "library_logit_lens.html",
                    slice_data,
                    full_text,
                    title="library logit lens",
                    description=(
                        "Library logit lens (Jacobian transport disabled). "
                        "Layer i is block i, not the embedding. The unembed applies the final RMSNorm."
                    ),
                )
        except Exception as exc:
            errors["library_logit"] = _lens_failure("library_logit", exc)
    return errors


def main() -> None:
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    args = _build_arg_parser().parse_args()
    _validate_args(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{args.device} was requested, but CUDA is not available.")

    lens_filename = _resolve_lens_file(args.model)
    print(f"Lens file: {LENS_REPO}@{LENS_REVISION}:{lens_filename}")
    tokenizer, hf_model = _load_hf_model(args.model, device)
    _prompt_ids, full_ids, prompt_len = _generate(
        hf_model,
        tokenizer,
        args.prompt,
        args.max_new_tokens,
        device,
        use_chat_template=bool(args.chat_template),
        enable_thinking=bool(args.enable_thinking),
        generate=bool(args.generate),
    )
    prompt_text = tokenizer.decode(full_ids[:prompt_len], skip_special_tokens=False)
    full_text = tokenizer.decode(full_ids, skip_special_tokens=False)
    if args.generate:
        print(f"Prompt tokens: {prompt_len}. Generated sequence: {int(full_ids.shape[0])}.")
    else:
        print(f"Prompt tokens: {prompt_len}. No tokens were generated.")

    # Wrap after generation so add_bos_token does not change the chat-template ids.
    lens_model = jlens.from_hf(hf_model, tokenizer)
    run_dir = _get_run_base_dir(Path(args.output_dir))
    table_dir = run_dir / "tables"
    page_dir = run_dir / "interactive"
    (run_dir / "generation.txt").write_text(full_text, encoding="utf-8")

    selected = set(args.lenses)
    lens_errors: dict[str, str] = {}
    if "logit" in selected or any(name in selected for name in ATTN_LENSES):
        lens_errors.update(
            _run_own_lenses(
                args, lens_model, tokenizer, full_ids, prompt_len, full_text, device, table_dir, page_dir
            )
        )
    run_jacobian = "library_jacobian" in selected
    run_logit = "library_logit" in selected
    if run_jacobian or run_logit:
        lens_errors.update(
            _run_library(
                args,
                lens_model,
                tokenizer,
                prompt_text,
                full_text,
                full_ids,
                prompt_len,
                table_dir,
                page_dir,
                lens_filename,
                run_jacobian=run_jacobian,
                run_logit=run_logit,
            )
        )

    config = {
        "timestamp": started_at,
        "model": args.model,
        "prompt": args.prompt,
        "lenses": list(args.lenses),
        "interactive": bool(args.interactive),
        "show_all_tokens": bool(args.show_all_tokens),
        "chat_template": bool(args.chat_template),
        "enable_thinking": bool(args.enable_thinking),
        "generate": bool(args.generate),
        "max_new_tokens": args.max_new_tokens,
        "top_k": args.top_k,
        "device": args.device,
        "lens_repo": LENS_REPO,
        "lens_revision": LENS_REVISION,
        "lens_filename": lens_filename,
        "prompt_len": prompt_len,
        "sequence_len": int(full_ids.shape[0]),
        "last_prompt_token_id": int(full_ids[prompt_len - 1]),
        "project_row_0": "embedding",
        "library_layer_0": "first block output",
        "final_row": "hidden_states[-1] already includes the final RMSNorm",
        "lens_errors": lens_errors,
    }
    _write_json(run_dir / "config.json", config)
    print(f"Finished. Outputs written to: {run_dir}")
    if lens_errors:
        print(f"Lens errors: {', '.join(lens_errors)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
