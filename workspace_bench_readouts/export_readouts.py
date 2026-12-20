#!/usr/bin/env python3
"""Export WorkspaceBench readouts for the lenses in jacobian_lens_compare.

This script does not judge. It writes one JSONL per family, in the format
``wsbench run`` scores. Questions, token positions, and layers come from a
WorkspaceBench checkout. The lens math is the code already in
``jacobian_lens_compare/run_jacobian_lens_compare.py``.

The checkout must be current. ``/vol/bitbucket/bhw22/workspace-bench`` as of
October 2026 has no ``src/wsbench`` and cannot be imported. Pass
``--wsbench-root`` to a current clone, or update that checkout. This script
does not pull it.

Reference model (banks in ``evals/``):

    python workspace_bench_readouts/export_readouts.py \\
      --model qwen3.6-27b \\
      --families poetry \\
      --lenses logit attn_aggr_ov_frob_l2_rms \\
      --device cuda:0

An adapted set uses that directory name. The Hugging Face id is read from
``adapted/<name>/report.json``. Gemma-3-12B has no bank and is rejected.

    python workspace_bench_readouts/export_readouts.py \\
      --model qwen3.5-4b \\
      --families poetry,typo \\
      --lenses logit \\
      --limit 2

``--families``, ``--fast``, and ``--all`` are mutually exclusive. ``--fast`` is
the reference model's frozen fast subset; WorkspaceBench refuses it on other
banks. ``--limit N`` keeps the first N questions of each family. A limited file
is not a complete run: its sidecar still names the full plan, and ``wsbench
run`` will reject it until the family is exported without ``--limit``.

Files land in ``workspace_bench_readouts/outputs/<model>/<lens>/<family>.jsonl``.
The sidecar ``<family>.jsonl.meta.json`` is written last. An item id already in
the JSONL is skipped, so a stopped job can be resumed.

Judge from the WorkspaceBench checkout, one lens directory at a time:

    uv run wsbench run \\
      readouts_root=/vol/bitbucket/bhw22/uncertainty-components/workspace_bench_readouts/outputs/qwen3.6-27b/logit \\
      out=outputs/judged/logit
    uv run wsbench report dir=outputs/judged/logit

For an adapted model, export with that ``--model`` and point the judge at the
same bank before planning or scoring:

    export WSB_BANK_ROOT=adapted/qwen3.5-4b
    uv run wsbench run readouts_root=<lens dir> out=outputs/judged/qwen3.5-4b-logit
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

import jlens
from jacobian_lens_compare.run_jacobian_lens_compare import (
    ATTN_LENSES,
    LENS_CHOICES,
    LENS_REPO,
    LENS_REVISION,
    _attention_arch,
    _forward_hidden,
    _lens_failure,
    _lens_probs,
    _logit_topk_positions,
    _readout_params,
    _resolve_lens_file,
    _ultimate_topk_positions,
)

DEFAULT_WSBENCH_ROOT = Path("/vol/bitbucket/bhw22/workspace-bench")
REFERENCE_MODEL = "qwen3.6-27b"
REFERENCE_HF_ID = "Qwen/Qwen3.6-27B"
TOP_K = 10


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help=(
            f"{REFERENCE_MODEL} for the reference banks, or an adapted directory "
            "name such as qwen3.5-4b. Unknown names are rejected."
        ),
    )
    parser.add_argument(
        "--lenses",
        nargs="+",
        required=True,
        choices=LENS_CHOICES,
        help=f"One or more of: {', '.join(LENS_CHOICES)}.",
    )
    parser.add_argument(
        "--families",
        type=str,
        default=None,
        help="Comma-separated family names, for example poetry,typo.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="The reference model's fast subset. Refused by the bench on other banks.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="all_families",
        help="Every family that has a bank for this model.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="First N questions of each family. 0 means the whole plan. Not a complete judged run.",
    )
    parser.add_argument(
        "--wsbench-root",
        type=Path,
        default=DEFAULT_WSBENCH_ROOT,
        help="Current workspace-bench clone (must contain src/wsbench).",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "outputs",
        help="Parent of <model>/<lens>/<family>.jsonl. Default: workspace_bench_readouts/outputs.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    scopes = [bool(args.families), bool(args.fast), bool(args.all_families)]
    if sum(scopes) != 1:
        raise SystemExit("Pass exactly one of --families, --fast, or --all.")
    if args.families is not None and not _family_list(args.families):
        raise SystemExit("--families is empty.")
    if len(set(args.lenses)) != len(args.lenses):
        raise SystemExit(f"--lenses values must be unique, got {args.lenses}.")
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0.")


def _family_list(text: str) -> list[str]:
    seen: set[str] = set()
    names: list[str] = []
    for part in text.split(","):
        name = part.strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _require_wsbench(root: Path) -> Path:
    root = root.expanduser().resolve()
    package = root / "src" / "wsbench" / "readplan.py"
    if not package.is_file():
        raise SystemExit(
            f"{root} has no src/wsbench.\n"
            "The checkout at /vol/bitbucket/bhw22/workspace-bench is from October "
            "and cannot be imported. Update that clone, or pass --wsbench-root "
            "to a current one. This script does not pull it."
        )
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def _available_models(root: Path) -> list[str]:
    names = [REFERENCE_MODEL]
    adapted = root / "adapted"
    if not adapted.is_dir():
        return names
    for path in sorted(adapted.iterdir()):
        if (path / "report.json").is_file():
            names.append(path.name)
    return names


def _resolve_subject(root: Path, name: str) -> tuple[str, Path | None, str | None]:
    """Return ``(hf_id, bank_root or None, revision or None)``."""
    if name == REFERENCE_MODEL or name == REFERENCE_HF_ID:
        from wsbench.produce.backend import DEFAULT_REVISION

        return REFERENCE_HF_ID, None, DEFAULT_REVISION
    report_path = root / "adapted" / name / "report.json"
    if not report_path.is_file():
        known = "\n".join(f"  {item}" for item in _available_models(root))
        raise SystemExit(
            f"{name!r} is not a WorkspaceBench model. Gemma-3-12B has no bank.\n"
            f"Available models:\n{known}"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    hf_id = report.get("hf_id")
    if not isinstance(hf_id, str) or not hf_id:
        raise SystemExit(f"{report_path} has no hf_id.")
    revision = report.get("revision")
    if revision is not None and not isinstance(revision, str):
        revision = None
    return hf_id, report_path.parent, revision


def _set_bank_root(bank_root: Path | None) -> None:
    if bank_root is None:
        os.environ.pop("WSB_BANK_ROOT", None)
        return
    os.environ["WSB_BANK_ROOT"] = str(bank_root)


def _select_families(args: argparse.Namespace) -> list[str]:
    from wsbench.readplan import families

    if args.families:
        return _family_list(args.families)
    if args.fast:
        from wsbench.fast import families as fast_families

        return list(fast_families())
    return list(families())


def _plan_specs(family: str, *, fast: bool, limit: int):
    from wsbench.readplan import plan

    specs = plan(family, fast=fast)
    if limit:
        specs = specs[:limit]
    return specs


def _positions_for(spec, rendered) -> list[int]:
    from wsbench.readplan import resolve

    rule = spec.positions
    use_decoded = isinstance(rule, dict) and rule.get("kind") == "fast_of"
    tokens = rendered.decoded if use_decoded else rendered.tokens
    return list(resolve(rule, tokens))


def _load_runtime(hf_id: str, revision: str | None, device: str):
    from wsbench.produce.backend import Backend
    from wsbench.produce.methods import LogitLens
    from wsbench.produce.producer import Producer

    backend = Backend.load(hf_id, device=device, dtype="bfloat16", revision=revision)
    lens_model = jlens.from_hf(backend.model, backend.tokenizer, force_bos=False)
    steerer = Producer(backend=backend, method=LogitLens())
    torch_device = torch.device(device)
    params = _readout_params(lens_model, torch_device)
    return backend, lens_model, steerer, torch_device, params


def _prepare_lenses(hf_id: str, selected: list[str], lens_model, params) -> tuple[list[str], dict[str, str], object | None]:
    """Drop lenses that cannot run on this model. Returns active names, errors, and the fitted lens."""
    errors: dict[str, str] = {}
    active = list(selected)
    fitted = None
    library = [name for name in active if name in ("library_jacobian", "library_logit")]
    if library:
        try:
            filename = _resolve_lens_file(hf_id)
            print(f"Lens file: {LENS_REPO}@{LENS_REVISION}:{filename}")
            fitted = jlens.JacobianLens.from_pretrained(
                LENS_REPO, filename=filename, revision=LENS_REVISION
            )
        except Exception as exc:
            message = _lens_failure(", ".join(library), exc)
            for name in library:
                errors[name] = message
                active.remove(name)
            fitted = None
    attn = [name for name in active if name in ATTN_LENSES]
    if attn:
        try:
            _attention_arch(lens_model, params)
        except Exception as exc:
            message = _lens_failure(", ".join(attn), exc)
            for name in attn:
                errors[name] = message
                active.remove(name)
    return active, errors, fitted


def _score_list(values) -> list[float]:
    return [round(float(value), 6) for value in values]


def _token_row(tokenizer, item_id: str, layer: int, pos: int, site: str, token_ids, scores) -> dict:
    from wsbench.produce.render import display_tokens

    ids = [int(token_id) for token_id in token_ids]
    return {
        "id": item_id,
        "layer": int(layer),
        "pos": int(pos),
        "token": site,
        "tokens": display_tokens(tokenizer, ids),
        "scores": _score_list(scores),
    }


def _forward_item(spec, steerer, lens_model, device: torch.device):
    from wsbench.produce.render import render

    rendered = render(spec, steerer.backend.tokenizer)
    positions = _positions_for(spec, rendered)
    if not positions:
        raise RuntimeError(f"{spec.family}/{spec.id}: the position rule selected no tokens.")
    length = len(rendered)
    absolute = [position % length for position in positions]
    if any(index >= length for index in absolute):
        raise RuntimeError(f"{spec.family}/{spec.id}: a position is outside {length} tokens.")
    ids = torch.tensor(rendered.ids, dtype=torch.long)
    with steerer.steering(spec):
        hidden = _forward_hidden(lens_model._hf_model, ids, device)
    if int(hidden.shape[1]) != length:
        raise RuntimeError(
            f"{spec.family}/{spec.id}: hidden length {int(hidden.shape[1])} != {length} tokens."
        )
    return rendered, positions, absolute, hidden


def _library_rows(
    name: str,
    spec,
    rendered,
    positions: list[int],
    absolute: list[int],
    hidden,
    fitted,
    lens_model,
    params: dict,
    device: torch.device,
) -> list[dict]:
    rows = []
    use_jacobian = name == "library_jacobian"
    for layer in spec.layers:
        if use_jacobian and layer not in set(fitted.source_layers):
            raise RuntimeError(
                f"layer {layer} is not in the fitted source layers {list(fitted.source_layers)}."
            )
        row = layer + 1
        if row >= int(hidden.shape[0]):
            raise RuntimeError(
                f"layer {layer} maps to residual row {row}, but the forward returned {int(hidden.shape[0])} rows."
            )
        residual = torch.as_tensor(hidden[row, absolute, :], dtype=torch.float32, device=device)
        if use_jacobian:
            residual = fitted.transport(residual, layer)
        probs = _lens_probs(residual, params, True)
        values, token_ids = torch.topk(probs, k=TOP_K, dim=-1)
        ids_np = token_ids.detach().cpu().numpy()
        vals_np = values.detach().cpu().numpy()
        for index, pos in enumerate(positions):
            rows.append(
                _token_row(
                    lens_model.tokenizer,
                    spec.id,
                    layer,
                    pos,
                    rendered.decoded[absolute[index]],
                    ids_np[index],
                    vals_np[index],
                )
            )
        del residual, probs
    return rows


def _own_rows(
    names: list[str],
    spec,
    rendered,
    positions: list[int],
    absolute: list[int],
    hidden,
    lens_model,
    params: dict,
    device: torch.device,
) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {name: [] for name in names}
    logit_ids = logit_vals = None
    attn = None
    if "logit" in names:
        logit_ids, logit_vals = _logit_topk_positions(hidden, absolute, TOP_K, device, params)
    attn_names = [name for name in names if name in ATTN_LENSES]
    if attn_names:
        attn, _magnitudes = _ultimate_topk_positions(
            lens_model,
            hidden,
            absolute,
            TOP_K,
            device,
            params,
            [ATTN_LENSES[name] for name in attn_names],
            0,
        )
    n_rows = int(hidden.shape[0])
    for layer in spec.layers:
        row = layer + 1
        if row >= n_rows:
            raise RuntimeError(
                f"layer {layer} maps to residual row {row}, but the forward returned {n_rows} rows."
            )
        for index, pos in enumerate(positions):
            site = rendered.decoded[absolute[index]]
            if logit_ids is not None:
                out["logit"].append(
                    _token_row(
                        lens_model.tokenizer,
                        spec.id,
                        layer,
                        pos,
                        site,
                        logit_ids[index, row],
                        logit_vals[index, row],
                    )
                )
            for name in attn_names:
                top_ids, top_vals = attn[ATTN_LENSES[name]]
                out[name].append(
                    _token_row(
                        lens_model.tokenizer,
                        spec.id,
                        layer,
                        pos,
                        site,
                        top_ids[index, row],
                        top_vals[index, row],
                    )
                )
    return out


def _done_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    from wsbench.readouts import ids_in

    return ids_in(path)


def _write_sidecar(path: Path, lens_name: str, family: str, specs, *, fast: bool) -> None:
    from wsbench import fast as fast_mod
    from wsbench import reads as reads_mod
    from wsbench.readouts import write_sidecar

    layers = sorted({int(layer) for spec in specs for layer in spec.layers})
    meta = {
        "reads": reads_mod.READS,
        "sampling": "tokens10",
        "reader": lens_name,
        "arm": lens_name,
        "layers": layers,
        "plan_sha": reads_mod.fast_plan_sha(family) if fast else reads_mod.plan_sha(family),
    }
    if fast:
        meta["fast"] = fast_mod.VERSION
    write_sidecar(path, **meta)


def _export_family(
    family: str,
    specs,
    lenses: list[str],
    fitted,
    lens_model,
    steerer,
    params: dict,
    device: torch.device,
    output_dir: Path,
    model_name: str,
    *,
    fast: bool,
) -> dict[str, str]:
    from wsbench.readouts import refuse_partner_file, sidecar_path

    errors: dict[str, str] = {}
    paths = {name: output_dir / model_name / name / f"{family}.jsonl" for name in lenses}
    for name, path in paths.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        refuse_partner_file(path, family)
        sidecar_path(path).unlink(missing_ok=True)
    done = {name: _done_ids(path) for name, path in paths.items()}
    handles = {name: path.open("a", encoding="utf-8") for name, path in paths.items()}
    failed: set[str] = set()
    try:
        for index, spec in enumerate(specs, start=1):
            pending = [name for name in lenses if spec.id not in done[name] and name not in failed]
            if not pending:
                continue
            print(
                f"{family} [{index}/{len(specs)}] {spec.id} "
                f"({len(pending)} lens{'es' if len(pending) != 1 else ''})",
                flush=True,
            )
            rendered, positions, absolute, hidden = _forward_item(spec, steerer, lens_model, device)
            own_names = [name for name in pending if name == "logit" or name in ATTN_LENSES]
            own_rows: dict[str, list[dict]] = {}
            groups = [
                [name for name in own_names if name == "logit"],
                [name for name in own_names if name in ATTN_LENSES],
            ]
            for group in groups:
                if not group:
                    continue
                try:
                    own_rows.update(
                        _own_rows(
                            group,
                            spec,
                            rendered,
                            positions,
                            absolute,
                            hidden,
                            lens_model,
                            params,
                            device,
                        )
                    )
                except Exception as exc:
                    message = _lens_failure(", ".join(group), exc)
                    for name in group:
                        errors[f"{name}/{family}"] = message
                        failed.add(name)
            for name in pending:
                if name in failed:
                    continue
                try:
                    if name in ("library_jacobian", "library_logit"):
                        rows = _library_rows(
                            name,
                            spec,
                            rendered,
                            positions,
                            absolute,
                            hidden,
                            fitted,
                            lens_model,
                            params,
                            device,
                        )
                    else:
                        rows = own_rows[name]
                except Exception as exc:
                    errors[f"{name}/{family}"] = _lens_failure(f"{name}/{family}", exc)
                    failed.add(name)
                    continue
                handle = handles[name]
                handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
                handle.flush()
                done[name].add(spec.id)
            del hidden
    finally:
        for handle in handles.values():
            handle.close()
    for name, path in paths.items():
        if name in failed:
            print(f"{name}/{family}: no sidecar (the lens failed; rerun to resume).")
            continue
        _write_sidecar(path, name, family, specs, fast=fast)
        print(f"Wrote {path}")
    return errors


def _write_errors(path: Path, errors: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    skipped = []
    for key, message in errors.items():
        lens, sep, family = key.partition("/")
        row = {"lens": lens, "error": message}
        if sep:
            row["family"] = family
        skipped.append(row)
    path.write_text(
        json.dumps({"skipped": skipped}, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {path}")


def main() -> None:
    args = _build_arg_parser().parse_args()
    _validate_args(args)
    root = _require_wsbench(args.wsbench_root)
    hf_id, bank_root, revision = _resolve_subject(root, args.model)
    _set_bank_root(bank_root)
    families = _select_families(args)
    if not families:
        raise SystemExit("The selected scope has no families.")
    print(f"Model: {args.model} ({hf_id})")
    if bank_root is None:
        print("Banks: evals/ (reference)")
    else:
        print(f"Banks: {bank_root}")
    print(f"Families: {', '.join(families)}")

    model_key = REFERENCE_MODEL if bank_root is None else args.model
    _backend, lens_model, steerer, device, params = _load_runtime(hf_id, revision, args.device)
    active, errors, fitted = _prepare_lenses(hf_id, list(args.lenses), lens_model, params)
    if not active:
        _write_errors(args.output_dir / model_key / "lens_errors.json", errors)
        raise SystemExit("Every selected lens failed before reading.")

    for family in families:
        specs = _plan_specs(family, fast=bool(args.fast), limit=args.limit)
        print(f"{family}: {len(specs)} question(s), lenses {', '.join(active)}")
        errors.update(
            _export_family(
                family,
                specs,
                active,
                fitted,
                lens_model,
                steerer,
                params,
                device,
                args.output_dir,
                model_key,
                fast=bool(args.fast),
            )
        )
    _write_errors(args.output_dir / model_key / "lens_errors.json", errors)
    if errors:
        print(f"{len(errors)} lens error(s). See lens_errors.json.")


if __name__ == "__main__":
    main()
