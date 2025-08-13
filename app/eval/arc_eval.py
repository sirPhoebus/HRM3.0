from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import torch
from .. import config
from ..utils.logger import logger
from ..data.arc import build_context_from_train_pairs, build_test_prompt, _load_index_ids_for_mode


def _load_consolidated(file_name: str) -> Dict[str, Any]:
    root = Path(config.ARC_DATA_DIR)
    fp = (root / file_name).resolve()
    if not fp.exists():
        logger.warning(f"ARC file not found: {fp}")
        return {}


def _load_from_directory(mode: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Build consolidated-like dicts from per-task JSON files in configured subdir, filtered by index if provided
    root = Path(config.ARC_DATA_DIR)
    sub = config.ARC_TRAIN_SUBDIR if str(mode).lower() == "training" else config.ARC_EVAL_SUBDIR
    d = (root / sub).resolve()
    challenges: Dict[str, Any] = {}
    solutions: Dict[str, Any] = {}
    if not d.exists():
        logger.warning(f"ARC eval dir not found: {d}")
        return challenges, solutions
    files = sorted(d.glob("*.json"))
    idx_ids = _load_index_ids_for_mode(mode)
    if idx_ids is not None:
        files = [fp for fp in files if fp.stem in idx_ids]
    if bool(config.ARC_SHUFFLE):
        import random as _rnd
        _rnd.shuffle(files)
    files = files[: int(config.ARC_MAX_TASKS)]
    for fp in files:
        tid = fp.stem
        try:
            with fp.open("r", encoding="utf-8") as f:
                task = json.load(f)
        except Exception as e:
            logger.warning(f"ARC eval skip {fp}: {e}")
            continue
        # Normalize to consolidated shape: challenges[tid] has train + test (inputs only)
        # solutions[tid] has test (outputs) when present
        train_pairs = task.get("train", []) or []
        test_list = task.get("test", []) or []
        chal_test: List[Any] = []
        sol_test: List[Any] = []
        for item in test_list:
            if isinstance(item, dict):
                chal_test.append({"input": item.get("input")})
                if "output" in item and item.get("output") is not None:
                    sol_test.append(item.get("output"))
            else:
                chal_test.append(item)
        challenges[tid] = {"id": tid, "train": train_pairs, "test": chal_test}
        if sol_test:
            solutions[tid] = {"id": tid, "test": sol_test}
    return challenges, solutions
    try:
        with fp.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"Failed to parse ARC file {fp}: {e}")
        return {}
    if isinstance(data, dict):
        return data
    if isinstance(data, list):
        # list of {id, train, test}
        out: Dict[str, Any] = {}
        for i, item in enumerate(data):
            tid = str(item.get("id", f"task_{i}"))
            out[tid] = item
        return out
    logger.warning(f"Unexpected ARC file structure at {fp}")
    return {}


def _inverse_token_to_color(tok: int) -> int:
    base = int(config.ARC_TOKEN_BASE_ID)
    vocab = int(config.ARC_COLOR_VOCAB)
    return int((tok - base) % max(1, vocab))


def _parse_dims_from_header(tokens: List[int]) -> Tuple[int, int, int]:
    # returns (h, w, consumed)
    dim_base = int(config.ARC_DIM_TOKEN_BASE_ID)
    vmax = int(config.ARC_DIM_MAX)
    if len(tokens) < 2:
        return 0, 0, 0
    h = tokens[0] - dim_base
    w = tokens[1] - dim_base
    if 1 <= h <= vmax and 1 <= w <= vmax:
        return int(h), int(w), 2
    return 0, 0, 0


def _reshape_colors(colors: List[int], target_hw: Tuple[int, int] | None) -> List[List[int]]:
    if target_hw:
        h, w = target_hw
        need = h * w
        pad_color = 0
        seq = (colors + [pad_color] * max(0, need - len(colors)))[: need]
        grid = [seq[i * w : (i + 1) * w] for i in range(h)]
        return grid
    # heuristic: prefer close-to-square dims within ARC_DIM_MAX
    vmax = int(config.ARC_DIM_MAX)
    L = max(1, len(colors))
    best = None
    best_score = (10**9, 10**9)  # leftover, |h-w|
    for h in range(1, vmax + 1):
        for w in range(1, vmax + 1):
            area = h * w
            if area <= 0 or area > L:
                continue
            leftover = L - area
            score = (leftover, abs(h - w))
            if score < best_score:
                best_score = score
                best = (h, w)
    if best is None:
        best = (1, L)
    h, w = best
    need = h * w
    seq = colors[: need]
    return [seq[i * w : (i + 1) * w] for i in range(h)]


def _tokens_to_grid(tokens: List[int], gt_hw: Tuple[int, int] | None) -> List[List[int]]:
    # strip at EOS and remove specials
    eos = int(config.ARC_EOS_ID)
    base = int(config.ARC_TOKEN_BASE_ID)
    upper = base + int(config.ARC_COLOR_VOCAB)
    if eos in tokens:
        tokens = tokens[: tokens.index(eos)]
    # optional header
    h = w = consumed = 0
    if bool(config.ARC_OUTPUT_HEADER):
        h, w, consumed = _parse_dims_from_header(tokens)
    body = tokens[consumed:]
    color_tokens = [t for t in body if base <= t < upper]
    colors = [_inverse_token_to_color(t) for t in color_tokens]
    if h > 0 and w > 0:
        return _reshape_colors(colors, (h, w))
    return _reshape_colors(colors, gt_hw)


def _sample_next(logits: torch.Tensor, tau: float) -> int:
    # logits: [V]
    if tau and tau > 0.0:
        probs = torch.softmax(logits / float(tau), dim=-1)
        idx = torch.multinomial(probs, num_samples=1).item()
        return int(idx)
    return int(torch.argmax(logits).item())


def _generate_tokens(model, ctx_tokens: List[int], max_new: int, device: torch.device, tau: float) -> List[int]:
    pad = int(config.PAD_ID)
    T = int(config.TRAIN_SEQ_LEN)
    V = int(config.VOCAB_SIZE)
    seq = list(ctx_tokens)
    with torch.no_grad():
        for _ in range(max_new):
            x = seq[-T:]
            x_tensor = torch.tensor([x], dtype=torch.long, device=device)
            logits = model(x_tensor)[0, -1, :]
            tok = _sample_next(logits, tau)
            seq.append(tok)
            if tok == int(config.ARC_EOS_ID):
                break
    return seq[len(ctx_tokens):]


def _eval_single(model, train_pairs: List[Dict[str, Any]], test_inp: List[List[int]], gt_out: List[List[int]] | None, device: torch.device) -> Dict[str, Any]:
    ctx = build_context_from_train_pairs(train_pairs)
    prompt = build_test_prompt(test_inp)
    input_tokens = ctx + prompt
    max_gen = int(config.ARC_DECODE_MAX_TOKENS)
    tau = float(config.ARC_SAMPLING_TAU)
    # Trial 1: greedy
    gen1 = _generate_tokens(model, input_tokens, max_gen, device, tau=0.0)
    grid1 = _tokens_to_grid(gen1, (len(gt_out), len(gt_out[0])) if gt_out else None)
    success1 = gt_out is not None and grid1 == gt_out
    # Trial 2: sampling if tau>0 else copy greedy
    gen2 = _generate_tokens(model, input_tokens, max_gen, device, tau=tau if tau > 0 else 0.0)
    grid2 = _tokens_to_grid(gen2, (len(gt_out), len(gt_out[0])) if gt_out else None)
    success2 = gt_out is not None and grid2 == gt_out
    success = bool(success1 or success2)
    pred = grid1 if success1 else (grid2 if success2 else grid1)
    return {"success": success, "pred": pred, "trial1_match": bool(success1), "trial2_match": bool(success2)}


def evaluate_arc(model) -> Dict[str, Any]:
    """
    Evaluate model on consolidated ARC evaluation files with two trials per test input.
    Returns summary metrics and per-task results if requested.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    model.to(device)

    # choose files
    mode = str(config.ARC_MODE).lower()
    if mode == "training" and bool(config.ARC_USE_TEST_AS_TRAIN):
        challenges_file = str(config.ARC_TRAIN_FILE)
        solutions_file = str(config.ARC_TRAIN_SOL_FILE)
        index_mode = "training"
    else:
        challenges_file = str(config.ARC_EVAL_FILE)
        solutions_file = str(config.ARC_EVAL_SOL_FILE)
        index_mode = "evaluation"

    # Try consolidated files first
    challenges = _load_consolidated(challenges_file)
    solutions = _load_consolidated(solutions_file)

    # Fallback: build from per-file directories if consolidated are absent/empty
    if not challenges:
        ch2, sol2 = _load_from_directory(index_mode)
        challenges = ch2
        # prefer separate solutions if provided, else use whatever we could infer per file
        solutions = sol2

    # Optional: index-based filtering even for consolidated files
    ids_all = list(challenges.keys())
    idx_ids = _load_index_ids_for_mode(index_mode)
    if idx_ids is not None:
        ids_all = [tid for tid in ids_all if tid in idx_ids]
    # Shuffle and cap
    if bool(config.ARC_SHUFFLE):
        import random as _rnd
        _rnd.shuffle(ids_all)
    ids = ids_all[: int(config.ARC_MAX_TASKS)]

    total = 0
    correct = 0
    results: Dict[str, Any] = {}

    for tid in ids:
        task = challenges.get(tid, {})
        sols = solutions.get(tid, {})
        train_pairs = task.get("train", []) or []
        test_list = task.get("test", []) or []
        gt_list = sols.get("test", []) or []
        task_ok = True
        task_preds: List[List[List[int]]] = []
        task_matches: List[bool] = []
        for i, test_item in enumerate(test_list):
            gt = gt_list[i] if i < len(gt_list) else None
            out = _eval_single(model, train_pairs, test_item.get("input") if isinstance(test_item, dict) else test_item, gt, device)
            task_preds.append(out["pred"])
            task_matches.append(bool(out["success"]))
            total += 1
            if out["success"]:
                correct += 1
            else:
                task_ok = False
        results[tid] = {"ok": task_ok, "matches": task_matches}
        if bool(config.ARC_LOG_PER_TASK):
            logger.info(f"ARC eval task {tid}: ok={task_ok}, matches={task_matches}")

    acc = float(correct) / float(total) if total > 0 else 0.0
    summary = {"total": total, "correct": correct, "accuracy": acc, "results": results}
    logger.info(f"ARC evaluation: accuracy={acc:.4f} ({correct}/{total})")
    return summary


__all__ = ["evaluate_arc"]
