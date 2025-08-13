from __future__ import annotations
from typing import List, Dict, Any
from pathlib import Path
import yaml
from . import config
from .utils.logger import logger


def _read_yaml(p: Path) -> Dict:
    if not p.exists():
        return {}
    try:
        with p.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        logger.warning(f"Failed reading memory YAML: {e}")
        return {}


def _write_yaml(p: Path, data: Dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def write_knowledge(papers: List[Dict], run_info: Dict[str, Any] | None = None) -> Path:
    if not bool(config.MEMORY_ENABLE):
        return Path(config.MEMORY_FILE)
    kb_path = Path(config.MEMORY_FILE)
    kb = _read_yaml(kb_path)
    kb.setdefault("papers", [])
    kb.setdefault("genes", {})
    kb.setdefault("runs", [])

    # Append papers and update gene counts
    for p in papers:
        entry = {
            "id": p.get("id"),
            "title": p.get("title"),
            "categories": p.get("categories", []),
            "date": p.get("published"),
            "keywords": p.get("keywords", []),
            "genes": p.get("genes", []),
        }
        kb["papers"].append(entry)
        for g in entry.get("genes", []) or []:
            kb["genes"][g] = int(kb["genes"].get(g, 0)) + 1

    if run_info:
        kb["runs"].append(run_info)

    _write_yaml(kb_path, kb)
    logger.info(f"Knowledge base persisted -> {kb_path}")
    return kb_path


def top_genes(k: int | None = None) -> List[str]:
    k = int(k or config.MEMORY_TOPK_RECALL)
    kb = _read_yaml(Path(config.MEMORY_FILE))
    genes = kb.get("genes", {})
    return [g for g, _ in sorted(genes.items(), key=lambda x: x[1], reverse=True)[:k]]


def get_last_run() -> Dict[str, Any]:
    kb = _read_yaml(Path(config.MEMORY_FILE))
    runs = kb.get("runs", []) or []
    return runs[-1] if runs else {}

def get_runs() -> List[Dict[str, Any]]:
    kb = _read_yaml(Path(config.MEMORY_FILE))
    return kb.get("runs", []) or []


def get_controller_state() -> Dict[str, Any]:
    kb = _read_yaml(Path(config.MEMORY_FILE))
    return kb.get("controller", {}) or {}


def set_controller_state(state: Dict[str, Any]) -> Path:
    kb_path = Path(config.MEMORY_FILE)
    kb = _read_yaml(kb_path)
    kb["controller"] = state
    _write_yaml(kb_path, kb)
    logger.info(f"Controller state persisted -> {kb_path}")
    return kb_path

__all__ = [
    "write_knowledge",
    "top_genes",
    "get_last_run",
    "get_runs",
    "get_controller_state",
    "set_controller_state",
]
