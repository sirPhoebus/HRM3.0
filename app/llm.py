from __future__ import annotations
import json
from typing import Dict, List, Tuple
from pathlib import Path
import requests
from . import config
from .utils.logger import logger


def _safe_changes(obj) -> Dict:
    """
    Validate and coerce a nested changes dict to the expected schema:
    { section: { key: {op: set|inc|mul, to|by|factor: number|str} } }
    """
    out: Dict = {}
    if not isinstance(obj, dict):
        return out
    for section, sect_changes in obj.items():
        if not isinstance(sect_changes, dict):
            continue
        for key, spec in sect_changes.items():
            if not isinstance(spec, dict):
                continue
            op = spec.get("op", "set")
            if op not in ("set", "inc", "mul"):
                op = "set"
            leaf = {"op": op}
            if op == "set":
                leaf["to"] = spec.get("to")
            elif op == "inc":
                leaf["by"] = spec.get("by", 1)
            elif op == "mul":
                # accept either factor or by
                leaf["factor"] = spec.get("factor", spec.get("by", 1))
            out.setdefault(section, {})[key] = leaf
    return out

def _extract_json_from_text(text: str) -> str:
    """Extract a JSON object/array from a possibly fenced string."""
    txt = (text or "").strip()
    if txt.startswith("```"):
        # Remove leading and trailing code fences, keep inner
        parts = txt.split("```")
        if len(parts) >= 3:
            inner = "```".join(parts[1:-1]).lstrip()
            # Drop optional language tag (e.g., 'json') on the first inner line
            if "\n" in inner and inner.splitlines()[0].strip().isalpha():
                inner = "\n".join(inner.splitlines()[1:])
            txt = inner.strip()
    # Narrow to the JSON segment if extra prose remains
    start_obj = txt.find("{")
    start_arr = txt.find("[")
    starts = [p for p in (start_obj, start_arr) if p != -1]
    if starts:
        start = min(starts)
        txt = txt[start:]
        end_obj = txt.rfind("}")
        end_arr = txt.rfind("]")
        end = max(end_obj, end_arr)
        if end != -1:
            txt = txt[: end + 1]
    return txt

def propose_with_llm(keywords: List[str]) -> Tuple[Dict, List[str]]:
    """
    Use a local OpenAI-compatible API to generate proposal changes from keywords.
    Returns (changes_dict, hits_list). Never raises; logs and returns empty on failure.
    """
    if not config.LLM_ENABLE:
        return {}, []

    url = config.LLM_API_URL
    system_msg = config.LLM_SYSTEM_PROMPT

    # Provide context to help the LLM map to our evolution rules
    rules_summary = []
    for trig, rule in (config.EVOLVE_RULES or {}).items():
        pretty = []
        for section, sect_changes in (rule or {}).items():
            for key, spec in (sect_changes or {}).items():
                pretty.append(f"{section}.{key}:{spec}")
        rules_summary.append(f"- trigger='{trig}': changes=\n  " + "\n  ".join(pretty))
    rules_text = "\n".join(rules_summary) if rules_summary else "(no predefined rules)"

    user_prompt = (
        "You are an assistant that proposes architecture/training config updates for a hierarchical Transformer with ACT.\n"
        "Input keywords (unordered, noisy):\n" + ", ".join(keywords[: config.LLM_KEYWORDS_LIMIT]) + "\n\n"
        "Predefined rule triggers and their changes (if any):\n" + rules_text + "\n\n"
        "Task: Propose up to " + str(config.EVOLVE_MAX_CHANGES) + " impactful changes that improve reasoning, attention, context, or halting.\n"
        "Only use keys present in our config sections: 'model', 'act', 'training'.\n"
        "Allowed ops: set, inc, mul.\n"
        "Output STRICT JSON with keys: {\"changes\": {section: {key: {op, to|by|factor}}}, \"hits\": [trigger_strings]}.\n"
        "Do not include any extra text besides the JSON."
    )

    payload = {
        "model": config.LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
        "stream": False,
    }

    headers = {"Content-Type": "application/json"}
    try:
        resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=config.LLM_TIMEOUT)
        resp.raise_for_status()
        # Try JSON first, fall back to raw text
        try:
            data = resp.json()
            raw = None
        except json.JSONDecodeError:
            data = {}
            raw = resp.text

        parsed = {}
        # If server already returned our schema at top-level
        if isinstance(data, dict) and ("changes" in data or "hits" in data):
            parsed = data
        else:
            content = (
                data.get("choices", [{}])[0].get("message", {}).get("content")
                if isinstance(data, dict) else None
            )
            if isinstance(content, dict):
                parsed = content
            else:
                text_source = content if isinstance(content, str) else (raw or "")
                # Persist raw text for debugging
                try:
                    out_dir = Path(getattr(config, "CURRENT_ITER_DIR", config.RUN_DIR) or config.RUN_DIR)
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / config.LLM_RAW_FILE).write_text(text_source, encoding="utf-8")
                except Exception:
                    pass
                txt = _extract_json_from_text(text_source)
                parsed = json.loads(txt)
        # Persist parsed output
        try:
            out_dir = Path(getattr(config, "CURRENT_ITER_DIR", config.RUN_DIR) or config.RUN_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / config.LLM_PARSED_FILE).write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        except Exception:
            pass
        changes = _safe_changes(parsed.get("changes", {}))
        hits = parsed.get("hits", []) if isinstance(parsed.get("hits", []), list) else []
        return changes, hits
    except Exception as e:
        # On error, persist diagnostic info if available
        try:
            out_dir = Path(getattr(config, "CURRENT_ITER_DIR", config.RUN_DIR) or config.RUN_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / config.LLM_ERROR_FILE).write_text(str(e), encoding="utf-8")
        except Exception:
            pass
        logger.warning(f"LLM proposal failed: {e}")
        return {}, []
