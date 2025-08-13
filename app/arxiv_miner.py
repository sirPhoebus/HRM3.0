from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
from typing import List, Dict
import arxiv
from . import config
from .utils.logger import logger
from .pdf_miner import extract_pdf_text


def fetch_recent_papers() -> List[Dict]:
    """
    Fetch recent arXiv papers based on globals in `config`.
    Returns a list of dicts with fields: id, title, summary, authors, published, categories, links.
    """
    # Per-run cache
    cache_path = Path(config.RUN_DIR) / config.ARXIV_PAPERS_FILE
    if bool(getattr(config, "ARXIV_CACHE_PER_RUN", False)) and cache_path.exists():
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                cached = json.load(f)
            logger.info(f"Using cached arXiv papers -> {cache_path}")
            return cached if isinstance(cached, list) else []
        except Exception as e:
            logger.warning(f"Failed to read arXiv cache, refetching: {e}")
    logger.info(
        f"arXiv search config: query='{config.ARXIV_QUERY}', max_results={int(config.ARXIV_MAX_RESULTS)}, max_days={int(config.ARXIV_MAX_DAYS)}"
    )
    search = arxiv.Search(
        query=config.ARXIV_QUERY,
        max_results=config.ARXIV_MAX_RESULTS,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    results: List[Dict] = []
    try:
        now = dt.datetime.utcnow().replace(tzinfo=dt.timezone.utc)
        min_time = now - dt.timedelta(days=int(config.ARXIV_MAX_DAYS))
        logger.info("Issuing arXiv request and filtering by publication time window")
        for result in arxiv.Client().results(search):
            if result.published is not None and result.published < min_time:
                continue
            links = [l.href for l in result.links] if result.links else []
            pdf_text = extract_pdf_text(links, result.entry_id)
            results.append(
                {
                    "id": result.entry_id,
                    "title": result.title or "",
                    "summary": result.summary or "",
                    "authors": [a.name for a in result.authors] if result.authors else [],
                    "published": result.published.isoformat() if result.published else None,
                    "categories": list(result.categories) if result.categories else [],
                    "links": links,
                    "pdf_text": pdf_text,
                }
            )
    except Exception as e:
        logger.exception(f"arXiv fetch failed: {e}")
    logger.info(f"Fetched {len(results)} recent arXiv papers")
    # Save cache for this run
    try:
        if bool(getattr(config, "ARXIV_CACHE_PER_RUN", False)):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to write arXiv cache: {e}")
    return results

__all__ = ["fetch_recent_papers"]
