from __future__ import annotations
from typing import List, Dict, Tuple
from . import config
from .utils.logger import logger

# Optional dependencies
try:
    from sumy.parsers.plaintext import PlaintextParser
    from sumy.nlp.tokenizers import Tokenizer
    from sumy.summarizers.lex_rank import LexRankSummarizer
except Exception:  # pragma: no cover
    PlaintextParser = None  # type: ignore
    Tokenizer = None  # type: ignore
    LexRankSummarizer = None  # type: ignore

try:
    from rake_nltk import Rake
    import nltk  # for stopwords
except Exception:  # pragma: no cover
    Rake = None  # type: ignore
    nltk = None  # type: ignore

def _ensure_nltk_resources() -> None:
    """Ensure required NLTK resources are available per global config.
    Respects config.NLTK_AUTO_DOWNLOAD and config.NLTK_DATA_DIR. No hardcoding.
    """
    if nltk is None:
        return
    try:
        # Add custom data dir and ensure it exists
        data_dir = config.NLTK_DATA_DIR
        try:
            data_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Directory creation failure should not crash keyword extraction
            pass
        dstr = str(data_dir)
        if dstr not in getattr(nltk, "data").path:
            getattr(nltk, "data").path.append(dstr)

        # Verify/download required resources
        resources = list(config.NLTK_RESOURCES or [])
        for res in resources:
            key = f"corpora/{res}"
            try:
                getattr(nltk, "data").find(key)  # type: ignore[attr-defined]
            except Exception:
                if bool(config.NLTK_AUTO_DOWNLOAD):
                    try:
                        nltk.download(res, download_dir=dstr)  # type: ignore
                        logger.info(f"Downloaded NLTK resource: {res} into {dstr}")
                    except Exception as e:
                        logger.warning(f"NLTK download failed for {res}: {e}")
                else:
                    logger.warning(
                        f"NLTK resource missing: {res}. Set nltk.auto_download=true or pre-install into {dstr}"
                    )
    except Exception as e:
        logger.warning(f"NLTK setup warning: {e}")


def summarize_text(text: str, sentences: int | None = None) -> str:
    sents = sentences or int(config.CONCEPTS_SUMMARY_SENTENCES)
    if not text:
        return ""
    if config.SUMMARIZER_TYPE.lower() == "sumy" and PlaintextParser and Tokenizer and LexRankSummarizer:
        try:
            parser = PlaintextParser.from_string(text, Tokenizer(config.SUMMARIZER_LANG))
            summarizer = LexRankSummarizer()
            summary_sents = summarizer(parser.document, sents)
            return " ".join(str(s) for s in summary_sents)
        except Exception as e:
            logger.warning(f"Sumy summarization failed: {e}")
    # Fallback: first N sentences
    parts = text.split(".")
    return ".".join(parts[:sents]).strip()


def extract_keywords(text: str, max_keywords: int | None = None) -> List[str]:
    k = max_keywords or int(config.CONCEPTS_MAX_KEYWORDS)
    if not text:
        return []
    if Rake is not None:
        try:
            # Ensure required NLTK resources exist based on globals
            _ensure_nltk_resources()
            rake = Rake()
            rake.extract_keywords_from_text(text)
            ranked = rake.get_ranked_phrases()[: k * 2]
            # Normalize and prune
            kws = []
            for p in ranked:
                t = p.strip().lower()
                if len(t) < 3:
                    continue
                kws.append(t)
                if len(kws) >= k:
                    break
            return kws
        except Exception as e:
            logger.warning(f"RAKE extraction failed: {e}")
    # Fallback: simple frequency over words > 3 chars
    import re
    min_len = int(config.FREQ_MIN_WORD_LEN)
    pattern = rf"[A-Za-z][A-Za-z\-]{{{max(0, min_len-1)},}}"
    words = [w.lower() for w in re.findall(pattern, text)]
    from collections import Counter
    most = [w for w, _ in Counter(words).most_common(k)]
    return most


def _extract_genes(text: str) -> List[str]:
    if not text:
        return []
    text_low = text.lower()
    genes: List[str] = []
    for pat in list(config.GENE_PATTERNS or []):
        try:
            p = str(pat).lower()
        except Exception:
            p = ""
        if not p:
            continue
        if p in text_low:
            genes.append(p)
    # Deduplicate preserving order
    return list(dict.fromkeys(genes))


def mine_concepts(papers: List[Dict]) -> Tuple[List[str], List[Dict]]:
    """For each paper, produce a short summary and keywords; return flattened keyword list and per-paper annotations."""
    all_keywords: List[str] = []
    annotated: List[Dict] = []
    for p in papers:
        # Prefer PDF text if available; else title+summary
        body = p.get("pdf_text") or ""
        content = body if body else f"{p.get('title','')}\n\n{p.get('summary','')}"
        summary = summarize_text(content)
        kws = extract_keywords(summary or content)
        genes = _extract_genes((p.get("title", "") + "\n" + (summary or "") + "\n" + (body or "")).strip())
        annotated.append({**p, "summary_extracted": summary, "keywords": kws, "genes": genes})
        all_keywords.extend(kws)
    logger.info(f"Extracted {len(all_keywords)} keywords from {len(papers)} papers")
    return all_keywords, annotated

__all__ = ["summarize_text", "extract_keywords", "mine_concepts"]
