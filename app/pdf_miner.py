from __future__ import annotations
from typing import Optional
from pathlib import Path
import io
import re
import requests
from . import config
from .utils.logger import logger

# Optional PDF parsers
try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore

try:
    # Fallback to pdfminer.six if available
    from pdfminer.high_level import extract_text  # type: ignore
except Exception:  # pragma: no cover
    extract_text = None  # type: ignore


def _find_pdf_url(links: list[str] | None, entry_id: str | None) -> Optional[str]:
    if links:
        for l in links:
            if l.endswith(".pdf"):
                return l
    if entry_id:
        # entry_id may look like 'http://arxiv.org/abs/YYMM.NNNNNvX'
        m = re.search(r"arxiv\.org/(abs|pdf)/([0-9]{4}\.[0-9]{5})(v\d+)?", entry_id)
        if m:
            return f"https://arxiv.org/pdf/{m.group(2)}.pdf"
    return None


def _download_bytes(url: str) -> Optional[bytes]:
    try:
        resp = requests.get(url, timeout=int(config.LLM_TIMEOUT))  # reuse general timeout
        if resp.status_code == 200:
            return resp.content
    except Exception as e:  # pragma: no cover
        logger.warning(f"PDF download failed: {e}")
    return None


def _parse_pdf_bytes(data: bytes) -> str:
    # Prefer pypdf
    if PdfReader is not None:
        try:
            with io.BytesIO(data) as bio:
                rdr = PdfReader(bio)
                texts: list[str] = []
                for page in rdr.pages:
                    try:
                        texts.append(page.extract_text() or "")
                    except Exception:
                        continue
                return "\n".join(texts)
        except Exception as e:
            logger.debug(f"pypdf parse failed: {e}")
    # Fallback: pdfminer.six
    if extract_text is not None:
        try:
            with io.BytesIO(data) as bio:
                tmp = Path(config.RUN_DIR) / "_tmp_pdf.pdf"
                tmp.write_bytes(bio.read())
                try:
                    return extract_text(str(tmp)) or ""
                finally:
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
        except Exception as e:  # pragma: no cover
            logger.debug(f"pdfminer parse failed: {e}")
    return ""


def extract_pdf_text(links: list[str] | None, entry_id: str | None) -> str:
    if not bool(config.ARXIV_PARSE_PDFS):
        return ""
    url = _find_pdf_url(links or [], entry_id or "")
    if not url:
        return ""
    data = _download_bytes(url)
    if not data:
        return ""
    text = _parse_pdf_bytes(data)
    if not text:
        return ""
    # Truncate to configured limit (approximate tokens by characters)
    limit = int(config.KB_MAX_TOKENS_PER_PAPER)
    return text[:limit]

__all__ = ["extract_pdf_text"]
