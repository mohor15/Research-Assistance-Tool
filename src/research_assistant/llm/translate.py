"""On-demand English -> Japanese translation of generated content, via the
same local Ollama model the agents use. Results are cached in memory so each
distinct text is translated once per server process. Any failure falls back
to the original English text (never raises into the UI)."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Dict, List

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a professional financial translator (English to Japanese) for an investment-bank "
    "research newsletter. Translate each input faithfully into natural, formal business Japanese. "
    "Keep company names, product names, tickers, numbers, dates, URLs and Markdown syntax "
    "(**bold**, _italic_, [text](url)) exactly as they are. Never add or omit information. "
    "Return exactly one translation per input, in the same order."
)
_CHUNK = 8
_MARKER_RE = re.compile(r"^(#{1,3} |> - |> |- )")
_JA_RE = re.compile(r"[぀-ヿ一-鿿]")

_cache: Dict[str, str] = {}
_lock = threading.Lock()


class _Translations(BaseModel):
    translations: List[str]


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _translate_chunk(client, texts: List[str]) -> List[str]:
    prompt = "Translate these items:\n" + "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
    try:
        result = client.generate_structured(system=_SYSTEM, prompt=prompt, schema=_Translations)
    except Exception:
        logger.exception("translate: LLM call failed; returning originals")
        return texts
    out = result.translations
    return out if len(out) == len(texts) else texts


def translate_texts(client, texts: List[str]) -> List[str]:
    """Translate `texts` to Japanese, preserving order. Cached; blank and
    already-Japanese strings pass through untouched."""
    results: List[str] = list(texts)
    pending: List[int] = []
    with _lock:
        for i, text in enumerate(texts):
            if not text.strip() or _JA_RE.search(text):
                continue
            hit = _cache.get(_key(text))
            if hit is not None:
                results[i] = hit
            else:
                pending.append(i)
    for start in range(0, len(pending), _CHUNK):
        idx = pending[start:start + _CHUNK]
        translated = _translate_chunk(client, [texts[i] for i in idx])
        with _lock:
            for i, ja in zip(idx, translated):
                results[i] = ja
                if ja != texts[i]:
                    _cache[_key(texts[i])] = ja
    return results


def translate_markdown(client, markdown: str) -> str:
    """Translate a newsletter Markdown document line by line, keeping each
    line's structural marker (#, -, >) so the PDF/Markdown renderers still work."""
    lines = markdown.split("\n")
    prefixes, bodies = [], []
    for line in lines:
        m = _MARKER_RE.match(line.strip())
        prefixes.append(m.group(1) if m else "")
        bodies.append(line.strip()[len(m.group(1)):] if m else line.strip())
    targets = [i for i, b in enumerate(bodies) if b]
    translated = translate_texts(client, [bodies[i] for i in targets])
    for i, ja in zip(targets, translated):
        bodies[i] = ja
    return "\n".join(p + b for p, b in zip(prefixes, bodies))
