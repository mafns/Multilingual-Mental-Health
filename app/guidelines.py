"""Clinical guideline corpus: loading, chunking and offline lookup.

Three places feed the corpus:
- assets/guidelines/core/*.json   bundled summaries (DSM-5-TR, C-SSRS, APA, WHO mhGAP, PHQ-9/GAD-7, cross-cultural)
- assets/guidelines/sources/      your own licensed source documents (.md, .txt, or .pdf when pypdf is installed)
- assets/protocols/*.md           institutional protocols (kept for backward compatibility)

Every chunk carries a stable guideline_id, so the evaluator can require and verify a citation
for each clinical flag even when the vector index is missing.
"""
import os
import re
import glob
import json
import logging
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("guidelines")

CORE_DIR = os.path.join("assets", "guidelines", "core")
SOURCES_DIR = os.path.join("assets", "guidelines", "sources")
PROTOCOLS_DIR = os.path.join("assets", "protocols")

MAX_CHUNK_CHARS = 1200
TEXT_EXTENSIONS = (".md", ".txt")


def normalize_guideline_id(guideline_id: Optional[str]) -> str:
    return re.sub(r"\s+", "", (guideline_id or "")).strip().upper()


def _slug(name: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "-", name.upper()).strip("-")


def parse_front_matter(raw: str) -> Tuple[Dict[str, str], str]:
    """Reads simple `key: value` front matter between leading `---` lines."""
    meta: Dict[str, str] = {}
    if not raw.startswith("---"):
        return meta, raw
    lines = raw.splitlines()
    for idx, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            for meta_line in lines[1:idx]:
                if ":" in meta_line:
                    key, value = meta_line.split(":", 1)
                    meta[key.strip().lower()] = value.strip().strip("'\"")
            return meta, "\n".join(lines[idx + 1:])
    return {}, raw


def chunk_text(body: str, max_chars: int = MAX_CHUNK_CHARS) -> List[Tuple[str, str]]:
    """Splits a document into (heading, text) chunks along markdown headings and paragraphs."""
    sections: List[Tuple[str, List[str]]] = [("", [])]
    for line in body.splitlines():
        heading = re.match(r"^\s{0,3}#{1,6}\s+(.*)$", line)
        if heading:
            sections.append((heading.group(1).strip(), []))
        else:
            sections[-1][1].append(line)

    chunks: List[Tuple[str, str]] = []
    for heading, lines in sections:
        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in "\n".join(lines).split("\n\n")]
        current = ""
        for para in filter(None, paragraphs):
            if current and len(current) + len(para) + 1 > max_chars:
                chunks.append((heading, current))
                current = ""
            while len(para) > max_chars:
                cut = para.rfind(". ", 0, max_chars)
                cut = cut + 1 if cut > max_chars // 2 else max_chars
                chunks.append((heading, para[:cut].strip()))
                para = para[cut:].strip()
            current = f"{current} {para}".strip()
        if current:
            chunks.append((heading, current))
    return chunks


def _read_document(path: str) -> Optional[str]:
    if path.lower().endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError:
            log.warning("Skipping %s: install pypdf to ingest PDF sources.", path)
            return None
        reader = PdfReader(path)
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _document_entries(path: str, id_prefix: str, default_title: str, default_cluster: str) -> List[Dict[str, Any]]:
    raw = _read_document(path)
    if not raw or not raw.strip():
        return []
    meta, body = parse_front_matter(raw)
    stem = os.path.splitext(os.path.basename(path))[0]
    base_id = normalize_guideline_id(meta.get("guideline_id")) or f"{id_prefix}-{_slug(stem)}"
    title = meta.get("title") or default_title.format(name=os.path.basename(path))
    domains = [d.strip() for d in meta.get("symptom_domains", "").split(",") if d.strip()]

    chunks = chunk_text(body)
    entries = []
    for idx, (heading, text) in enumerate(chunks, start=1):
        entries.append({
            "guideline_id": base_id if len(chunks) == 1 else f"{base_id}-S{idx:02d}",
            "title": f"{title}: {heading}" if heading else title,
            "cluster": meta.get("cluster", default_cluster),
            "symptom_domains": domains,
            "text": text,
            "source": meta.get("source", os.path.basename(path)),
            "source_url": meta.get("source_url", ""),
            "license_note": meta.get("license", ""),
            "origin": os.path.relpath(path),
        })
    return entries


def load_core_entries(core_dir: str = CORE_DIR) -> List[Dict[str, Any]]:
    entries = []
    for path in sorted(glob.glob(os.path.join(core_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for entry in data.get("entries", []):
            entries.append({
                "symptom_domains": [],
                **entry,
                "guideline_id": normalize_guideline_id(entry["guideline_id"]),
                "source": data.get("source", ""),
                "source_url": data.get("source_url", ""),
                "license_note": data.get("license_note", ""),
                "origin": os.path.relpath(path),
            })
    return entries


def load_corpus(
    core_dir: str = CORE_DIR,
    sources_dir: str = SOURCES_DIR,
    protocols_dir: str = PROTOCOLS_DIR,
) -> List[Dict[str, Any]]:
    """Returns every guideline chunk. Later entries never silently overwrite earlier IDs."""
    entries = load_core_entries(core_dir)

    for path in sorted(glob.glob(os.path.join(sources_dir, "**", "*"), recursive=True)):
        if os.path.isfile(path) and path.lower().endswith(TEXT_EXTENSIONS + (".pdf",)) \
                and os.path.basename(path).lower() != "readme.md":
            entries.extend(_document_entries(path, "SRC", "{name}", "general"))

    for path in sorted(glob.glob(os.path.join(protocols_dir, "*.md"))):
        entries.extend(_document_entries(path, "INST", "Institutional Protocol: {name}", "behavior_coping"))

    seen: Dict[str, str] = {}
    unique = []
    for entry in entries:
        gid = entry["guideline_id"]
        if gid in seen:
            log.warning("Duplicate guideline_id %s in %s (already defined in %s); skipping.",
                        gid, entry["origin"], seen[gid])
            continue
        seen[gid] = entry["origin"]
        unique.append(entry)
    return unique


@lru_cache(maxsize=1)
def _registry() -> Dict[str, Dict[str, Any]]:
    return {entry["guideline_id"]: entry for entry in load_corpus()}


def reload_registry() -> None:
    _registry.cache_clear()


def get_guideline(guideline_id: Optional[str]) -> Optional[Dict[str, Any]]:
    return _registry().get(normalize_guideline_id(guideline_id))


def all_guidelines() -> List[Dict[str, Any]]:
    return list(_registry().values())


_TOKEN_RE = re.compile(r"[a-z0-9']+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "be",
    "i", "my", "me", "it", "that", "this", "as", "at", "by", "from", "not", "no", "have", "has",
}


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


def lexical_search(query_text: str, top_k: int = 4, entries: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Keyword-overlap retrieval used when the vector index or embedding model is unavailable."""
    query = set(tokenize(query_text))
    if not query:
        return []
    scored = []
    for entry in entries if entries is not None else all_guidelines():
        doc = set(tokenize(f"{entry['title']} {entry['text']}"))
        overlap = len(query & doc)
        if overlap:
            scored.append((overlap / len(query), entry))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [{**entry, "score": round(score, 3)} for score, entry in scored[:top_k]]
