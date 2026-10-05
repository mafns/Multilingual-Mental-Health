"""Enforces that every clinical flag cites a real guideline with a supporting excerpt.

The evaluator LLM is asked for guideline_id and evidence_citation, but it can invent IDs or
paraphrase loosely. ground_citation() checks both against the guideline corpus and repairs them:
- verified:              the ID exists and the citation is supported by that guideline's text
- excerpt_substituted:   the ID exists but the citation is not; the guideline's own text is quoted instead
- guideline_reassigned:  the ID is unknown; the best retrieved (or default) guideline for the symptom domain is used
"""
import re
from typing import Any, Callable, Dict, List, Optional

from app.guidelines import get_guideline, normalize_guideline_id, tokenize

CitationStatus = str  # "verified" | "excerpt_substituted" | "guideline_reassigned"

# Always present in the bundled corpus, so a flag can never end up without a citation.
DOMAIN_DEFAULTS = {
    "risk": "CSSRS-LVL-1-PASSIVE",
    "affective": "DSM5-MDD-CRIT-A",
    "somatic": "CROSS-CULT-SOMATIZATION",
    "functional": "APA-SEV-IMPAIRMENT",
    "resource": "APA-PROTECTIVE-FACTORS",
}
URGENT_RISK_DEFAULT = "CSSRS-LVL-2-ACTIVE-NO-INTENT"
MAX_EXCERPT_CHARS = 400
SUPPORT_THRESHOLD = 0.6


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.;:!?])\s+", text or "") if s.strip()]


def citation_supported(citation: str, guideline_text: str) -> bool:
    """True when the citation is a quote of, or closely paraphrases, the guideline text."""
    citation = (citation or "").strip()
    if not citation:
        return False
    if citation.lower().strip(" .\"'") in (guideline_text or "").lower():
        return True
    cited = set(tokenize(citation))
    if len(cited) < 3:
        return False
    return len(cited & set(tokenize(guideline_text))) / len(cited) >= SUPPORT_THRESHOLD


def best_excerpt(guideline_text: str, query: str) -> str:
    """Returns the guideline sentence(s) most relevant to the query, capped in length."""
    text = (guideline_text or "").strip()
    if len(text) <= MAX_EXCERPT_CHARS:
        return text
    query_tokens = set(tokenize(query))
    sentences = _sentences(text)
    ranked = sorted(
        range(len(sentences)),
        key=lambda i: (-len(query_tokens & set(tokenize(sentences[i]))), i),
    )
    excerpt = sentences[ranked[0]]
    for i in ranked[1:]:
        if len(excerpt) + len(sentences[i]) + 1 > MAX_EXCERPT_CHARS:
            break
        excerpt = f"{excerpt} {sentences[i]}"
    return excerpt[:MAX_EXCERPT_CHARS]


def _fits_domain(guideline: Dict[str, Any], symptom_domain: str) -> bool:
    domains = guideline.get("symptom_domains") or []
    if symptom_domain == "risk":
        # A risk flag must cite a guideline that actually covers suicide or self-harm risk.
        return "risk" in domains
    return not domains or symptom_domain in domains


def ground_citation(
    guideline_id: Optional[str],
    evidence_citation: Optional[str],
    symptom_domain: str,
    safety_risk: str,
    context: str,
    evidence_hits: List[Dict[str, Any]],
    search: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Returns guideline_id, evidence_citation, guideline_title, guideline_source and citation_status."""
    hits_by_id = {normalize_guideline_id(h.get("guideline_id")): h for h in evidence_hits}
    gid = normalize_guideline_id(guideline_id)
    guideline = get_guideline(gid) or hits_by_id.get(gid)

    if guideline is not None:
        if citation_supported(evidence_citation, guideline["text"]):
            status, citation = "verified", evidence_citation.strip()
        else:
            status = "excerpt_substituted"
            citation = best_excerpt(guideline["text"], f"{evidence_citation or ''} {context}")
    else:
        candidates = list(evidence_hits)
        if search is not None and context.strip():
            candidates += search(context)
        guideline = next((c for c in candidates if _fits_domain(c, symptom_domain)), None)
        if guideline is None:
            default_id = URGENT_RISK_DEFAULT if symptom_domain == "risk" and safety_risk == "urgent" \
                else DOMAIN_DEFAULTS.get(symptom_domain, "APA-SEV-IMPAIRMENT")
            guideline = get_guideline(default_id)
        status = "guideline_reassigned"
        citation = best_excerpt(guideline["text"], f"{evidence_citation or ''} {context}")

    return {
        "guideline_id": normalize_guideline_id(guideline["guideline_id"]),
        "evidence_citation": citation,
        "guideline_title": guideline.get("title"),
        "guideline_source": guideline.get("source") or None,
        "citation_status": status,
    }
