"""Offline tests for the guideline corpus, Qdrant ingestion and citation enforcement.

Run with: python -m pytest tests
The embedding model is replaced by a deterministic hashing embedder, so no network is needed.
"""
import hashlib
import importlib
import os

import numpy as np
import pytest

from app import guidelines
from app.citations import DOMAIN_DEFAULTS, URGENT_RISK_DEFAULT, citation_supported, ground_citation


class HashEmbedder:
    """Bag-of-words hashing embedder standing in for FastEmbed in tests."""
    dim = 1024

    def embed(self, texts, batch_size=None):
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for token in guidelines.tokenize(text):
                vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = np.linalg.norm(vec)
            yield vec / norm if norm else vec


def test_core_corpus_has_unique_ids_and_required_fields():
    entries = guidelines.load_core_entries()
    ids = [e["guideline_id"] for e in entries]
    assert len(ids) == len(set(ids))
    for entry in entries:
        assert entry["title"] and entry["text"] and entry["source"]
        assert entry["cluster"] in {"trauma_stressor", "affect_mood", "behavior_coping", "somatic"}


def test_domain_defaults_exist_in_corpus():
    for gid in list(DOMAIN_DEFAULTS.values()) + [URGENT_RISK_DEFAULT]:
        assert guidelines.get_guideline(gid) is not None, gid


def test_source_documents_are_chunked_with_front_matter(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "README.md").write_text("ignored")
    long_para = " ".join(["Persistent low mood with loss of interest."] * 40)
    (sources / "mdd.md").write_text(
        "---\nguideline_id: dsm5tr-mdd-full\ntitle: MDD full text\ncluster: affect_mood\n"
        "symptom_domains: affective, risk\n---\n# Criterion A\n" + long_para + "\n\n# Criterion B\nImpairment.\n",
        encoding="utf-8",
    )
    protocols = tmp_path / "protocols"
    protocols.mkdir()
    (protocols / "safety_plan.md").write_text("Call the on-call psychiatrist for any urgent flag.")

    corpus = guidelines.load_corpus(core_dir=str(tmp_path / "none"), sources_dir=str(sources),
                                    protocols_dir=str(protocols))
    ids = [e["guideline_id"] for e in corpus]
    assert ids[0] == "DSM5TR-MDD-FULL-S01"
    assert "INST-SAFETY-PLAN" in ids
    assert all(len(e["text"]) <= guidelines.MAX_CHUNK_CHARS for e in corpus)
    mdd = [e for e in corpus if e["guideline_id"].startswith("DSM5TR")]
    assert len(mdd) >= 3
    assert mdd[-1]["title"] == "MDD full text: Criterion B"
    assert mdd[0]["symptom_domains"] == ["affective", "risk"]


def test_citation_supported():
    text = guidelines.get_guideline("CSSRS-LVL-1-PASSIVE")["text"]
    assert citation_supported("wish to be dead or not alive anymore", text)
    assert not citation_supported("Patient reports chronic back pain after a car accident", text)
    assert not citation_supported("", text)


def test_ground_citation_verified_and_substituted():
    verified = ground_citation("cssrs-lvl-1-passive", "a wish to be dead or not alive anymore", "risk",
                               "review", "I wish I could sleep and not wake up", [])
    assert verified["citation_status"] == "verified"
    assert verified["guideline_id"] == "CSSRS-LVL-1-PASSIVE"
    assert verified["guideline_title"]

    substituted = ground_citation("DSM5-GAD-CRIT", "made up criterion about astrology", "affective",
                                  "none", "worried all the time cannot control worry", [])
    assert substituted["citation_status"] == "excerpt_substituted"
    assert substituted["evidence_citation"] in guidelines.get_guideline("DSM5-GAD-CRIT")["text"]


def test_ground_citation_reassigns_invented_id_by_domain():
    hits = [guidelines.get_guideline("DSM5-GAD-CRIT"), guidelines.get_guideline("CSSRS-LVL-4-PLAN-INTENT")]
    risk = ground_citation("DSM-99-FAKE", "", "risk", "urgent", "I have a plan to end it", hits)
    assert risk["citation_status"] == "guideline_reassigned"
    assert risk["guideline_id"] == "CSSRS-LVL-4-PLAN-INTENT"  # GAD skipped: it does not cover risk

    fallback = ground_citation("", None, "risk", "urgent", "", [])
    assert fallback["guideline_id"] == URGENT_RISK_DEFAULT
    assert fallback["evidence_citation"]

    resource = ground_citation(None, None, "resource", "none", "", [])
    assert resource["guideline_id"] == "APA-PROTECTIVE-FACTORS"


@pytest.fixture
def rag_env(tmp_path, monkeypatch):
    import app.knowledge_base as kb
    import app.rag_ingest as ingest
    storage = str(tmp_path / "qdrant_db")
    monkeypatch.setenv("RAG_STORAGE_DIR", storage)
    kb = importlib.reload(kb)
    ingest = importlib.reload(ingest)
    monkeypatch.setattr(kb, "load_embedding_model", lambda name=None: HashEmbedder())
    yield kb, ingest, storage
    if kb._client is not None:
        kb._client.close()
    monkeypatch.delenv("RAG_STORAGE_DIR")
    importlib.reload(kb)
    importlib.reload(ingest)


def test_ingest_and_vector_search(rag_env):
    kb, ingest, storage = rag_env
    manifest = ingest.ingest_all_guidelines(model_name="test-hash", embed_model=HashEmbedder())
    assert manifest["document_count"] == len(guidelines.all_guidelines())
    assert os.path.exists(os.path.join(storage, "manifest.json"))
    assert not os.path.exists(f"{storage}.building")

    hits = kb.search_clinical_evidence("panic attack palpitations sweating trembling chest pain", top_k=3)
    assert "DSM5-PANIC-ATTACK" in [h["guideline_id"] for h in hits]
    assert hits[0]["source"] and hits[0]["text"]
    assert "ALLOWED guideline_id VALUES: " in kb.format_evidence_for_prompt(hits)


def test_search_falls_back_to_keywords_without_index(rag_env):
    kb, _, _ = rag_env
    hits = kb.search_clinical_evidence("wish to be dead and not wake up", top_k=2)
    assert hits and hits[0]["guideline_id"].startswith("CSSRS")


def test_evaluator_flags_always_carry_grounded_citations(monkeypatch):
    from app import evaluator
    from app.schemas import EvaluatorPayload, ExtractedClinicalEntity

    def entity(**kw):
        base = dict(verbatim_quote="x", english_translation="x", cluster="affect_mood",
                    four_p_factor="perpetuating", symptom_domain="affective", symptom_severity="moderate",
                    safety_risk="none", contextual_justification="x", guideline_id="X", evidence_citation="x")
        return ExtractedClinicalEntity(**{**base, **kw})

    payload = EvaluatorPayload(summary_narrative="s", entities=[
        entity(guideline_id="CSSRS-LVL-1-PASSIVE", evidence_citation="wish to be dead or not alive anymore",
               symptom_domain="risk", safety_risk="review"),
        entity(guideline_id="INVENTED-123", evidence_citation="nonsense", symptom_domain="somatic", cluster="somatic"),
    ])
    monkeypatch.setattr(evaluator, "search_clinical_evidence", lambda q, top_k=4: [])
    monkeypatch.setattr(evaluator.client.chat.completions, "create", lambda **kw: payload)

    summary = evaluator.evaluate_intake_session("s1", [], [{"text": "hello", "words": []}], "en", False)
    by_status = {f.citation_status: f for f in summary.ranked_flags}
    assert by_status["verified"].guideline_id == "CSSRS-LVL-1-PASSIVE"
    assert by_status["guideline_reassigned"].guideline_id == "CROSS-CULT-SOMATIZATION"
    for flag in summary.ranked_flags:
        assert guidelines.get_guideline(flag.guideline_id) is not None
        assert flag.evidence_citation


def test_long_interviews_are_evaluated_in_parts_and_fall_back_whole(monkeypatch):
    from app import evaluator
    from app.schemas import EvaluatorPayload, ExtractedClinicalEntity

    def entity(quote):
        return ExtractedClinicalEntity(verbatim_quote=quote, english_translation=quote, cluster="affect_mood",
                                       four_p_factor="perpetuating", symptom_domain="affective",
                                       symptom_severity="moderate", safety_risk="none", contextual_justification="x",
                                       guideline_id="DSM5-MDD-CRIT-A", evidence_citation="x")

    dialogue = []
    for i in range(6):
        dialogue += [{"role": "assistant", "content": f"question {i}"}, {"role": "user", "content": "a" * 40}]
    parts = evaluator._dialogue_parts(dialogue, 100)
    assert len(parts) == 3 and all(p[0]["role"] == "assistant" for p in parts)
    assert evaluator._dialogue_parts(dialogue, 10_000) == [dialogue]

    prompts = []

    def fake(prompt):
        prompts.append(prompt)
        return EvaluatorPayload(summary_narrative=f"n{len(prompts)}", entities=[entity("i feel low"), entity(f"q{len(prompts)}")])

    monkeypatch.setattr(evaluator, "MAX_DIALOGUE_CHARS", 100)
    monkeypatch.setattr(evaluator, "search_clinical_evidence", lambda q, top_k=4: [])
    monkeypatch.setattr(evaluator, "_run_llm_evaluator", fake)
    records = [{"text": "i feel low", "words": []}]
    summary = evaluator.evaluate_intake_session("s1", dialogue, records, "en", False)
    assert len(prompts) == 3 and "PART 2 OF 3" in prompts[1]
    # The repeated quote is reported once
    assert sorted(f.verbatim_quote for f in summary.ranked_flags) == ["i feel low", "q1", "q2", "q3"]

    calls = iter([EvaluatorPayload(summary_narrative="n", entities=[entity("q")]), None])
    monkeypatch.setattr(evaluator, "_run_llm_evaluator", lambda prompt: next(calls))
    summary = evaluator.evaluate_intake_session("s1", dialogue, records, "en", False)
    assert summary.summary_narrative.startswith("Automated fallback summary")
