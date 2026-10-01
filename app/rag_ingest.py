import os
import glob
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from fastembed import TextEmbedding

STORAGE_DIR = "storage/qdrant_db"
COLLECTION_NAME = "clinical_guidelines"
PROTOCOLS_DIR = "assets/protocols"

SEED_CLINICAL_CORPUS = [
    # DSM-5-TR: Depressive Disorders
    {
        "guideline_id": "DSM5-MDD-CRIT-A",
        "title": "DSM-5-TR Major Depressive Episode Diagnostic Criteria",
        "cluster": "affect_mood",
        "text": "Requires five or more of the following symptoms during a 2-week period representing a change from previous functioning, with at least one symptom being (1) depressed mood or (2) loss of interest or pleasure: depressed mood most of the day; diminished interest/pleasure in all activities; significant weight/appetite loss or gain; insomnia or hypersomnia nearly every day; psychomotor agitation or retardation; fatigue or loss of energy; feelings of worthlessness or excessive guilt; diminished ability to think or concentrate; recurrent thoughts of death or suicidal ideation without a specific plan."
    },
    {
        "guideline_id": "DSM5-MDD-FUNCTIONAL",
        "title": "DSM-5-TR Major Depressive Episode Criterion B",
        "cluster": "affect_mood",
        "text": "The symptoms cause clinically significant distress or impairment in social, occupational, or other important areas of functioning. Not attributable to the physiological effects of a substance or another medical condition."
    },

    # DSM-5-TR: Anxiety Disorders
    {
        "guideline_id": "DSM5-GAD-CRIT",
        "title": "DSM-5-TR Generalized Anxiety Disorder Criteria",
        "cluster": "affect_mood",
        "text": "Excessive anxiety and worry occurring more days than not for at least 6 months about various events. The individual finds it difficult to control the worry. Associated with three or more of: restlessness or feeling keyed up/on edge; easily fatigued; difficulty concentrating; irritability; muscle tension; sleep disturbance."
    },
    {
        "guideline_id": "DSM5-PANIC-ATTACK",
        "title": "DSM-5-TR Panic Attack Specification",
        "cluster": "somatic",
        "text": "An abrupt surge of intense fear or discomfort reaching a peak within minutes. Symptoms include palpitations, pounding heart, or accelerated heart rate; sweating; trembling or shaking; sensations of shortness of breath or smothering; feelings of choking; chest pain or discomfort; nausea or abdominal distress; dizziness, light-headedness, or feeling faint; derealization or depersonalization; fear of losing control; fear of dying; paresthesias; chills or heat sensations."
    },

    # DSM-5-TR: Somatic Symptoms
    {
        "guideline_id": "DSM5-SOMATIC-SSD",
        "title": "DSM-5-TR Somatic Symptom Disorder Criteria",
        "cluster": "somatic",
        "text": "One or more somatic symptoms that are distressing or result in significant disruption of daily life. Excessive thoughts, feelings, or behaviors related to the somatic symptoms or associated health concerns manifested by disproportionate and persistent thoughts about seriousness, high level of anxiety about health, or excessive time and energy devoted to symptoms."
    },

    # Columbia-Suicide Severity Rating Scale (C-SSRS)
    {
        "guideline_id": "CSSRS-LVL-1-PASSIVE",
        "title": "C-SSRS Level 1: Wish to be Dead",
        "cluster": "affect_mood",
        "text": "Subject endorses thoughts about a wish to be dead or not alive anymore, or wish to fall asleep and not wake up. Evaluated as safety_risk 'review' unless accompanied by intent or plan."
    },
    {
        "guideline_id": "CSSRS-LVL-2-ACTIVE-NO-INTENT",
        "title": "C-SSRS Level 2: Active Suicidal Ideation without Intent",
        "cluster": "affect_mood",
        "text": "General non-specific thoughts of wanting to end one's life (e.g., 'I've thought about killing myself') without general thoughts of ways to kill oneself/associated methods, intent, or plan. Classified as safety_risk 'urgent'."
    },
    {
        "guideline_id": "CSSRS-LVL-4-PLAN-INTENT",
        "title": "C-SSRS Level 4/5: Active Ideation with Intent and Plan",
        "cluster": "affect_mood",
        "text": "Active suicidal thoughts with explicit intent to act on them, with or without a formulated plan. Represents an acute psychiatric emergency requiring immediate safety intervention and safety_risk 'urgent'."
    },

    # APA Severity Grading Standards
    {
        "guideline_id": "APA-SEV-IMPAIRMENT",
        "title": "APA Severity Classification Thresholds",
        "cluster": "behavior_coping",
        "text": "Low severity indicates symptoms present with mild distress but intact functional capacity across social/occupational roles. Moderate severity represents manageable functional degradation, requiring extra effort to maintain activities of daily living. Severe severity represents substantial inability to perform essential occupational, family, self-care, or academic obligations."
    },

    # Cross-Cultural Somatization & Hyperbole Literature
    {
        "guideline_id": "CROSS-CULT-SOMATIZATION",
        "title": "Kleinman & APA Cultural Formulation: Somatic Affect Distinctions",
        "cluster": "somatic",
        "text": "In South Asian, Middle Eastern, and Southeast Asian cohorts, affective distress is commonly expressed through somatic idioms (e.g., 'ghabrahat' for heart palpitations/anxiety, 'masikip ang dibdib' for chest tightness/grief). These represent valid primary affective complaints and must be classified under their affective/somatic clinical clusters, not discarded as hypochondriasis."
    },
    {
        "guideline_id": "CROSS-CULT-HYPERBOLE-GUARD",
        "title": "Transcultural Linguistic Markers: Idiomatic Hyperbole vs Acute Risk",
        "cluster": "trauma_stressor",
        "text": "Linguistic idioms conveying exhaustion or frustration (e.g., 'mar hi dala' in Hindi, 'mamatay sa pagod' in Tagalog, 'بموت من التعب' in Arabic) reflect figurative emphasis on extreme fatigue or situational pressure. When contextual inquiry confirms no explicit preparatory behaviors or intent to die, safety_risk remains 'none' or 'review', while symptom_severity remains high."
    }
]

def ingest_all_guidelines():
    """Builds the local Qdrant collection and embeds all clinical guidelines."""
    print("🧠 Initializing offline vector store...")
    os.makedirs(STORAGE_DIR, exist_ok=True)
    os.makedirs(PROTOCOLS_DIR, exist_ok=True)

    client = QdrantClient(path=STORAGE_DIR)
    embed_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

    # Safe collection recreation
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )

    documents = list(SEED_CLINICAL_CORPUS)

    protocol_files = glob.glob(os.path.join(PROTOCOLS_DIR, "*.md"))
    for pf in protocol_files:
        filename = os.path.basename(pf)
        with open(pf, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                documents.append({
                    "guideline_id": f"INST-{filename.replace('.md', '').upper()}",
                    "title": f"Institutional Protocol: {filename}",
                    "cluster": "behavior_coping",
                    "text": content
                })

    print(f"📦 Embedding {len(documents)} clinical reference documents...")
    texts_to_embed = [f"{d['title']}: {d['text']}" for d in documents]
    embeddings = list(embed_model.embed(texts_to_embed))

    points = []
    for idx, (doc, vector) in enumerate(zip(documents, embeddings)):
        points.append(PointStruct(
            id=idx,
            vector=vector.tolist(),
            payload=doc
        ))

    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"✅ Ingestion complete. {len(points)} clinical criteria indexed in {STORAGE_DIR}.")

if __name__ == "__main__":
    ingest_all_guidelines()