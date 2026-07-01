"""
jd_rubric.py

The Senior AI Engineer JD is unusually explicit -- it reads almost like a
pre-written scoring rubric rather than free text. This module encodes it
directly as structured rules instead of relying purely on generic semantic
similarity, since the JD itself says the "right answer" requires reasoning
about the gap between what it says and what it means -- not keyword density.
"""

# --- Title taxonomy -----------------------------------------------------
# IMPORTANT: from the real title scan, "computer vision engineer" was the
# 3rd most common ML-flavored title (269 hits) -- but the JD explicitly
# disqualifies CV/speech/robotics specialists without NLP/IR exposure.
# A naive keyword filter would treat this as a positive signal; it must be
# treated as a negative one instead.

CORE_FIT_TITLE_KEYWORDS = [
    "ml engineer", "machine learning engineer", "ai engineer",
    "ai research engineer", "data scientist", "applied scientist",
    "applied ml engineer", "research engineer", "nlp engineer",
    "recommendation systems engineer", "recommendation engineer",
    "search engineer", "ranking engineer", "information retrieval",
]

ANTI_PATTERN_TITLE_KEYWORDS = [
    "computer vision engineer", "speech engineer", "robotics engineer",
    "speech recognition engineer",
]

SENIORITY_SIGNAL_KEYWORDS = {
    "junior": ["junior"],
    "senior": ["senior", "staff", "lead", "principal"],
}

# --- Must-have / nice-to-have / disqualifier evidence terms -------------
# Searched against deduped career_history descriptions (lowercased).

MUST_HAVE_EVIDENCE_TERMS = {
    "embeddings_retrieval_production": [
        "embedding", "sentence-transformers", "bge", "e5 ", "openai embeddings",
    ],
    "vector_db_hybrid_search": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "hybrid search", "hybrid retrieval",
    ],
    "eval_framework_experience": [
        "ndcg", "mrr", " map ", "a/b test", "offline-online", "offline to online",
        "offline/online correlation",
    ],
}

NICE_TO_HAVE_EVIDENCE_TERMS = {
    "llm_finetuning": ["lora", "qlora", "peft", "fine-tun"],
    "learning_to_rank": ["learning-to-rank", "learning to rank", "xgboost", "lightgbm"],
    "hr_tech_exposure": ["recruiting", "talent", "hr-tech", "hr tech", "ats "],
    "distributed_systems": ["distributed system", "large-scale inference", "kafka", "spark"],
    "open_source": ["open-source", "open source", "github", "oss "],
}

# --- Location / logistics rules ------------------------------------------
PREFERRED_LOCATIONS = {"pune", "noida"}
ACCEPTABLE_LOCATIONS = {"pune", "noida", "hyderabad", "mumbai", "delhi", "delhi ncr", "gurgaon", "gurugram"}
NOTICE_PERIOD_IDEAL_DAYS = 30  # "<30 days ideal, can buy out up to 30"

# --- Ideal profile sketch (for reference / Layer 2 prompt grounding) -----
IDEAL_YOE_RANGE = (5, 9)
IDEAL_APPLIED_ML_YEARS = (4, 5)


def classify_title(title):
    t = (title or "").lower()
    core_hits = [kw for kw in CORE_FIT_TITLE_KEYWORDS if kw in t]
    anti_hits = [kw for kw in ANTI_PATTERN_TITLE_KEYWORDS if kw in t]
    seniority = None
    for level, kws in SENIORITY_SIGNAL_KEYWORDS.items():
        if any(kw in t for kw in kws):
            seniority = level
    return {
        "is_core_fit": len(core_hits) > 0 and len(anti_hits) == 0,
        "is_anti_pattern": len(anti_hits) > 0,
        "core_hits": core_hits,
        "anti_hits": anti_hits,
        "seniority_signal": seniority,
    }


def best_title_signal_in_history(current_title, career_history):
    """Checks current_title + every past title. Returns the most favorable
    classification found, but anti-pattern hits are tracked separately and
    are NEVER overridden by a core-fit hit elsewhere -- a CV-engineer stint
    is a real signal worth surfacing even if the candidate later moved into
    a core-fit-titled role."""
    titles = [current_title] + [h.get("title", "") for h in career_history]
    any_core_fit = False
    any_anti_pattern = False
    all_core_hits, all_anti_hits = set(), set()
    seniority_signals = set()
    for t in titles:
        c = classify_title(t)
        any_core_fit = any_core_fit or c["is_core_fit"]
        any_anti_pattern = any_anti_pattern or c["is_anti_pattern"]
        all_core_hits.update(c["core_hits"])
        all_anti_hits.update(c["anti_hits"])
        if c["seniority_signal"]:
            seniority_signals.add(c["seniority_signal"])
    return {
        "any_core_fit_title": any_core_fit,
        "any_anti_pattern_title": any_anti_pattern,
        "core_hits": sorted(all_core_hits),
        "anti_hits": sorted(all_anti_hits),
        "seniority_signals": sorted(seniority_signals),
    }


def score_description_evidence(career_history, skills=None):
    """Checks deduped career descriptions AND skill names for evidence terms.

    Descriptions are deduped first -- 36% of candidates have recycled
    descriptions across roles, so counting duplicates would artificially
    inflate the evidence score.

    Skills are also checked because skills like 'Pinecone', 'FAISS',
    'Sentence Transformers' are direct evidence of production retrieval
    work even when the descriptions are templated noise.
    """
    descs = " ".join(set(h.get("description", "").lower() for h in career_history))

    # Build a supplementary skill-name text (advanced/expert skills weighted more)
    skill_text = ""
    if skills:
        # Include all skill names but double-weight advanced/expert ones
        for s in skills:
            name = s.get("name", "").lower()
            prof = s.get("proficiency", "beginner")
            if prof in ("advanced", "expert"):
                skill_text += f" {name} {name}"  # duplicate to give weight
            else:
                skill_text += f" {name}"

    combined_text = descs + " " + skill_text

    result = {}
    for category, term_dict in [("must_have", MUST_HAVE_EVIDENCE_TERMS),
                                  ("nice_to_have", NICE_TO_HAVE_EVIDENCE_TERMS)]:
        result[category] = {}
        for key, terms in term_dict.items():
            hits = [t.strip() for t in terms if t in combined_text]
            result[category][key] = hits
    return result


def location_fit(location_str):
    loc = (location_str or "").lower()
    if any(p in loc for p in PREFERRED_LOCATIONS):
        return "preferred"
    if any(a in loc for a in ACCEPTABLE_LOCATIONS):
        return "acceptable"
    return "other"
