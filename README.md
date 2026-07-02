# redrob-ranker

> **India Runs × Hack2Skill** — Intelligent Candidate Discovery & Ranking Challenge

A three-layer candidate ranking pipeline that ranks 100,000 candidates against a Senior AI Engineer job description the way a careful recruiter would — by reading actual evidence of production ML/retrieval work, encoding the JD's explicit rubric as structured rules, applying recency-weighted scoring, and using behavioral platform signals as the primary tie-breaker for the 27.3% of candidates who share identical career histories.

---

## Results

```
#  1  CAND_0018499  0.9362  7.2yr Senior ML Engineer; 1yr @ Google; stack: embedding, faiss, ndcg; Noida
#  2  CAND_0046525  0.9211  6.1yr Senior ML Engineer; 4yr @ Genpact AI; stack: embedding, faiss, a/b test
#  3  CAND_0077337  0.9140  7yr Senior AI Engineer; 3yr @ Glance; stack: embedding, pinecone, a/b test
#  4  CAND_0055905  0.9027  8.1yr Senior AI Engineer; 8yr @ Rephrase.ai; stack: embedding, faiss, ndcg; 30d notice
#  5  CAND_0086022  0.9020  5.3yr Senior Applied Scientist; 2yr @ Sarvam AI; stack: embedding, faiss, ndcg; 0d notice
```

All top candidates are Senior-level engineers at AI-native or global big-tech companies with all three must-haves confirmed in production.

**Submission validated:** ✓ `Submission is valid.`

---

## Architecture

```
100,000 candidates  (candidates.jsonl)
         │
┌────────▼──────────────────────────────────────────────────┐
│  Layer 1 — Fast Full-Pool Filter          ~4.6s on CPU    │
│  precompute.py                                            │
│                                                           │
│  Hard-excludes:                                           │
│   • 68 honeypots  (two independent signals, zero overlap) │
│   • ~9,734 consulting-only careers                        │
│                                                           │
│  Inclusion gate — must satisfy BOTH:                      │
│   • Core ML/AI title anywhere in career history  AND      │
│   • ≥1 retrieval-specific evidence term           OR      │
│   • ≥2 evidence terms without a title                     │
│                                                           │
│  Output: 7,751 candidates (7.75% of pool)                 │
└────────────────────┬──────────────────────────────────────┘
                     │
┌────────────────────▼──────────────────────────────────────┐
│  Layer 2 — Structured Deep Scorer         ~3.5s on CPU    │
│  precompute.py  (offline, no time constraint)             │
│                                                           │
│  6-dimension structural score (0–100):                    │
│   • Title fit          (0–25)                             │
│   • Description evidence (0–35)  recency-weighted         │
│   • Company tier       (0–20)    5-tier taxonomy          │
│   • YOE fit            (0–7)                              │
│   • Location           (0–8)                              │
│   • Career trajectory  (0–5)     bonus                    │
│                                                           │
│  + Behavioral score (0–1)  from 23 platform signals       │
│  → Cached to cache/l2_cache.json                          │
└────────────────────┬──────────────────────────────────────┘
                     │  cache loaded
┌────────────────────▼──────────────────────────────────────┐
│  Layer 3 — Timed Ranker                   3.28s total     │
│  rank.py  (≤5min / 16GB RAM / CPU-only / no network)      │
│                                                           │
│  Dynamic weighting:                                       │
│   • Default:  75% structural + 25% behavioral             │
│   • Twins*:   55% structural + 45% behavioral             │
│                                                           │
│  Sort → top 100 → LeTeam.csv   (validator: ✓)            │
│                                                           │
│  * Candidates whose structural scores are within 0.05     │
│    of each other — 27.3% of pool shares identical         │
│    career fingerprints and needs behavioral tie-breaking   │
└───────────────────────────────────────────────────────────┘
```

---

## Key Design Decisions

### Why not cosine similarity?

Standard approaches embed the JD, embed each resume, rank by cosine similarity. This fails in three specific ways on this dataset:

**27.3% of candidates share an identical career fingerprint** — same company names, same job titles, in the same order — making cosine similarity produce identical scores for a quarter of the ranking problem. Our pipeline detects these twins and routes them through a behavioral-dominant scoring path instead.

**"Computer Vision Engineer" is the third most common ML-flavored title** in the pool. A generic embedding model would treat this as a positive ML signal. The JD explicitly says CV/speech/robotics specialists without NLP or IR exposure are a poor fit. We classify it as an anti-pattern and apply a penalty, not a bonus.

**The company pool is 63 names, not 100K unique employers.** 59.7% of candidates list one of 8 fictional placeholder companies. Embedding a company name like "Stark Industries" into vector space produces meaningless similarity. We built an exhaustive 5-tier lookup table from the real data distribution instead.

### Calibration before code

Two diagnostic scans against the full 100K pool were run before writing any scoring logic, confirming real noise rates (36% recycled descriptions, 19% salary inversion, 13% skill-duration overflow), the honeypot frequency (68 candidates, ~0.068%), the company pool structure (63 distinct names in 5 clean tiers), and the twin candidate rate (27.3%). Every design decision is grounded in those numbers.

### Pre-computation architecture

Layers 1 and 2 run in `precompute.py` (offline, no time constraint per Submission Spec §10.3). The timed `rank.py` loads the cache and completes in **3.28 seconds** — well within the 5-minute limit. This mirrors the cost/latency tradeoff a production ranking service would make.

---

## Scoring Details

### Layer 2 — Structural Score (0–100)

| Dimension | Max | Notes |
|---|---|---|
| Title fit | 25 | +20 core ML/AI title, +5 senior level, −15 CV/speech-only anti-pattern |
| Description evidence | 35 | Recency-weighted; +5 completeness bonus if all 3 must-haves hit; +3 assessment bonus |
| Company tier | 20 | 5-tier taxonomy; AI-native > bigtech > product > indian_tech > fictional/consulting |
| YOE fit | 7 | Ideal window 5–9 years |
| Location | 8 | Pune/Noida preferred; major metros acceptable |
| Career trajectory | 5 | Seniority + company-tier progression across career history |

**Must-have evidence terms** (checked in deduplicated career descriptions + skill names):

| Category | Terms |
|---|---|
| Embeddings / retrieval | `embedding`, `sentence-transformers`, `faiss`, `openai embeddings` |
| Vector DB / hybrid search | `pinecone`, `weaviate`, `qdrant`, `milvus`, `opensearch`, `hybrid search` |
| Eval frameworks | `ndcg`, `mrr`, `a/b test`, `offline-online`, `offline to online` |

**Recency decay** — evidence in older roles counts less:

| Role age | Multiplier |
|---|---|
| Current role | 1.00× |
| Ended < 2 years ago | 0.90× |
| Ended 2–4 years ago | 0.70× |
| Ended 4+ years ago | 0.45× |
| Found in skills list only | 0.85× |

A candidate with the full retrieval stack buried in a 2019 role scores roughly half the description points of someone doing the same work today.

### Layer 3 — Dynamic Twin Weighting

```
if |structural_score_A − structural_score_B| ≤ 0.05:
    final = 0.55 × structural + 0.45 × behavioral   # twin path
else:
    final = 0.75 × structural + 0.25 × behavioral   # default path
```

Behavioral score is a weighted composite of 5 components across all 23 `redrob_signals` fields. Sentinel values (`github_activity_score = −1`, `offer_acceptance_rate = −1`) are treated as missing data, not as zero.

### Honeypot Detection

Two independent signals with zero overlap in the full-pool scan:

- **Signal A** — ≥2 skills claimed as `expert` or `advanced` with ≤2 months `duration_months`
- **Signal B** — `years_of_experience` vs sum of `career_history` durations differs by >2.5 years

Both signals are recomputed fresh from the data in `precompute.py` — not hardcoded to a static ID list.

### Company Taxonomy

Built from the real exhaustive 63-company list. All companies in the dataset map to exactly one of five tiers:

```
Tier          Count   Examples
──────────────────────────────────────────────────────────
AI-native       15    Sarvam AI, Krutrim, Haptik, Mad Street Den, Wysa
Global big-tech 10    Google, Meta, Amazon, Microsoft, Netflix
Product         20    Swiggy, CRED, Razorpay, Zomato, Flipkart, Paytm
Consulting      10    Infosys, Wipro, TCS, Accenture, Cognizant
Fictional        8    Stark Industries, Dunder Mifflin, Hooli, Pied Piper
```

For fictional companies, the per-role `industry` field is used as a fallback — a fictional company with `industry = "Machine Learning"` gets a 5-point bonus over a generic fictional company.

---

## Data Quality Handling

| Issue | Rate | Handling |
|---|---|---|
| Duplicate descriptions across roles | 36.0% | Deduplicated before evidence scoring |
| Inverted salary range (min > max) | 18.9% | Ignored — pure noise |
| Skill duration exceeds total YOE | 13.4% | Capped at total experience |
| Education–career year gap | 72.2% | Ignored — effectively decorrelated |
| Templated boilerplate summaries | ~40% | Detected and flagged in reasoning |
| Honeypots | 0.068% | Hard-excluded before any scoring |
| Consulting-only careers | ~9.7% | Hard-excluded (explicit JD disqualifier) |

---

## Setup & Usage

### Prerequisites

```bash
conda create -n redrob python=3.11 -y
conda activate redrob
# No pip installs needed — pure Python 3.11 standard library
```

### Directory structure

```
C:\redrob\
├── data\
│   └── candidates.jsonl          ← dataset goes here
├── src\
│   ├── company_taxonomy.py
│   ├── jd_rubric.py
│   ├── noise_utils.py
│   ├── layer1_filter.py
│   ├── layer2_scorer.py
│   └── behavioral_signals.py
├── scripts\
│   ├── precompute.py
│   └── rank.py
├── cache\
│   └── l2_cache.json             ← generated by precompute.py
├── submissions\
│   └── LeTeam.csv                ← final ranked output
└── validate_submission.py        ← from competition bundle
```

### Step 1 — Precompute (run once)

```bash
python -u scripts\precompute.py --candidates data\candidates.jsonl
```

Runs Layer 1 (filter) + Layer 2 (score) offline. Takes ~8 seconds on CPU for 100K candidates. Writes `cache\l2_cache.json`.

### Step 2 — Rank (timed step)

```bash
python scripts\rank.py --output submissions\LeTeam.csv
```

Loads cache, applies dynamic twin weighting, writes top-100 CSV. Completes in ~3 seconds.

### Step 3 — Validate

```bash
python validate_submission.py submissions\LeTeam.csv
# Submission is valid.
```

### Custom cache path

```bash
python scripts\precompute.py --candidates data\candidates.jsonl --output cache\my_cache.json
python scripts\rank.py --cache cache\my_cache.json --output submissions\LeTeam.csv
```

---

## Runtime Performance

| Step | Time | Constraint |
|---|---|---|
| Layer 1 — full-pool filter | 4.6s | none |
| Layer 2 — structured scoring (7,751 candidates) | 3.5s | none |
| Layer 3 — timed ranker | 3.28s | ≤5 min / 16GB / CPU-only |
| **Total end-to-end** | **~11s** | |

Peak memory well under 1GB. Zero external dependencies.

---

## Repository Structure

```
redrob-ranker/
├── src/
│   ├── company_taxonomy.py     5-tier company lookup + industry bonus for fictional companies
│   ├── jd_rubric.py            JD rubric: must-haves, recency decay, title taxonomy, assessment bonus
│   ├── noise_utils.py          Honeypot detection, description dedup, sentinel handling
│   ├── layer1_filter.py        Fast full-pool filter with AND-gate title+evidence logic
│   ├── layer2_scorer.py        6-dimension structured scorer + trajectory + completeness bonus
│   └── behavioral_signals.py  23 redrob_signals → 0–1 behavioral score
├── scripts/
│   ├── precompute.py           Offline Layer 1 + 2 pipeline
│   └── rank.py                 Timed Layer 3 ranker with dynamic twin weighting
├── cache/
│   └── l2_cache.json           Precomputed scoring artifact (commit this — enables instant re-ranking)
├── submissions/
│   └── LeTeam.csv              Final ranked output, validated ✓
├── requirements.txt            No external packages for baseline
└── README.md
```

---

## Technologies

**Python 3.11 standard library only.**
`json` · `gzip` · `csv` · `pathlib` · `collections` · `datetime` · `math`

No `pip install` required. The entire pipeline — streaming JSON parsing, five-dimension scoring, behavioral normalization, CSV output — runs on builtins. This makes the solution reproducible on any machine with Python 3.11 and eliminates dependency conflicts entirely.

An optional `sentence-transformers` embedding pass is architecturally supported at the precompute stage (commented out in `requirements.txt` with instructions) but not required — and the CPU-only, no-network constraint on the timed step makes in-process model inference impractical anyway.

---

## Calibration Findings

Both diagnostic scans were run against the full 100,000-candidate pool before any scoring logic was written.

| Signal | Full-pool rate | Architectural impact |
|---|---|---|
| Career-fingerprint twins | 27.3% | Dynamic twin weighting in Layer 3 |
| Duplicate descriptions per candidate | 36.0% | Dedup before evidence scoring |
| Fictional company current employer | 59.7% | 5-tier taxonomy + industry fallback |
| Consulting-only career | 9.7% | Hard disqualifier |
| ML/AI-relevant title in history | 1.09% | Layer 1 title gate |
| Strong-fit shortlist (title + evidence) | 7.75% | Layer 1 funnel target |
| Honeypots detected | 68 (0.068%) | Hard-excluded, two-signal detection |
| Distinct companies in entire pool | 63 | Exhaustive lookup table |