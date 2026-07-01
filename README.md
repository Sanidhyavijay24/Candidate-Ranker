# redrob-ranker

**Intelligent Candidate Discovery & Ranking** — India Runs Data & AI Challenge

---

## What this is

A three-layer candidate ranking system that ranks the 100,000-candidate pool
against the Senior AI Engineer JD the way a careful recruiter would —
not by keyword density, but by reading actual evidence of production ML/retrieval
work, encoding the JD's explicit scoring rubric, and using behavioral platform
signals as the primary tie-breaker for candidates with identical career histories.

---

## Architecture

```
100,000 candidates
       │
  ┌────▼──────────────────────────────────────────────────┐
  │  Layer 1 — Fast Full-Pool Filter  (precompute.py)     │
  │  Pure Python, ~60s, streams without loading all to RAM │
  │                                                        │
  │  Hard-excludes:                                        │
  │   • Honeypots (~68, detected by two independent rules) │
  │   • Consulting-only careers (never worked at a product │
  │     company — the JD's explicit disqualifier)          │
  │  Includes: any ML/AI-relevant title OR JD evidence     │
  │  term in deduped career descriptions                   │
  └────────────────┬──────────────────────────────────────┘
                   │ ~1,083 candidates
  ┌────────────────▼──────────────────────────────────────┐
  │  Layer 2 — Structured Deep Scoring  (precompute.py)   │
  │  Runs offline, not time-constrained                    │
  │                                                        │
  │  5 sub-scores:                                         │
  │   • Title (0-25): core-fit vs anti-pattern titles      │
  │   • Description evidence (0-35): must-have & nice-to-  │
  │     have terms in deduped career_history descriptions  │
  │   • Company tier (0-20): 5-tier taxonomy from real     │
  │     pool analysis (ai_native > bigtech > product >     │
  │     indian_tech > fictional/consulting)                │
  │   • YOE fit (0-10): ideal 5-9yr window                │
  │   • Location (0-10): Pune/Noida preferred              │
  │                                                        │
  │  + Behavioral pre-scoring (5 components, 0-1)         │
  │  Combined score = 75% structural + 25% behavioral      │
  │                                                        │
  │  Output: cache/l2_cache.json  ← the precomputed artifact
  └────────────────┬──────────────────────────────────────┘
                   │ cache loaded
  ┌────────────────▼──────────────────────────────────────┐
  │  Layer 3 — Timed Ranker  (rank.py)                    │
  │  Runs within 5min/16GB/CPU-only constraint            │
  │  Runtime: ~3 seconds (just sort + CSV write)           │
  │                                                        │
  │  Sorts by combined_score DESC, candidate_id ASC (tie) │
  │  Emits top 100 with evidence-grounded reasoning        │
  └───────────────────────────────────────────────────────┘
```

---

## Key design decisions (and why)

### 1. Encoding the JD rubric as rules, not relying on cosine similarity
The JD reads like a pre-written scoring rubric. It explicitly names:
- Must-haves: production embeddings, vector DB / hybrid search, eval frameworks
- Disqualifiers: consulting-only careers, CV/speech specialists without NLP/IR,
  pure-research backgrounds without production deployment
- Preferred signals: notice period <30d, Pune/Noida location, active platform engagement

A generic embedding-similarity approach treats all of this as implicit. We encode
it explicitly. Every rank is traceable to specific evidence — not a black-box score.

### 2. Five-tier company taxonomy from real data
Calibration of the full 100K pool revealed the company list is small and fixed
(63 distinct companies), cleanly stratified by frequency into five bands that
map directly to expected real-world relevance. We built an exhaustive lookup
table rather than fuzzy-matching at inference time.

### 3. Behavioral signals as the primary twin-breaker
27.3% of candidates share an identical (company, title) career sequence with
at least one other candidate (largest cluster: 105 people). For these behavioral
twins, `redrob_signals` is the only legitimate differentiator — so it's
engineered as a first-class component, not a cosmetic multiplier.

### 4. Noise treated as noise, not signal
Field-level inconsistencies (salary inversion: 18.9%, duplicate descriptions:
36.0%, skill duration > YOE: 13.4%) are common background noise — confirmed by
calibration against the full pool. None of these are used punitively. Descriptions
are deduped before scoring to prevent the same paragraph from being triple-counted
when recycled across multiple career_history entries.

### 5. Honeypot detection from two independent signals
The 68 honeypots (~0.068%) are detected by two signals with zero overlap in
the full-pool scan:
- Signal A: ≥2 expert/advanced skills claimed with ≤2 months duration
- Signal B: years_of_experience vs sum(career_history durations) mismatch > 2.5yr

Both signals are recomputed fresh from the data in precompute.py — the detection
logic is auditable and not hardcoded to a static ID list.

### 6. Pre-computation architecture (spec Section 10.3 compliant)
Layer 1 + Layer 2 run in `precompute.py` (offline, no time constraint).
The timed `rank.py` just loads the cache and sorts — completing in ~3 seconds.
This is the same cost/latency tradeoff a production ranking service would make.

---

## Quickstart

```bash
# 1. Clone and setup
git clone https://github.com/<your-org>/redrob-ranker.git
cd redrob-ranker
pip install -r requirements.txt  # no external packages for baseline

# 2. Precompute (offline, runs once, takes ~3-5 minutes)
python scripts/precompute.py --candidates path/to/candidates.jsonl

# 3. Rank (timed step, completes in ~3 seconds)
python scripts/rank.py --output submissions/team_xxx.csv

# 4. Validate
python validate_submission.py submissions/team_xxx.csv
```

---

## Repository structure

```
redrob-ranker/
├── src/
│   ├── company_taxonomy.py     # Exhaustive 63-company 5-tier lookup
│   ├── jd_rubric.py            # JD rubric: must-haves, disqualifiers, title taxonomy
│   ├── noise_utils.py          # Honeypot detection, description dedup, sentinel handling
│   ├── layer1_filter.py        # Fast full-pool filter
│   ├── layer2_scorer.py        # Structured 5-dimension deep scorer
│   └── behavioral_signals.py  # 23 redrob_signals → 0-1 behavioral score
├── scripts/
│   ├── precompute.py           # Offline Layer 1 + Layer 2 pipeline
│   └── rank.py                 # Timed Layer 3 ranker (entry point)
├── config/                     # Scoring weights and rubric config
├── cache/                      # Precomputed artifacts (l2_cache.json)
├── requirements.txt
└── README.md
```

---

## Calibration findings (from full 100K scan)

| Signal | Rate | Treatment |
|---|---|---|
| Salary min > max | 18.9% | Background noise — ignored |
| Duplicate descriptions across roles | 36.0% | Dedup before scoring |
| Skill duration > total YOE | 13.4% | Cap at YOE — don't penalize |
| Education-career year gap | 72.2% | Effectively decorrelated — ignored |
| Consulting-only career | ~30% | Hard disqualifier (per JD) |
| Honeypots (two-signal union) | 0.068% | Hard excluded |
| ML/AI-relevant title anywhere in history | 1.09% | Layer 1 inclusion gate |
| Career-fingerprint twins | 27.3% | Behavioral signals as primary tie-breaker |
| Strong-fit shortlist | 1.08% | Layer 2 deep-score target |
