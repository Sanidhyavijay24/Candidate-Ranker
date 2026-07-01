"""
company_taxonomy.py

Built directly from the exhaustive 63-company list found via calibration_scan_v2
against the real 100K candidate pool. The company pool is small and fixed (not
100K unique employers), and falls into five clean frequency bands -- almost
certainly the dataset's primary mechanism for encoding ground-truth relevance:

  noise_pool (~7,300-7,600 each, ~81% of pool combined):
    3 real consulting/IT-services firms (Infosys, Wipro, TCS) +
    8 fictional placeholder companies (Wayne Enterprises, Initech, Pied Piper,
    Globex Inc, Acme Corp, Dunder Mifflin, Hooli, Stark Industries)

  mid_pool (~1,150-1,290 each, ~14.7%):
    5 real product companies (Swiggy, CRED, Razorpay, Zomato, Flipkart) +
    7 more consulting firms (Accenture, Capgemini, HCL, Mindtree, Cognizant,
    Tech Mahindra, Mphasis)

  indian_tech_pool (~130-190 each, ~2.2%):
    15 real Indian consumer-tech/SaaS companies (Paytm, PhonePe, Zoho, etc.)

  ai_native_pool (~20-42 each, ~0.46%):
    15 real AI-native startups (Sarvam AI, Krutrim, Haptik, Wysa, Mad Street
    Den, etc.) -- the companies where genuine production ML/retrieval work is
    most credible, given how rare and specifically AI-focused they are.

  global_bigtech_pool (1-7 each, ~0.04%):
    10 real global big-tech companies (Google, Meta, Amazon, etc.) -- high
    technical bar, but the JD explicitly cautions against "pure research"
    backgrounds without production deployment, so this is NOT an automatic
    bonus -- it's a flag for extra scrutiny at the Layer 2 deep-read stage.

For fictional companies, the company name itself carries no real-world
signal -- fall back to the per-role `industry` field instead.
"""

CONSULTING_COMPANIES = {
    "infosys", "wipro", "tcs", "accenture", "capgemini", "hcl", "mindtree",
    "cognizant", "tech mahindra", "mphasis",
}

FICTIONAL_COMPANIES = {
    "wayne enterprises", "initech", "pied piper", "globex inc", "acme corp",
    "dunder mifflin", "hooli", "stark industries",
}

PRODUCT_MAINSTREAM_COMPANIES = {
    "swiggy", "cred", "razorpay", "zomato", "flipkart",
}

INDIAN_TECH_COMPANIES = {
    "meesho", "inmobi", "nykaa", "zoho", "freshworks", "vedantu", "ola",
    "paytm", "byju's", "upgrad", "policybazaar", "dream11", "pharmeasy",
    "phonepe", "unacademy",
}

AI_NATIVE_COMPANIES = {
    "genpact ai", "sarvam ai", "aganitha", "rephrase.ai", "niramai",
    "glance", "haptik", "wysa", "krutrim", "saarthi.ai", "verloop.io",
    "mad street den", "yellow.ai", "locobuzz", "observe.ai",
}

GLOBAL_BIGTECH_COMPANIES = {
    "meta", "google", "netflix", "amazon", "microsoft", "salesforce",
    "linkedin", "apple", "adobe", "uber",
}

# Relevance weight used in Layer 1's cheap scoring. Higher = stronger prior
# that real, relevant production ML/retrieval work happened here.
# Consulting is negative because the JD explicitly disqualifies consulting-
# only careers; fictional is neutral (defer to the industry field instead).
COMPANY_WEIGHTS = {
    "consulting": -1.0,
    "fictional": 0.0,
    "product_mainstream": 1.0,
    "indian_tech": 1.0,
    "ai_native": 2.5,
    "global_bigtech": 1.5,  # high bar, but flagged for scrutiny, not pure bonus
    "other": 0.5,  # unrecognized company name -- treat as mildly informative, neutral-positive
}


def classify_company(name):
    """Returns one of: consulting, fictional, product_mainstream,
    indian_tech, ai_native, global_bigtech, other."""
    n = (name or "").lower().strip()
    if n in CONSULTING_COMPANIES:
        return "consulting"
    if n in FICTIONAL_COMPANIES:
        return "fictional"
    if n in PRODUCT_MAINSTREAM_COMPANIES:
        return "product_mainstream"
    if n in INDIAN_TECH_COMPANIES:
        return "indian_tech"
    if n in AI_NATIVE_COMPANIES:
        return "ai_native"
    if n in GLOBAL_BIGTECH_COMPANIES:
        return "global_bigtech"
    return "other"


def company_weight(name):
    return COMPANY_WEIGHTS[classify_company(name)]


def best_company_tier_in_history(career_history):
    """Returns the single highest-weight company classification found
    anywhere across a candidate's full career history (not just current),
    since the JD explicitly says prior product-company experience counts
    even if the candidate is currently at a consulting firm."""
    best_cat, best_w = "other", float("-inf")
    for h in career_history:
        cat = classify_company(h.get("company", ""))
        w = COMPANY_WEIGHTS[cat]
        if w > best_w:
            best_cat, best_w = cat, w
    return best_cat, best_w


def is_consulting_only_career(career_history):
    """True only if EVERY employer in the candidate's full history is a
    real consulting/IT-services firm -- matches the JD's exact phrasing:
    'people who have only worked at consulting firms... in their entire
    career.' Currently-at-consulting-but-has-prior-product-experience is
    explicitly fine per the JD and is NOT flagged by this check."""
    cats = [classify_company(h.get("company", "")) for h in career_history]
    return len(cats) > 0 and all(c == "consulting" for c in cats)
