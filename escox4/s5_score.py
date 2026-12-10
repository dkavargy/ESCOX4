"""Step 5 - tiers (AI-specific / AI-enabling / general digital) and the AI Skill Relevance and
Importance Score (AISRIS).

    python -m escox4.s5_score [--config config.yaml] [--tag main] [--llm] [--fit pairs.csv]

AISRIS(s) = gate(s)^alpha * prod_k component_k(s)^w_k        (all components in 0..1)
  gate         1 for AI-specific, lambda for AI-enabling, 0 otherwise
  demand       share of AI-titled ads that require the skill (shrunk for rare skills), as a percentile
  specificity  how much more often it appears in AI-titled ads than in other ads
               (log-odds ratio with an informative Dirichlet prior, as a z-score, mapped to 0..1)
  centrality   personalised PageRank on the skill co-occurrence graph, seeded on AI-specific skills
  agreement    how many of the taxonomies independently found the skill
  emergence    growth of its share between the early and late years (neutral 0.5 when data is thin)

Outputs in work/: tiers.csv, skill_scores.csv, tier_distribution.csv
"""
import argparse
import math
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from .common import load_cfg, log, need, work
from .models import LLM, parse_json

TIERS = ("ai_specific", "ai_enabling", "general_digital", "other")
TIER_PROMPT = """TIER TASK. Classify each skill into exactly one tier:
- ai_specific: the skill itself is about building, training, evaluating, deploying, using or governing AI or
  machine-learning systems (e.g. deep learning, prompt engineering, PyTorch, MLOps, computer vision).
- ai_enabling: not about AI itself, but a technical prerequisite that AI work typically builds on
  (e.g. Python, statistics, linear algebra, data engineering, SQL, cloud computing, GPU programming).
- general_digital: digital or ICT skill with no particular link to AI (e.g. spreadsheets, web design, ERP, IT support).
- other: not a digital skill (e.g. languages, communication, nursing, sales).
Software that merely exists is not AI: classify by what the skill is about.
Answer with a JSON list like [{{"id": 1, "tier": "ai_enabling"}}].

{items}"""
phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))


def log_odds_z(y_a, n_a, y_b, n_b, prior=50.0):
    """Monroe et al. log-odds ratio with an informative Dirichlet prior, on document counts."""
    tot = (y_a + y_b).sum()
    a = prior * (y_a + y_b) / max(tot, 1) + 0.01
    a0 = prior
    d = (np.log((y_a + a) / (n_a + a0 - y_a - a).clip(1e-9)) - np.log((y_b + a) / (n_b + a0 - y_b - a).clip(1e-9)))
    return d / np.sqrt(1 / (y_a + a) + 1 / (y_b + a))


def pct_rank(x):
    return pd.Series(x).rank(pct=True).values


def get_tiers(cfg, T, use_llm):
    """T: concepts with name, sources, has_official_ai. Returns dict concept_id -> tier."""
    path = work(cfg, "tiers.csv")
    known = dict(zip(*[pd.read_csv(path, dtype=str)[c] for c in ("concept_id", "tier")])) if path.exists() else {}
    todo = T[~T.concept_id.isin(known)]
    if use_llm and len(todo):
        llm = LLM(cfg)
        log(f"LLM tiering for {len(todo)} skills ...")
        groups = [todo.iloc[i:i + 15] for i in range(0, len(todo), 15)]
        prompts = [TIER_PROMPT.format(items="\n".join(f"{k + 1}. {n}" for k, n in enumerate(g.label))) for g in groups]
        for g, ans in zip(groups, llm.chat(prompts, bar='tiering')):
            for item in [{'id': m[0], 'tier': m[1]} for m in __import__('re').findall(r'"id"\s*:\s*"?(\d+)"?\s*,\s*"tier"\s*:\s*"(\w+)"', ans or '')]:
                try:
                    cid = g.concept_id.iloc[int(item["id"]) - 1]
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                if item.get("tier") in TIERS:
                    known[cid] = item["tier"]
    for _, r in T[~T.concept_id.isin(known)].iterrows():          # no LLM answer: transparent fallback
        known[r.concept_id] = "ai_specific" if r.has_official_ai else "unlabelled"
    expert = work(cfg, "tiers_expert.csv")                          # experts always win
    if expert.exists():
        ex = pd.read_csv(expert, dtype=str)
        known.update(dict(zip(ex.concept_id, ex.tier)))
        log(f"{len(ex)} expert tier labels applied")
    pd.DataFrame({"concept_id": list(known), "tier": list(known.values())}).to_csv(path, index=False)
    return known


def fit_weights(R, pairs_path, comps):
    """Learn the weights from expert pairwise judgements (concept_a, concept_b, winner = a or b)."""
    from sklearn.linear_model import LogisticRegression
    P = pd.read_csv(pairs_path, dtype=str)
    L = np.log(R.set_index("concept_id")[comps].clip(lower=0.01))
    P = P[P.concept_a.isin(L.index) & P.concept_b.isin(L.index)]
    X = L.loc[P.concept_a].values - L.loc[P.concept_b].values
    y = (P.winner.str.lower() == "a").astype(int).values
    X, y = np.vstack([X, -X]), np.concatenate([y, 1 - y])           # symmetric, so no intercept is needed
    w = LogisticRegression(fit_intercept=False, C=10.0).fit(X, y).coef_[0].clip(min=0)
    w = w / w.sum() if w.sum() > 0 else np.ones(len(comps)) / len(comps)
    log(f"weights fitted on {len(P)} expert pairs: " + ", ".join(f"{c}={v:.2f}" for c, v in zip(comps, w)))
    return dict(zip(comps, w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--llm", action="store_true", help="let the LLM assign tiers to skills not yet labelled")
    ap.add_argument("--fit", help="csv of expert pairs: concept_a, concept_b, winner")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    SC = cfg["score"]
    J = pd.read_parquet(need(work(cfg, "jobs.parquet"), "s1_prepare"))
    S = pd.read_parquet(work(cfg, "skills.parquet"))
    parts = sorted((work(cfg, "extractions") / a.tag).glob("part_*.parquet"))
    if not parts:
        raise SystemExit(f"No extractions for tag '{a.tag}'. Run step s4_extract first.")
    X = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    X = X[X.final]
    J = J[J.job_id.isin(X.job_id.unique()) | True]                 # ads with no skill still count in the denominators
    J = J[J.job_id.isin(pd.concat([pd.read_parquet(p, columns=["job_id"]) for p in parts]).job_id.unique())]
    log(f"{len(X)} accepted skill mentions in {X.job_id.nunique()} of {len(J)} processed jobs")

    # ---- one row per (job, concept)
    JC = X.groupby(["job_id", "concept_id"]).agg(n_tax=("source", "nunique"), sources=("source", lambda s: ",".join(sorted(set(s))))).reset_index()
    name = dict(zip(S.uid, S.name))
    official = set(S.uid[S.lc_official_ai])
    members = X.groupby("concept_id").uid.agg(lambda s: set(s))
    T = pd.DataFrame({"concept_id": members.index,
                      "label": [name.get(c, c) for c in members.index],
                      "has_official_ai": [bool(m & official) or c in official for c, m in members.items()]})
    cnt = JC.groupby("concept_id").job_id.nunique()
    T["n_jobs"] = T.concept_id.map(cnt)
    tier = get_tiers(cfg, T.sort_values("n_jobs", ascending=False), a.llm)

    ai_jobs, bg_jobs = set(J.job_id[J.ai_title]), set(J.job_id[~J.ai_title])
    N_ai, N_bg = max(len(ai_jobs), 1), max(len(bg_jobs), 1)
    JC["is_ai"] = JC.job_id.isin(ai_jobs)
    R = JC.groupby("concept_id").agg(n_jobs=("job_id", "nunique"), n_ai=("is_ai", "sum"),
                                     agreement_raw=("n_tax", "mean"),
                                     sources=("sources", lambda s: ",".join(sorted(set(",".join(s).split(",")))))).reset_index()
    R["n_bg"] = R.n_jobs - R.n_ai
    R["name"] = R.concept_id.map(name)
    R["tier"] = R.concept_id.map(tier).fillna("unlabelled")
    log(f"AI-titled ads: {N_ai}; other ads: {N_bg}; distinct skills found: {len(R)}")

    # ---- components
    m, k = R.n_ai.sum() / N_ai / max(len(R), 1), 10.0
    R["demand_share"] = (R.n_ai + k * m) / (N_ai + k)
    R["demand"] = pct_rank(R.demand_share)
    R["specificity_z"] = log_odds_z(R.n_ai.values.astype(float), N_ai, R.n_bg.values.astype(float), N_bg)
    R["specificity"] = R.specificity_z.map(phi)
    R["agreement"] = (R.agreement_raw / 3).clip(0, 1)

    year = dict(zip(J.job_id, J.year))
    JC["period"] = JC.job_id.map(lambda j: "early" if year.get(j) in SC["early_years"] else "late" if year.get(j) in SC["late_years"] else None)
    n_e = max(sum(1 for j in J.job_id if year.get(j) in SC["early_years"]), 1)
    n_l = max(sum(1 for j in J.job_id if year.get(j) in SC["late_years"]), 1)
    pe = JC[JC.period == "early"].groupby("concept_id").job_id.nunique()
    pl = JC[JC.period == "late"].groupby("concept_id").job_id.nunique()
    ye, yl = R.concept_id.map(pe).fillna(0).values, R.concept_id.map(pl).fillna(0).values
    R["emergence_z"] = log_odds_z(yl.astype(float), n_l, ye.astype(float), n_e) if n_l >= 200 else 0.0
    R["emergence"] = R.emergence_z.map(phi)
    if n_l < 200:
        log(f"only {n_l} ads in the late years: emergence is set to neutral (0.5) for every skill")

    import networkx as nx
    keep = set(R.concept_id[R.n_jobs >= 2])
    pair = Counter()
    for _, g in JC[JC.concept_id.isin(keep)].groupby("job_id"):
        cs = sorted(g.concept_id)[:60]
        pair.update(combinations(cs, 2))
    G = nx.Graph()
    G.add_nodes_from(keep)
    G.add_weighted_edges_from((u, v, w) for (u, v), w in pair.items() if w >= 2)
    seeds = {c: 1.0 for c in keep if tier.get(c) == "ai_specific"}
    pr = nx.pagerank(G, alpha=0.85, personalization=seeds or None, weight="weight") if G.number_of_edges() else {}
    R["centrality"] = pct_rank(R.concept_id.map(pr).fillna(0).values)

    comps = list(SC["weights"])
    w = fit_weights(R, a.fit, comps) if a.fit else SC["weights"]
    gate = R.tier.map({"ai_specific": 1.0, "ai_enabling": SC["lambda_enabling"]}).fillna(0.0)
    core = np.exp(sum(w[c] * np.log(R[c].clip(lower=0.01)) for c in comps) / sum(w.values()))
    R["AISRIS"] = (gate ** SC["alpha"]) * core
    R["ranked"] = R.n_jobs >= SC["min_jobs"]
    R = R.sort_values(["ranked", "AISRIS"], ascending=False)
    cols = ["concept_id", "name", "tier", "sources", "n_jobs", "n_ai", "n_bg", "AISRIS", "demand", "specificity",
            "specificity_z", "centrality", "agreement", "emergence", "emergence_z", "demand_share", "ranked"]
    R[cols].round(4).to_csv(work(cfg, "skill_scores.csv"), index=False)

    # ---- tier distribution: share of ads asking for at least one skill of each tier
    JC["tier"] = JC.concept_id.map(tier).fillna("unlabelled")
    has = JC.pivot_table(index="job_id", columns="tier", values="concept_id", aggfunc="count", fill_value=0)
    D = J.set_index("job_id")[["source", "country", "year", "ai_title"]].join(has).fillna(0)
    out = []
    for by in ("ai_title", "country", "year", "source"):
        for key, g in D.groupby(by, dropna=False):
            row = {"by": by, "group": key, "jobs": len(g)}
            for t in TIERS:
                if t in g:
                    row[f"share_{t}"] = round(float((g[t] > 0).mean()), 4)
                    row[f"mean_{t}"] = round(float(g[t].mean()), 3)
            out.append(row)
    pd.DataFrame(out).to_csv(work(cfg, "tier_distribution.csv"), index=False)

    log("tiers of the skills found: " + ", ".join(f"{k}={v}" for k, v in R.tier.value_counts().items()))
    top = R[R.ranked & (R.AISRIS > 0)].head(20)
    log("top AI skills by AISRIS:")
    for _, r in top.iterrows():
        log(f"   {r.AISRIS:.3f}  {r['name'][:45]:45s} {r.tier:12s} ads={r.n_jobs:<5d} from {r.sources}")
    only_lc = R[R.ranked & (R.tier == "ai_specific") & (R.sources == "Lightcast")]
    log(f"AI-specific skills found ONLY through Lightcast: {len(only_lc)}  e.g. " + "; ".join(only_lc.name.head(12)))
    log("Step 5 done -> skill_scores.csv, tier_distribution.csv, tiers.csv")


if __name__ == "__main__":
    main()
