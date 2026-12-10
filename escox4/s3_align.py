"""Step 3 - align the Lightcast AI skills with ESCO and O*NET.

    python -m escox4.s3_align [--config config.yaml] [--llm]

For each Lightcast AI skill the best ESCO and best O*NET counterpart is found from two
independent signals: the name (exact match on labels and alternative labels) and the meaning
(cosine similarity). Relation: exact / close / none. With --llm the 'close' pairs are
classified by the LLM as exact, narrower, broader, related or none.

Outputs in work/: alignment.csv, coverage.csv, concepts.csv, alignment_gold_sample.csv
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import load_cfg, log, need, norm, norm_base, work
from .models import LLM, parse_json

REL_PROMPT = """Two skill taxonomies describe skills in different words. For each numbered pair decide how
skill A relates to skill B. Use exactly one label:
- exact: the same skill
- narrower: A is a specific case, tool or sub-skill of B
- broader: A is more general than B
- related: same area, but neither contains the other
- none: unrelated
Answer with a JSON list like [{{"id": 1, "relation": "narrower"}}].

{pairs}"""


def name_index(S, target):
    """Two lookups: preferred names (a match means the same skill) and ESCO alternative labels
    (a match is only a lead: ESCO lists tools such as 'tensorflow' under broader skills)."""
    pref, alt = defaultdict(list), defaultdict(list)
    for i in np.where(S.source.values == target)[0]:
        for k in {norm(S.name[i]), norm_base(S.name[i])}:
            if k:
                pref[k].append(i)
        if target == "ESCO":
            for k in {norm(x) for x in json.loads(S.alts[i])}:
                if k:
                    alt[k].append(i)
    return pref, alt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--llm", action="store_true", help="classify the 'close' pairs with the LLM")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    A = cfg["align"]
    S = pd.read_parquet(need(work(cfg, "skills.parquet"), "s2_embed"))
    E = np.load(work(cfg, "skills_emb.npy"))
    lc = np.where(S.source.values == "Lightcast")[0]
    rows = []
    for target in ("ESCO", "ONET"):
        tg = np.where(S.source.values == target)[0]
        sims = E[lc] @ E[tg].T
        pref, alt = name_index(S, target)
        for r, i in enumerate(lc):
            order = np.argsort(-sims[r])[:A["top_k"]]
            best, cos, how = tg[order[0]], float(sims[r, order[0]]), "meaning"
            full, base = norm(S.name[i]), norm_base(S.name[i])
            same = pref.get(full) or pref.get(base) or []
            lead = alt.get(full) or alt.get(base) or []
            if same:                                      # same preferred name = same skill
                best = max(same, key=lambda x: float(E[i] @ E[x]))
                cos, how = float(E[i] @ E[best]), "name"
                rel = "exact"
            elif lead:                                    # listed as an alternative label of a (usually broader) skill
                best = max(lead, key=lambda x: float(E[i] @ E[x]))
                cos, how = float(E[i] @ E[best]), "alt_label"
                rel = "close"
            else:
                rel = "exact" if cos >= A["exact_cos"] else "close" if cos >= A["close_cos"] else "none"
            rows.append({"lc_uid": S.uid[i], "lc_name": S.name[i], "lc_subcategory": S.group[i],
                         "lc_official_ai": bool(S.lc_official_ai[i]), "target": target,
                         "target_uid": S.uid[best], "target_name": S.name[best], "cosine": round(cos, 4),
                         "matched_by": how, "relation": rel,
                         "runner_ups": " | ".join(f"{S.name[tg[o]]} ({sims[r, o]:.2f})" for o in order[1:4])})
    AL = pd.DataFrame(rows)

    if a.llm:
        llm = LLM(cfg)
        todo = AL.index[AL.relation == "close"].tolist()
        log(f"LLM relation labelling for {len(todo)} 'close' pairs ...")
        prompts, groups = [], []
        for k in range(0, len(todo), 20):
            g = todo[k:k + 20]
            groups.append(g)
            prompts.append(REL_PROMPT.format(pairs="\n".join(
                f"{n + 1}. A: {AL.lc_name[ix]}  |  B: {AL.target_name[ix]}" for n, ix in enumerate(g))))
        for g, ans in zip(groups, llm.chat(prompts)):
            for item in parse_json(ans, []):
                try:
                    ix = g[int(item["id"]) - 1]
                except (KeyError, ValueError, IndexError, TypeError):
                    continue
                if item.get("relation") in ("exact", "narrower", "broader", "related", "none"):
                    AL.loc[ix, "relation"] = item["relation"]
                    AL.loc[ix, "matched_by"] = "llm"
    AL.to_csv(work(cfg, "alignment.csv"), index=False)

    # ---- coverage: how much of the market AI list does each official taxonomy contain?
    covered = {"exact": "covered", "narrower": "partly (broader skill only)", "broader": "partly",
               "close": "partly (unverified)", "related": "missing", "none": "missing"}
    AL["coverage"] = AL.relation.map(covered)
    cov = (AL.groupby(["target", "lc_subcategory", "coverage"]).size().unstack(fill_value=0).reset_index())
    cov.to_csv(work(cfg, "coverage.csv"), index=False)
    for target, g in AL.groupby("target"):
        log(f"{target}: " + ", ".join(f"{k}={v} ({v / len(g):.0%})" for k, v in g.coverage.value_counts().items()))
    miss = AL[(AL.coverage == "missing")].groupby("lc_uid").size()
    both = AL[AL.lc_uid.isin(miss[miss == 2].index)].drop_duplicates("lc_uid")
    log(f"Lightcast AI skills missing from BOTH ESCO and O*NET: {len(both)} of {AL.lc_uid.nunique()}")
    log("   e.g. " + "; ".join(both.lc_name.head(15)))

    # ---- concepts: skills joined by an 'exact' link are one concept
    parent = {u: u for u in S.uid}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _, r in AL[AL.relation == "exact"].iterrows():
        parent[find(r.target_uid)] = find(r.lc_uid)
    C = pd.DataFrame({"uid": S.uid, "concept_id": [find(u) for u in S.uid]})
    names = dict(zip(S.uid, S.name))
    C["concept_name"] = C.concept_id.map(names)
    C.to_csv(work(cfg, "concepts.csv"), index=False)
    n_multi = (C.groupby("concept_id").size() > 1).sum()
    log(f"concepts: {C.concept_id.nunique()} ({n_multi} span more than one taxonomy)")

    # ---- pairs for the experts: the borderline ones are the informative ones
    G = pd.concat([AL[AL.relation == r].sample(min(n, (AL.relation == r).sum()), random_state=7)
                   for r, n in (("exact", 150), ("close", 200), ("none", 150))
                   if (AL.relation == r).any()])
    G = G[["lc_uid", "lc_name", "lc_subcategory", "target", "target_uid", "target_name"]].sample(frac=1, random_state=7)
    G["expert_relation"] = ""                              # exact / narrower / broader / related / none
    G.to_csv(work(cfg, "alignment_gold_sample.csv"), index=False)
    log("Step 3 done -> alignment.csv, coverage.csv, concepts.csv, alignment_gold_sample.csv")


if __name__ == "__main__":
    main()
