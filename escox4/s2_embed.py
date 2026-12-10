"""Step 2 - put the three taxonomies into one vector space and build the keyword lexicon.

    python -m escox4.s2_embed [--config config.yaml]

Outputs in work/: skills.parquet (one row per skill, in the same order as the matrix),
skills_emb.npy, lexicon.json
"""
import argparse
import ast
import json
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .common import load_cfg, log, norm, norm_base, squash, work
from .models import Embedder

# single words that are skills in a taxonomy but far too ambiguous to match by keyword alone
AMBIGUOUS = set("""go r c d s e k b j v x word excel access outlook teams people research design sales
planning support testing training writing reading speaking listening english french german swedish
greek spanish italian dutch communication leadership management marketing finance accounting teaching
swift rust spark hive pig chef puppet salt ant maven make bash shell basic scheme scratch logo ada
dart julia crystal elm pascal smalltalk sas stata spss matlab oracle unity flash director premiere
safety quality security innovation analysis strategy operations logistics procurement recruitment
loom slack zoom notion box drive meet chrome edge safari opera firefox explorer photos paint notes
mathematics physics chemistry biology statistics economics history geography law ethics""".split())


def parse_alts(v):
    v = str(v or "").strip()
    if not v:
        return []
    if v.startswith("["):
        try:
            return [squash(x) for x in ast.literal_eval(v) if squash(x)]
        except (ValueError, SyntaxError):
            pass
    return [squash(x) for x in re.split(r"\s*\|\s*|\n", v) if squash(x)]


def skill_text(r):
    """The text that represents a skill in the vector space."""
    name, desc, group = r["name"], r["description"], r["group"]
    if r["source"] == "ESCO":
        return f"{name}: {desc[:300]}" if desc else name
    if r["source"] == "Lightcast":
        return f"{name} ({group})" if group else name
    return f"{name} ({group})" if group else name           # O*NET: tool name + its software category


def build_lexicon(S):
    """normalised phrase -> list of skill rows. Used to catch exact mentions (tool names above all)."""
    lex = defaultdict(set)
    for i, r in S.iterrows():
        names = [r["name"]]
        if r["source"] == "ESCO":
            names += [a for a in r["alts"] if len(a.split()) >= 2 or len(a) >= 6][:25]
        for n in names:
            for key in {norm(n), norm_base(n)}:
                toks = key.split()
                if not key or len(toks) > 6:
                    continue
                if len(toks) == 1 and (len(key) < 3 or key in AMBIGUOUS):
                    continue
                lex[key].add(i)
    # a phrase that points at many unrelated skills is not a useful keyword
    return {k: sorted(v) for k, v in lex.items() if len(v) <= 6}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    a = ap.parse_args()
    cfg = load_cfg(a.config)

    S = pd.read_csv(cfg["paths"]["skills"], dtype=str).fillna("")
    S["alts"] = S["alt_labels"].map(parse_alts)
    S["text"] = S.apply(skill_text, axis=1)
    L = pd.read_csv(cfg["paths"]["lightcast"], dtype=str).fillna("")
    official = set(L.loc[L["status"].str.startswith("official"), "lightcast_id"])
    S["lc_official_ai"] = (S["source"] == "Lightcast") & S["source_id"].isin(official)
    log("skills: " + ", ".join(f"{k}={v}" for k, v in Counter(S.source).items()))

    lex = build_lexicon(S)
    log(f"lexicon: {len(lex)} phrases")
    with open(work(cfg, "lexicon.json"), "w", encoding="utf-8") as f:
        json.dump(lex, f)

    emb = Embedder(cfg).encode(S["text"].tolist(), is_query=False)
    np.save(work(cfg, "skills_emb.npy"), emb)
    out = S[["uid", "source", "source_id", "name", "description", "group", "extra", "text", "lc_official_ai"]].copy()
    out["alts"] = S["alts"].map(lambda x: json.dumps(x[:25], ensure_ascii=False))
    out.to_parquet(work(cfg, "skills.parquet"), index=False)
    with open(work(cfg, "embed_meta.json"), "w") as f:
        json.dump({"model": cfg["models"]["embed_model"], "backend": cfg["models"]["embed_backend"],
                   "dim": int(emb.shape[1]), "n": int(emb.shape[0])}, f, indent=1)
    log(f"Step 2 done -> {emb.shape[0]} x {emb.shape[1]} embeddings")


if __name__ == "__main__":
    main()
