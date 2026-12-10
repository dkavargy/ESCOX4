"""ESCOX 4.0 as a reusable engine: one document in, a list of verified skills out.
Used by the command line (extract.py) and the web page (app.py). Needs `python -m escox4.build` to have been run once."""
import json
import re

import numpy as np
import pandas as pd

from .common import load_cfg, log, need, norm, work
from .models import LLM, Embedder, Reranker, parse_json
from .s1_prepare import clean, sentences
from .s4_extract import JOB_RULE, Searcher, keyword_hits, llm_keep, rerank_text
from .s5_score import TIER_PROMPT, TIERS

PROMPTS = {
    "job": ("Document type: job advertisement", JOB_RULE),
    "cv": ("Document type: curriculum vitae", "Keep a candidate only if the person has, has used or has studied that skill, "
           "knowledge or tool according to the sentence. Drop it if the sentence is about something else or the match is superficial."),
}
ICT = re.compile(r"\bICT|information and communication|comput|software|programming|digital|data|database|web|network", re.I)


class Engine:
    def __init__(self, config=None):
        self.cfg = cfg = load_cfg(config)
        self.S = pd.read_parquet(need(work(cfg, "skills.parquet"), "s2_embed"))
        self.E = np.load(work(cfg, "skills_emb.npy"))
        with open(work(cfg, "lexicon.json"), encoding="utf-8") as f:
            self.lex = json.load(f)
        C = pd.read_csv(need(work(cfg, "concepts.csv"), "s3_align"))
        self.concept = dict(zip(C.uid, C.concept_id))
        self.tier_path = work(cfg, "tiers.csv")
        self.tier = {}
        if self.tier_path.exists():
            t = pd.read_csv(self.tier_path, dtype=str)
            self.tier = {c: v for c, v in zip(t.concept_id, t.tier) if v in TIERS}
        self.name = dict(zip(self.S.uid, self.S.name))
        self.emb, self.rer, self.llm = Embedder(cfg), Reranker(cfg), LLM(cfg)
        self._search = {}
        self.rr_texts = rerank_text(self.S, cfg["extract"].get("rerank_text", "short"))
        log(f"ESCOX 4.0 engine ready: {len(self.S)} skills, {len(self.tier)} tier labels")

    # ------------------------------------------------------------------ tiers
    def _fallback_tier(self, rows):
        r = rows.iloc[0]
        if rows.lc_official_ai.any():
            return "ai_specific"
        if (rows.source == "Lightcast").any():
            return "ai_enabling"
        if (rows.source == "ONET").any() or ICT.search(" ".join(rows.group.astype(str)) + " " + r["name"]):
            return "general_digital"
        return "other"

    def _tiers_for(self, found, use_llm):
        """found: dict concept_id -> skill rows. Fills self.tier for concepts not labelled yet."""
        todo = [c for c in found if c not in self.tier]
        if todo and use_llm and self.llm.active:
            for i in range(0, len(todo), 40):
                g = todo[i:i + 40]
                ans = self.llm.chat([TIER_PROMPT.format(items="\n".join(f"{k + 1}. {self.name.get(c, c)}" for k, c in enumerate(g)))])[0]
                for item in parse_json(ans, []):
                    try:
                        cid = g[int(item["id"]) - 1]
                    except (KeyError, ValueError, IndexError, TypeError):
                        continue
                    if item.get("tier") in TIERS:
                        self.tier[cid] = item["tier"]
            new = [c for c in todo if c in self.tier]
            if new:                                              # remember them for next time
                old = pd.read_csv(self.tier_path, dtype=str) if self.tier_path.exists() else pd.DataFrame(columns=["concept_id", "tier"])
                add = pd.DataFrame({"concept_id": new, "tier": [self.tier[c] for c in new]})
                pd.concat([old[~old.concept_id.isin(new)], add]).to_csv(self.tier_path, index=False)
        return {c: self.tier.get(c) or self._fallback_tier(found[c]) for c in found}

    # ------------------------------------------------------------------ extraction
    def extract(self, text, taxonomies=("ESCO", "Lightcast", "ONET"), verify=True, kind="job"):
        """-> (list of skill dicts sorted by tier and confidence, info dict)"""
        X = self.cfg["extract"]
        text = clean(text)
        p = self.cfg["prepare"]
        sents = sentences(text, p["min_sentence_chars"], p["max_sentence_chars"], 400)
        info = {"characters": len(text), "sentences": len(sents), "verified": bool(verify and self.llm.active)}
        taxonomies = tuple(t for t in ("ESCO", "Lightcast", "ONET") if t in taxonomies)
        if not sents or not taxonomies:
            return [], info
        if taxonomies not in self._search:
            self._search[taxonomies] = Searcher(self.E, self.S.source.values, taxonomies)
        allowed = set(np.where(self.S.source.isin(taxonomies).values)[0].tolist())

        Q = self.emb.encode(sents, is_query=True, show=False)
        near = self._search[taxonomies].top(Q, X["top_k_per_taxonomy"], X["min_cos"])
        best = {}
        for si, s in enumerate(sents):
            hits = keyword_hits(s, self.lex, allowed)
            scored = dict(near[si])
            for row in hits:
                scored.setdefault(row, float(Q[si] @ self.E[row]))
            for row, cos in scored.items():
                lexical = row in hits
                score = cos + (X["lexical_bonus"] if lexical else 0)
                if row not in best or score > best[row][0]:
                    best[row] = [score, cos, si, lexical or (row in best and best[row][3])]
        rows = sorted(best.items(), key=lambda kv: -kv[1][0])[:max(X["max_candidates_per_job"], 80)]
        if not rows:
            return [], info
        C = pd.DataFrame([[r, v[1], v[2], v[3]] for r, v in rows], columns=["row", "cos", "si", "lexical"])
        C["sentence"] = [sents[i] for i in C.si]
        C["rerank"] = self.rer.score(list(zip(C.sentence, self.rr_texts[C.row.values])), fallback=C.cos.values)
        C = C[(C["rerank"] >= X["min_rerank"]) | C.lexical].sort_values(["lexical", "rerank"], ascending=False).head(60).reset_index(drop=True)
        C["quote"] = ""
        if info["verified"] and len(C):
            context, rule = PROMPTS.get(kind, PROMPTS["job"])
            full = norm(text)
            verdicts, _ = llm_keep(self.llm, [context], rule,
                                   [[(self.S.name.values[r], self.S.text.values[r][:160], snt) for r, snt in zip(C.row, C.sentence)]],
                                   group=X.get("verify_group", 12))
            keep = np.zeros(len(C), dtype=bool)
            for k, (ok, q) in enumerate(verdicts[0]):
                if ok and len(norm(q)) >= 3 and norm(q) in full:
                    keep[k] = True
                    C.at[k, "quote"] = q
            C = C[keep]
        else:
            C = C[(C["rerank"] >= X["final_rerank_no_llm"]) | (C.lexical & (C["rerank"] >= X["min_rerank"]))]
        if C.empty:
            return [], info

        C["uid"] = self.S.uid.values[C.row.values]
        C["concept"] = C.uid.map(self.concept)
        found = {c: self.S.iloc[g.row.values] for c, g in C.groupby("concept")}
        tiers = self._tiers_for(found, verify)
        out = []
        for c, g in C.groupby("concept"):
            g = g.sort_values("rerank", ascending=False)
            sk = self.S.iloc[g.row.values]
            out.append({"skill": self.name.get(c, sk.name.iloc[0]), "tier": tiers[c],
                        "taxonomies": sorted(set(sk.source)), "confidence": round(float(g["rerank"].max()), 3),
                        "evidence": g.quote.iloc[0] or g.sentence.iloc[0], "sentence": g.sentence.iloc[0],
                        "exact_mention": bool(g.lexical.any()),
                        "ids": {s: i for s, i in zip(sk.source, sk.source_id) if i} or {s: u for s, u in zip(sk.source, sk.uid)}})
        order = {t: i for i, t in enumerate(TIERS)}
        out.sort(key=lambda d: (order.get(d["tier"], 9), -len(d["taxonomies"]), -d["confidence"]))
        info["skills"] = len(out)
        return out, info
