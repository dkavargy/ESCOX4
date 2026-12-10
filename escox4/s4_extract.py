"""Step 4 - extract skills from the job ads, from all three taxonomies at once.

    python -m escox4.s4_extract [--config config.yaml] [--splits tune,eval,case] [--limit N]
                                [--tag main] [--taxonomies ESCO,Lightcast,ONET] [--no-rerank] [--no-llm]

For every ad:  retrieve (meaning + exact keywords)  ->  rerank  ->  LLM verification with a
quoted proof  ->  the quote is checked against the ad text by code.

Results are written in chunks to work/extractions/<tag>/part_XXXXX.parquet. If the run stops,
start the same command again: finished chunks are skipped. Use a different --tag for each
ablation (for example --tag esco_only --taxonomies ESCO).
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import load_cfg, log, need, norm, progress, work
from .models import LLM, Embedder, Reranker, parse_kept

VERIFY_PROMPT = """{context}

Below are candidate skills. Each comes with the sentence of the document that suggested it.
{rule}
Keep a candidate when the sentence names it, clearly describes it, or names a tool or method that belongs to it
(a sentence asking for PyTorch also supports "deep learning"). The same sentence may support several candidates.
For each candidate you keep, copy up to ten words of its sentence that prove it into "quote", exactly as written.
Answer with a JSON list of the candidates you KEEP only, like [{{"id": 1, "quote": "experience with PyTorch"}}].
If none should be kept, answer [].

{cands}"""
JOB_RULE = ("Keep a candidate only if the advertisement asks for, uses or involves that skill, knowledge or tool. "
            "Drop it if the sentence is about something else, is only company self-description, or the match is superficial.")


def rerank_text(S, mode):
    """What the reranker reads for each skill. Long definitions drown the skill name and are scored
    unfairly low next to short tool names, so by default only the name and a short gloss are used."""
    if mode == "full":
        return S.text.values
    if mode == "name":
        return S.name.values
    desc = S.description.fillna("").astype(str).str.slice(0, 90)
    return np.where((S.source == "ESCO") & (desc != ""), S.name + ": " + desc, S.name + np.where(S.group.fillna("") != "", " (" + S.group.fillna("") + ")", "")).astype(object)


def llm_keep(llm, contexts, rule, cand_lists, group=12):
    """Ask the LLM about the candidates of each document, a few at a time.
    contexts[i]: first line of the prompt for document i; cand_lists[i]: its candidates as (name, meaning, sentence).
    Returns, per document, a list of (verdict, quote): verdict True / False, or None when no usable answer came back."""
    jobs = []                                                    # (document, start, size)
    for d, cands in enumerate(cand_lists):
        jobs += [(d, i, min(group, len(cands) - i)) for i in range(0, len(cands), group)]
    out = [[(None, "")] * len(c) for c in cand_lists]
    stats = {"prompts": 0, "unreadable": 0, "retried": 0}

    def ask(batch):
        prompts = [VERIFY_PROMPT.format(context=contexts[d], rule=rule, cands="\n".join(
            f"[{k + 1}] skill: {n} || meaning: {m} || sentence: {s}" for k, (n, m, s) in enumerate(cand_lists[d][i:i + size])))
            for d, i, size in batch]
        stats["prompts"] += len(prompts)
        failed = []
        for (d, i, size), ans in zip(batch, llm.chat(prompts, bar="LLM check")):
            kept = parse_kept(ans)
            if kept is None:
                failed.append((d, i, size))
                continue
            for k in range(size):
                out[d][i + k] = (k + 1 in kept, kept.get(k + 1, ""))
        return failed

    failed = ask(jobs)
    if failed:                                                   # one more try, in halves
        stats["retried"] = len(failed)
        halves = []
        for d, i, size in failed:
            h = max(1, size // 2)
            halves += [(d, i, h)] + ([(d, i + h, size - h)] if size > h else [])
        stats["unreadable"] = len(ask(halves))
    return out, stats


class Searcher:
    """Nearest skills for a batch of sentence vectors, per taxonomy. Uses the GPU when there is one."""

    def __init__(self, E, sources, taxonomies):
        self.cols = {t: np.where(sources == t)[0] for t in taxonomies}
        try:
            import torch
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.E = torch.from_numpy(E).to(self.dev)
        except ImportError:
            self.torch, self.E = None, E

    def top(self, Q, k, min_cos):
        """-> list (one per sentence) of [(skill_row, cos), ...]"""
        out = [[] for _ in range(len(Q))]
        for start in range(0, len(Q), 2048):
            q = Q[start:start + 2048]
            if self.torch is not None:
                sims = self.torch.from_numpy(q).to(self.dev) @ self.E.T
            for t, cols in self.cols.items():
                kk = min(k, len(cols))
                if self.torch is not None:
                    v, ix = self.torch.topk(sims[:, self.torch.from_numpy(cols).to(self.dev)], kk, dim=1)
                    v, ix = v.float().cpu().numpy(), ix.cpu().numpy()
                else:
                    s = q @ self.E[cols].T
                    ix = np.argpartition(-s, kk - 1, axis=1)[:, :kk]
                    v = np.take_along_axis(s, ix, axis=1)
                for r in range(len(q)):
                    out[start + r] += [(int(cols[ix[r, c]]), float(v[r, c])) for c in range(kk) if v[r, c] >= min_cos]
        return out


def keyword_hits(sentence, lex, allowed):
    toks = norm(sentence).split()
    hits = set()
    for n in range(1, 7):
        for i in range(len(toks) - n + 1):
            for row in lex.get(" ".join(toks[i:i + n]), ()):
                if row in allowed:
                    hits.add(row)
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--splits", default="tune,eval,case")
    ap.add_argument("--limit", type=int, default=0, help="only a random sample of N jobs, half AI-titled (for a quick run)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--taxonomies", default="")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    X = cfg["extract"]
    if a.no_rerank:
        cfg["models"]["rerank_backend"] = "none"
    if a.no_llm:
        cfg["models"]["llm_backend"] = "none"
    taxonomies = [t.strip() for t in a.taxonomies.split(",") if t.strip()] or X["taxonomies"]

    J = pd.read_parquet(need(work(cfg, "jobs.parquet"), "s1_prepare"))
    SENT = pd.read_parquet(work(cfg, "sentences.parquet"))
    S = pd.read_parquet(need(work(cfg, "skills.parquet"), "s2_embed"))
    E = np.load(work(cfg, "skills_emb.npy"))
    with open(work(cfg, "lexicon.json"), encoding="utf-8") as f:
        lex = json.load(f)
    concept = dict(zip(*[pd.read_csv(need(work(cfg, "concepts.csv"), "s3_align"))[c] for c in ("uid", "concept_id")]))
    allowed = set(np.where(S.source.isin(taxonomies).values)[0].tolist())

    J = J[J.split.isin(a.splits.split(","))].sort_values("job_id").reset_index(drop=True)
    if a.limit and a.limit < len(J):                               # a fixed random sample: half AI-titled, half not
        ai, bg = J[J.ai_title], J[~J.ai_title]
        n_ai = min(len(ai), a.limit // 2)
        J = pd.concat([ai.sample(n_ai, random_state=42), bg.sample(min(len(bg), a.limit - n_ai), random_state=42)])
        J = J.sort_values("job_id").reset_index(drop=True)
        log(f"--limit {a.limit}: random sample of {len(J)} jobs ({n_ai} AI-titled), spread over "
            f"{J.source.nunique()} sources")
    out_dir = work(cfg, "extractions") / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run.json", "w") as f:
        json.dump({"taxonomies": taxonomies, "splits": a.splits, "models": cfg["models"], "extract": X}, f, indent=1)
    chunks = [J.iloc[i:i + X["chunk_jobs"]] for i in range(0, len(J), X["chunk_jobs"])]
    todo = [(n, c) for n, c in enumerate(chunks) if not (out_dir / f"part_{n:05d}.parquet").exists()]
    log(f"run '{a.tag}': taxonomies={taxonomies}  rerank={cfg['models']['rerank_backend']}  llm={cfg['models']['llm_backend']}")
    log(f"{len(J)} jobs in {len(chunks)} chunks; {len(chunks) - len(todo)} chunks already done, {len(todo)} to do")
    if not todo:
        return

    emb, rer, llm = Embedder(cfg), Reranker(cfg), LLM(cfg)
    search = Searcher(E, S.source.values, taxonomies)
    by_job = {k: g for k, g in SENT[SENT.job_id.isin(J.job_id)].groupby("job_id")}
    names, texts, sources, uids = S.name.values, S.text.values, S.source.values, S.uid.values
    rr_texts = rerank_text(S, X.get("rerank_text", "short"))
    llm_stats = {"prompts": 0, "unreadable": 0, "retried": 0}
    t0, done_jobs = time.time(), 0

    for n, chunk in todo:
        sent = pd.concat([by_job[j] for j in chunk.job_id if j in by_job], ignore_index=True)
        Q = emb.encode(sent.text.tolist(), is_query=True, show=False)
        near = search.top(Q, X["top_k_per_taxonomy"], X["min_cos"])

        # ---- candidates per job: best sentence for each skill
        cand = defaultdict(dict)                                   # job -> skill_row -> [score, cos, sent_idx, lexical]
        for si, (jid, text) in enumerate(zip(sent.job_id.values, sent.text.values)):
            hits = keyword_hits(text, lex, allowed)
            scored = dict(near[si])
            for row in hits:
                scored.setdefault(row, float(Q[si] @ E[row]))
            for row, cos in scored.items():
                lexical = row in hits
                score = cos + (X["lexical_bonus"] if lexical else 0.0)
                old = cand[jid].get(row)
                if old is None or score > old[0]:
                    cand[jid][row] = [score, cos, si, lexical or bool(old and old[3])]
        rows = []
        for jid, d in cand.items():
            for row, (score, cos, si, lexical) in sorted(d.items(), key=lambda kv: -kv[1][0])[:X["max_candidates_per_job"]]:
                rows.append([jid, row, cos, si, lexical])
        C = pd.DataFrame(rows, columns=["job_id", "row", "cos", "si", "lexical"])
        if C.empty:
            C.assign(rerank=[]).to_parquet(out_dir / f"part_{n:05d}.parquet", index=False)
            continue

        # ---- rerank
        C["sentence"] = sent.text.values[C.si.values]
        C["sent_id"] = sent.sent_id.values[C.si.values]
        C["rerank"] = rer.score(list(zip(C.sentence, rr_texts[C.row.values])), fallback=C.cos.values)
        C = C[(C["rerank"] >= X["min_rerank"]) | C.lexical]
        C = (C.sort_values(["job_id", "lexical", "rerank"], ascending=[True, False, False])
               .groupby("job_id").head(X["max_verify_per_job"]).reset_index(drop=True))

        # ---- LLM verification with a quoted proof, then the quote is checked by code
        C["llm_ok"], C["quote"], C["quote_ok"] = None, "", False
        if llm.active:
            title = dict(zip(chunk.job_id, chunk.title))
            fulltext = {j: norm(t + " " + d) for j, t, d in zip(chunk.job_id, chunk.title, chunk.description)}
            groups = [g for _, g in C.groupby("job_id", sort=False)]
            verdicts, st = llm_keep(
                llm, [f"Job title: {title[g.job_id.iloc[0]]}" for g in groups], JOB_RULE,
                [[(names[r], texts[r][:160], snt) for r, snt in zip(g.row, g.sentence)] for g in groups],
                group=X.get("verify_group", 12))
            for k in llm_stats:
                llm_stats[k] += st[k]
            for g, vs in zip(groups, verdicts):
                for ix, (ok, q) in zip(g.index, vs):
                    if ok is None:
                        continue                                    # no usable answer: stays unverified (NA), not "rejected"
                    C.at[ix, "llm_ok"] = bool(ok)
                    if ok:
                        C.at[ix, "quote"] = q
                        C.at[ix, "quote_ok"] = len(norm(q)) >= 3 and norm(q) in fulltext[g.job_id.iloc[0]]
            C["final"] = (C.llm_ok == True) & C.quote_ok          # noqa: E712
        else:
            C["final"] = (C["rerank"] >= X["final_rerank_no_llm"]) | (C.lexical & (C["rerank"] >= X["min_rerank"]))

        C["uid"], C["source"], C["name"] = uids[C.row.values], sources[C.row.values], names[C.row.values]
        C["concept_id"] = C.uid.map(concept)
        C["llm_ok"] = C["llm_ok"].astype("boolean")
        C[["job_id", "uid", "source", "name", "concept_id", "sent_id", "sentence", "cos", "lexical", "rerank",
           "llm_ok", "quote", "quote_ok", "final"]].to_parquet(out_dir / f"part_{n:05d}.parquet", index=False)
        done_jobs += len(chunk)
        log(f"chunk {n + 1}/{len(chunks)} saved: {len(chunk)} jobs, {len(C)} candidates checked, "
            f"{int(C.final.sum())} skills accepted ({C.final.sum() / max(len(chunk), 1):.1f} per job)")
        progress(done_jobs, sum(len(c) for _, c in todo), t0, 1, "jobs")

    P = pd.concat([pd.read_parquet(p) for p in sorted(out_dir.glob("part_*.parquet"))], ignore_index=True)
    F = P[P.final]
    log(f"run '{a.tag}' total: {len(F)} accepted skills in {F.job_id.nunique()} jobs; by taxonomy: "
        + ", ".join(f"{k}={v}" for k, v in F.source.value_counts().items()))
    if llm.active and llm_stats["prompts"]:
        log(f"LLM prompts this run: {llm_stats['prompts']}, retried {llm_stats['retried']}, "
            f"still unreadable {llm_stats['unreadable']}")
        log(f"candidates left unverified because no usable answer came back: {int(P.llm_ok.isna().sum())} of {len(P)}")
    if llm.active and len(P):
        log(f"LLM said yes to {P.llm_ok.fillna(False).mean():.0%} of candidates; "
            f"{(P.llm_ok.fillna(False) & ~P.quote_ok).sum()} accepted answers were dropped because the quote was not in the ad")
    log("Step 4 done")


if __name__ == "__main__":
    main()
