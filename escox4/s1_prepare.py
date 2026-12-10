"""Step 1 - clean the job ads, remove duplicates, split them, cut them into sentences.

    python -m escox4.s1_prepare [--config config.yaml] [--jobs path.jsonl]

Outputs in work/: jobs.parquet, sentences.parquet, prepare_report.txt
"""
import argparse
import hashlib
import html
import json
import re
from collections import Counter

import pandas as pd

from .common import load_cfg, log, norm, squash, stable_hash, work

TAG = re.compile(r"<[^>]+>")
# AI roles are defined from the TITLE only, so the definition does not depend on extracted skills.
AI_TITLE = re.compile(
    r"machine[- ]learning|deep[- ]learning|artificial intelligence|intelligence artificielle|"
    r"k(ü|ue)nstliche intelligenz|maskininl(ä|a)rning|τεχνητ\w+ νοημοσ\w+|μηχανικ\w+ μ(ά|α)θησ\w+|"
    r"data scien|computer vision|natural language|generative|gen ?ai\b|mlops|\bllms?\b|\bnlp\b|"
    r"\bAI\b|\bIA\b|\bKI\b|\bML\b", re.I)
AI_TITLE_CASE = re.compile(r"\bAI\b|\bIA\b|\bKI\b|\bML\b")           # these four must be upper-case
AI_TITLE_FREE = re.compile(AI_TITLE.pattern.replace(r"|\bAI\b|\bIA\b|\bKI\b|\bML\b", ""), re.I)
SPLIT = re.compile(r"(?:\n+|(?<=[.!?;:])\s+(?=[A-ZÀ-ÖØ-ÞΑ-Ω0-9\"'(])|\s[•·▪●■►✔✓*]\s|\s[-–—]\s(?=[A-ZÀ-Ö]))")


def clean(text):
    text = html.unescape(str(text or ""))
    text = TAG.sub("\n", text).replace("\r", "\n").replace("\xa0", " ").replace("​", "")
    return "\n".join(squash(l) for l in text.split("\n") if squash(l))


def is_ai_title(title):
    t = str(title or "")
    return bool(AI_TITLE_FREE.search(t) or AI_TITLE_CASE.search(t))


def sentences(text, lo, hi, cap):
    out = []
    for part in SPLIT.split(text):
        part = squash(part).strip("-–—•·*: ")
        if len(part) < lo:
            continue
        while len(part) > hi:                       # very long run-on: cut at the last space
            cut = part.rfind(" ", 0, hi)
            cut = cut if cut > lo else hi
            out.append(part[:cut])
            part = part[cut:].strip()
        if len(part) >= lo:
            out.append(part)
        if len(out) >= cap:
            break
    return out[:cap]


def assign_split(job_id, shares):
    r, acc = stable_hash(f"split-{job_id}") / 10**6, 0.0
    for name, share in shares.items():
        acc += share
        if r < acc:
            return name
    return list(shares)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--jobs")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    p = cfg["prepare"]
    path = a.jobs or cfg["paths"]["jobs"]

    log(f"Reading {path}")
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                bad += 1
    log(f"{len(rows)} jobs read ({bad} unreadable lines skipped)")

    seen, jobs, sents, dups, empty = set(), [], [], 0, 0
    for j in rows:
        title, desc = squash(j.get("title")), clean(j.get("description"))
        if len(desc) < 200:
            empty += 1
            continue
        key = hashlib.md5(norm(desc)[:4000].encode("utf-8")).hexdigest()   # same text = same ad, whatever the source
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        jid = str(j.get("id"))
        date = str(j.get("upload_date") or "")
        ss = [title] + sentences(desc, p["min_sentence_chars"], p["max_sentence_chars"], p["max_sentences_per_job"])
        jobs.append({
            "job_id": jid, "source": j.get("source"), "country": j.get("location_code"),
            "year": int(date[:4]) if date[:4].isdigit() else None, "upload_date": date or None,
            "title": title, "description": desc, "sample_type": j.get("sample_type"),
            "ai_title": is_ai_title(title), "split": assign_split(jid, p["split"]),
            "n_sentences": len(ss), "sectors": json.dumps(j.get("sectors") or [], ensure_ascii=False),
            "escox1_skills": json.dumps(j.get("skills") or []),            # the tracker's existing tags = baseline
            "occupations": json.dumps(j.get("occupations") or []),
        })
        sents += [{"job_id": jid, "sent_id": i, "text": s} for i, s in enumerate(ss)]

    J, S = pd.DataFrame(jobs), pd.DataFrame(sents)
    J.to_parquet(work(cfg, "jobs.parquet"), index=False)
    S.to_parquet(work(cfg, "sentences.parquet"), index=False)

    rep = [f"jobs read: {len(rows)}", f"too short / empty: {empty}", f"duplicates removed: {dups}",
           f"jobs kept: {len(J)}", f"sentences: {len(S)} (mean {len(S) / max(len(J), 1):.1f} per job)",
           f"AI-titled jobs: {int(J.ai_title.sum())} ({J.ai_title.mean():.1%})"]
    for col in ("split", "sample_type", "source", "country", "year"):
        rep.append(f"{col}: " + ", ".join(f"{k}={v}" for k, v in Counter(J[col].astype(str)).most_common(15)))
    rep.append("AI-titled by sample_type: " + J.groupby("sample_type").ai_title.sum().astype(int).to_dict().__str__())
    work(cfg, "prepare_report.txt").write_text("\n".join(rep), encoding="utf-8")
    for r in rep:
        log("  " + r)
    log("Step 1 done -> jobs.parquet, sentences.parquet")


if __name__ == "__main__":
    main()
