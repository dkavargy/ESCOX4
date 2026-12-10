"""ESCOX 4.0 from the command line: skills of one or many job ads, job descriptions or CVs.

    python -m escox4.extract my_ad.txt
    python -m escox4.extract my_cv.pdf --cv
    python -m escox4.extract folder_with_ads/ --out results
    python -m escox4.extract --text "We are looking for a data scientist with Python and PyTorch ..."
    python -m escox4.extract ads.jsonl          (one ad per line, with the fields id, title, description)

Reads .txt, .md and .pdf files, a folder of them, or a .jsonl file. Writes skills.csv and
skills.json to the output folder and prints a summary.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from .common import load_cfg, log, work

TIER_NAME = {"ai_specific": "Core AI skill", "ai_enabling": "AI-supporting skill",
             "general_digital": "General digital skill", "other": "Non-digital skill"}
TEXT_TYPES = {".txt", ".md", ".text"}


def read_pdf(path):
    from pypdf import PdfReader
    return "\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)


def documents(paths, text):
    """-> list of (name, text)"""
    docs = []
    if text:
        docs.append(("text", text))
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            sys.exit(f"Not found: {p}")
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in TEXT_TYPES | {".pdf"}) if p.is_dir() else [p]
        for f in files:
            ext = f.suffix.lower()
            if ext == ".jsonl":
                with open(f, encoding="utf-8") as fh:
                    for i, line in enumerate(fh):
                        if line.strip():
                            j = json.loads(line)
                            body = " ".join(str(j.get(k) or "") for k in ("title", "description")).strip() or str(j.get("text") or "")
                            docs.append((str(j.get("id", f"{f.stem}_{i + 1}")), body))
            elif ext == ".pdf":
                docs.append((f.name, read_pdf(f)))
            elif ext in TEXT_TYPES:
                docs.append((f.name, f.read_text(encoding="utf-8", errors="replace")))
            else:
                sys.exit(f"Unsupported file type: {f.name}. Use .txt, .md, .pdf or .jsonl.")
    return docs


def main():
    ap = argparse.ArgumentParser(description="Extract skills from job ads, job descriptions or CVs.")
    ap.add_argument("inputs", nargs="*", help="files or folders (.txt, .md, .pdf, .jsonl)")
    ap.add_argument("--text", help="the text itself, instead of a file")
    ap.add_argument("--cv", action="store_true", help="the documents are CVs (default: job ads or job descriptions)")
    ap.add_argument("--taxonomies", default="ESCO,Lightcast,ONET", help="which taxonomies to search")
    ap.add_argument("--no-llm", action="store_true", help="skip the language-model check (faster, more false matches)")
    ap.add_argument("--out", default="escox4_output", help="folder for skills.csv and skills.json")
    ap.add_argument("--config")
    a = ap.parse_args()
    docs = documents(a.inputs, a.text)
    if not docs:
        ap.error("give at least one file or folder, or use --text")

    cfg = load_cfg(a.config)
    if not work(cfg, "skills_emb.npy").exists() or not work(cfg, "concepts.csv").exists():
        log("First run: building the skill index (done once, a few minutes on a GPU)")
        from . import build
        keep = sys.argv
        sys.argv = ["build"] + (["--config", a.config] if a.config else [])
        build.main()
        sys.argv = keep
    from .engine import Engine
    engine = Engine(a.config)
    taxonomies = [t.strip() for t in a.taxonomies.replace("O*NET", "ONET").split(",") if t.strip()]

    rows, full = [], []
    for k, (name, text) in enumerate(docs, 1):
        if len(text.strip()) < 80:
            log(f"[{k}/{len(docs)}] {name}: too little text, skipped (a scanned PDF has no readable text)")
            continue
        skills, info = engine.extract(text, taxonomies=taxonomies, verify=not a.no_llm, kind="cv" if a.cv else "job")
        log(f"[{k}/{len(docs)}] {name}: {len(skills)} skills from {info['sentences']} sentences")
        for s in skills:
            rows.append([name, s["skill"], TIER_NAME.get(s["tier"], s["tier"]), ", ".join(s["taxonomies"]).replace("ONET", "O*NET"),
                         s["confidence"], s["evidence"], json.dumps(s["ids"], ensure_ascii=False)])
        full.append({"document": name, "summary": info, "skills": [dict(s, tier=TIER_NAME.get(s["tier"], s["tier"])) for s in skills]})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "skills.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["document", "skill", "tier", "taxonomies", "confidence", "evidence", "identifiers"])
        w.writerows(rows)
    with open(out / "skills.json", "w", encoding="utf-8") as f:
        json.dump(full, f, ensure_ascii=False, indent=1)

    if len(full) == 1:
        print()
        for tier in TIER_NAME.values():
            names = [r[1] for r in rows if r[2] == tier]
            if names:
                print(f"{tier}s ({len(names)}): " + "; ".join(names))
    print(f"\n{len(rows)} skills from {len(full)} document(s). Saved to {out / 'skills.csv'} and {out / 'skills.json'}")


if __name__ == "__main__":
    main()
