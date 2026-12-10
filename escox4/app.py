"""ESCOX 4.0 - graphical interface.

    python -m escox4.app [--config config.yaml] [--no-share]

Paste a job advertisement or a CV, or upload a PDF. ESCOX 4.0 extracts the skills from ESCO,
Lightcast and O*NET together and reports them by category. In Colab this prints a public link.
"""
import argparse
import csv
import html
import inspect
import json
import tempfile
import time
from pathlib import Path

TIER_INFO = [   # key, title, one-line meaning, colour
    ("ai_specific", "Core AI skills", "Building, training, deploying or governing AI systems", "#5B2A86"),
    ("ai_enabling", "AI-supporting skills", "Technical foundations that AI work builds on", "#0F8B8D"),
    ("general_digital", "General digital skills", "Digital skills with no particular link to AI", "#C98A00"),
    ("other", "Non-digital skills", "Everything that is not a digital skill", "#7A8499"),
]
TAX = [("ESCO", "E", "ESCO, the European classification"), ("Lightcast", "L", "Lightcast, built from job-market data"),
       ("ONET", "O", "O*NET, the United States classification")]

LOGO = """<svg viewBox="0 0 64 64" width="54" height="54" role="img" aria-label="ESCOX 4.0 logo">
<rect width="64" height="64" rx="15" fill="#14213D"/>
<path d="M12 14 L32 32 M12 32 L32 32 M12 50 L32 32" stroke="#9FB3D9" stroke-width="3.2" stroke-linecap="round" fill="none"/>
<circle cx="12" cy="14" r="4.2" fill="#5B2A86" stroke="#F7F9FC" stroke-width="1.6"/>
<circle cx="12" cy="32" r="4.2" fill="#0F8B8D" stroke="#F7F9FC" stroke-width="1.6"/>
<circle cx="12" cy="50" r="4.2" fill="#E0A100" stroke="#F7F9FC" stroke-width="1.6"/>
<path d="M32 32 L52 14 M32 32 L52 50" stroke="#F7F9FC" stroke-width="5.4" stroke-linecap="round" fill="none"/>
<circle cx="32" cy="32" r="5.6" fill="#F7F9FC"/></svg>"""

HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700'
        '&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap" rel="stylesheet">')

CSS = """
.gradio-container{max-width:1240px!important;font-family:'IBM Plex Sans',system-ui,sans-serif!important;background:#F7F9FC!important}
.gradio-container,.gradio-container.dark{--color-accent:#14213D;--color-accent-soft:#E6EAF3;--checkbox-background-color-selected:#14213D;
--checkbox-border-color-selected:#14213D;--checkbox-border-color-focus:#0F8B8D;--checkbox-label-border-color-selected:#14213D;
--checkbox-label-background-fill-selected:#EEF1F7;--input-border-color-focus:#0F8B8D;--loader-color:#0F8B8D;--slider-color:#14213D}
footer{display:none!important}
.ex-head{display:flex;align-items:center;gap:16px;padding:6px 2px 4px}
.ex-word{font-family:'Bricolage Grotesque','IBM Plex Sans',sans-serif;font-weight:700;font-size:38px;line-height:1;letter-spacing:-.02em;color:#14213D}
.ex-word sup{font-size:.42em;font-weight:500;letter-spacing:0;margin-left:5px;padding:3px 8px;border-radius:999px;background:#14213D;color:#F7F9FC;vertical-align:.95em}
.ex-sub{margin:5px 0 0;font-size:15.5px;color:#46516A;max-width:64ch}
#go{background:#14213D!important;color:#fff!important;border:0!important;font-weight:600!important;font-size:16px!important;min-height:50px;border-radius:12px!important}
#go:hover{background:#22386B!important}
#go:focus-visible{outline:3px solid #0F8B8D;outline-offset:2px}
.ex-res{color:#14213D;background:#fff;border:1px solid #DCE2EE;border-radius:18px;padding:26px 28px;min-height:420px}
.ex-res h2{font-family:'Bricolage Grotesque','IBM Plex Sans',sans-serif;font-weight:700;font-size:27px;line-height:1.2;letter-spacing:-.015em;margin:0 0 6px;color:#14213D}
.ex-meta{font-size:14px;color:#5A657D;margin:0 0 20px}
.ex-bar{display:flex;height:34px;border-radius:9px;overflow:hidden;background:#EEF1F7;margin:0 0 8px}
.ex-bar span{display:flex;align-items:center;justify-content:center;color:#fff;font-weight:600;font-size:14px;min-width:26px}
.ex-key{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:13.5px;color:#46516A;margin:0 0 24px}
.ex-key i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:7px;vertical-align:-1px}
.ex-tier{margin:0 0 24px}
.ex-tier h3{font-family:'Bricolage Grotesque','IBM Plex Sans',sans-serif;font-size:19px;font-weight:700;margin:0;padding-left:12px;border-left:5px solid var(--c);color:#14213D}
.ex-tier h3 small{font-weight:500;font-size:14px;color:#5A657D;margin-left:8px}
.ex-tier>p{font-size:13.5px;color:#5A657D;margin:3px 0 10px 17px}
.ex-row{display:grid;grid-template-columns:minmax(150px,34%) 82px 1fr;gap:14px;align-items:start;padding:10px 0 10px 17px;border-top:1px solid #EDF0F6}
.ex-name{font-weight:600;font-size:15.5px;line-height:1.3;color:#14213D}
.ex-src{display:flex;gap:4px;padding-top:1px}
.ex-src b{width:22px;height:22px;border-radius:50%;font-size:11.5px;font-weight:600;display:flex;align-items:center;justify-content:center;border:1.5px solid #C9D1E0;color:#AEB7C9;background:#fff}
.ex-src b.on{background:#14213D;border-color:#14213D;color:#fff}
.ex-ev{font-size:14px;line-height:1.45;color:#46516A;font-style:italic}
.ex-ev mark{background:#FFF1C2;color:#14213D;font-style:normal;padding:0 2px;border-radius:3px}
.ex-empty{text-align:left;padding:70px 8px 0;max-width:46ch}
.ex-empty h2{font-size:25px}
.ex-empty p{font-size:15.5px;line-height:1.55;color:#46516A}
.ex-legend{font-size:13px;color:#5A657D;margin-top:8px;padding-top:14px;border-top:1px solid #EDF0F6}
.ex-legend b{display:inline-flex;width:20px;height:20px;border-radius:50%;background:#14213D;color:#fff;font-size:11px;align-items:center;justify-content:center;margin:0 5px 0 12px}
.ex-legend b:first-child{margin-left:0}
.ex-err{background:#FFF4F2;border:1px solid #F0C4BC;color:#7A271A;border-radius:12px;padding:14px 16px;font-size:15px}
@media (max-width:760px){.ex-row{grid-template-columns:1fr 82px}.ex-ev{grid-column:1/-1}.ex-word{font-size:30px}.ex-res{padding:20px 16px}}
"""

HEADER = f"""<div class="ex-head">{LOGO}<div><div class="ex-word">ESCOX<sup>4.0</sup></div>
<p class="ex-sub">Find the skills in a job advertisement or a CV. Three taxonomies are searched together and every
skill is shown with the words that prove it.</p></div></div>"""

EMPTY = """<div class="ex-res"><div class="ex-empty"><h2>Your skills report appears here</h2>
<p>Paste a job advertisement or a CV on the left, or upload a PDF, then choose Extract skills.</p>
<p>Skills are sorted into core AI, AI-supporting, general digital and non-digital, so software knowledge is not
mistaken for AI expertise.</p></div></div>"""


def esc(s):
    return html.escape(str(s or ""))


def error_box(msg):
    return f'<div class="ex-res"><div class="ex-err">{esc(msg)}</div></div>'


def evidence_html(skill, around=110):
    """The sentence with the proving words highlighted; long sentences are trimmed around the proof."""
    sent, quote = skill["sentence"], skill["evidence"]
    i = sent.lower().find(quote.lower()) if quote and quote != sent else -1
    if i < 0:
        return esc(sent if len(sent) <= 2 * around + 40 else sent[:2 * around].rsplit(" ", 1)[0] + " ...")
    a, b = max(0, i - around), min(len(sent), i + len(quote) + around)
    if a > 0:
        a = sent.find(" ", a) + 1 or a
    if b < len(sent):
        b = sent.rfind(" ", 0, b) if sent.rfind(" ", 0, b) > i + len(quote) else b
    return (("... " if a > 0 else "") + esc(sent[a:i]) + f"<mark>{esc(sent[i:i + len(quote)])}</mark>"
            + esc(sent[i + len(quote):b]) + (" ..." if b < len(sent) else ""))


def render(skills, info, seconds):
    if not skills:
        why = ("No skills were found in this text. Check that it is a job advertisement or CV with at least a few "
               "full sentences, and that at least one taxonomy is selected.")
        return error_box(why)
    by = {k: [s for s in skills if s["tier"] == k] for k, *_ in TIER_INFO}
    n, n_ai = len(skills), len(by["ai_specific"])
    head = f"{n} skill{'s' if n != 1 else ''} found" + (f", {n_ai} of them core AI skills" if n_ai else ", none of them core AI skills")
    three = sum(1 for s in skills if len(s["taxonomies"]) >= 2)
    meta = (f"{three} confirmed by more than one taxonomy. Read {info['sentences']} sentences in {seconds:.0f} seconds. "
            + ("Each skill was checked against the text by the language model." if info["verified"]
               else "Language-model check was off, so expect more false matches."))
    bar = "".join(f'<span style="flex:{len(by[k])};background:{c}" title="{t}: {len(by[k])}">{len(by[k])}</span>'
                  for k, t, _, c in TIER_INFO if by[k])
    key = "".join(f'<span><i style="background:{c}"></i>{t}</span>' for k, t, _, c in TIER_INFO if by[k])
    parts = [f'<div class="ex-res"><h2>{head}</h2><p class="ex-meta">{meta}</p>'
             f'<div class="ex-bar" aria-hidden="true">{bar}</div><div class="ex-key">{key}</div>']
    for k, title, meaning, colour in TIER_INFO:
        if not by[k]:
            continue
        rows = []
        for s in by[k]:
            dots = "".join(f'<b class="{"on" if t in s["taxonomies"] else ""}" title="{d}'
                           f'{": found" if t in s["taxonomies"] else ": not found"}">{letter}</b>' for t, letter, d in TAX)
            rows.append(f'<div class="ex-row"><div class="ex-name">{esc(s["skill"])}</div>'
                        f'<div class="ex-src">{dots}</div><div class="ex-ev">{evidence_html(s)}</div></div>')
        parts.append(f'<section class="ex-tier" style="--c:{colour}"><h3>{title}<small>{len(by[k])}</small></h3>'
                     f'<p>{meaning}</p>{"".join(rows)}</section>')
    parts.append('<div class="ex-legend">Found in: ' + "".join(f"<b>{letter}</b>{d.split(',')[0]}" for _, letter, d in TAX)
                 + ". A filled circle means that taxonomy contains the skill and it was found there.</div></div>")
    return "".join(parts)


def read_pdf(path):
    from pypdf import PdfReader
    pages = [p.extract_text() or "" for p in PdfReader(path).pages]
    return "\n".join(pages)


def build(engine):
    import gradio as gr
    tier_name = {k: t for k, t, *_ in TIER_INFO}

    def run(text, pdf, kind, taxonomies, verify):
        t0 = time.time()
        try:
            if pdf:
                text = read_pdf(pdf if isinstance(pdf, str) else pdf.name)
                if len(text.strip()) < 200:
                    return error_box("This PDF has no readable text. It is probably a scanned image. "
                                     "Open it, copy the text and paste it instead."), None, None
            if not text or len(text.strip()) < 80:
                return error_box("Paste a job advertisement or a CV (a few sentences at least), or upload a PDF."), None, None
            if not taxonomies:
                return error_box("Select at least one taxonomy to search."), None, None
            skills, info = engine.extract(text, taxonomies=[t.split()[0].replace("O*NET", "ONET") for t in taxonomies],
                                          verify=verify, kind="cv" if kind.startswith("CV") else "job")
        except Exception as e:                                   # show the reason instead of a blank screen
            return error_box(f"Extraction stopped: {type(e).__name__}: {e}"), None, None
        rows = [[s["skill"], tier_name.get(s["tier"], s["tier"]), ", ".join(s["taxonomies"]).replace("ONET", "O*NET"),
                 s["confidence"], s["evidence"]] for s in skills]
        files = None
        if skills:
            d = Path(tempfile.mkdtemp(prefix="escox4_"))
            with open(d / "escox4_skills.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["skill", "category", "taxonomies", "confidence", "evidence", "identifiers"])
                w.writerows(r + [json.dumps(s["ids"], ensure_ascii=False)] for r, s in zip(rows, skills))
            with open(d / "escox4_skills.json", "w", encoding="utf-8") as f:
                json.dump({"summary": info, "skills": skills}, f, ensure_ascii=False, indent=1)
            files = [str(d / "escox4_skills.csv"), str(d / "escox4_skills.json")]
        return render(skills, info, time.time() - t0), rows, files

    kw = {"title": "ESCOX 4.0"}
    if "css" in inspect.signature(gr.Blocks.__init__).parameters:   # older Gradio takes the styling here
        kw.update(css=CSS, head=HEAD)
    with gr.Blocks(**kw) as demo:
        gr.HTML(HEADER)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=340):
                with gr.Tabs():
                    with gr.Tab("Paste text"):
                        text = gr.Textbox(lines=13, max_lines=22, show_label=False,
                                          placeholder="Paste the full text of a job advertisement or a CV here")
                    with gr.Tab("Upload a PDF"):
                        pdf = gr.File(label="PDF with selectable text. If you upload one, it is used instead of the pasted text.",
                                      file_types=[".pdf"], type="filepath")
                kind = gr.Radio(["Job advertisement", "CV"], value="Job advertisement", label="What is this document?")
                tax = gr.CheckboxGroup(["ESCO (Europe)", "Lightcast (job market)", "O*NET (United States)"],
                                       value=["ESCO (Europe)", "Lightcast (job market)", "O*NET (United States)"],
                                       label="Taxonomies to search")
                verify = gr.Checkbox(value=True, label="Check every skill against the text with the language model",
                                     info="Slower, but removes most false matches. Recommended.")
                go = gr.Button("Extract skills", variant="primary", elem_id="go")
            with gr.Column(scale=8, min_width=420):
                out = gr.HTML(EMPTY)
                with gr.Accordion("Table and downloads", open=False):
                    table = gr.Dataframe(headers=["Skill", "Category", "Found in", "Confidence", "Evidence"],
                                         wrap=True, interactive=False)
                    files = gr.File(label="Download the results (CSV for Excel, JSON for code)", file_count="multiple",
                                    interactive=False)
        go.click(run, [text, pdf, kind, tax, verify], [out, table, files])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--no-share", action="store_true", help="do not create a public link")
    a = ap.parse_args()
    from .engine import Engine
    demo = build(Engine(a.config))
    import gradio as gr
    kw = {"share": not a.no_share}
    params = inspect.signature(gr.Blocks.launch).parameters
    if "css" in params:                                          # newer Gradio takes the styling here
        kw.update(css=CSS, head=HEAD)
    demo.launch(**kw)


if __name__ == "__main__":
    main()
