# ESCOX 4.0

ESCOX 4.0 reads a job ad, a job description or a CV and lists the skills in it.

It searches three skill taxonomies at once and tells you, for every skill, where in the text
it found it:

| Taxonomy | What it covers | Entries |
|---|---|---|
| ESCO 1.2.0 | European skills, competences and knowledge | 14,579 |
| Lightcast AI skills | Market list of AI skills | 529 |
| O*NET 31.0 | Software tools used in occupations | 8,753 |

Each skill is placed in one of four tiers:

- **Core AI skills**: building, training, deploying, using or governing AI systems
- **AI-supporting skills**: technical foundations of AI work, such as programming, statistics and cloud
- **General digital skills**: digital skills with no particular link to AI
- **Non-digital skills**: everything else

## Install

You need Python 3.10 or newer and a GPU with at least 16 GB of memory. The models are open and
are downloaded automatically the first time.

```bash
git clone <this repository>
cd ESCOX4
pip install -r requirements.txt
```

On a 16 GB GPU, open `config.yaml` and set `llm_4bit: true`.

## Use it

One job ad or job description:

```bash
python -m escox4.extract examples/job_ad.txt
```

A CV (text or PDF):

```bash
python -m escox4.extract examples/cv.txt --cv
python -m escox4.extract my_cv.pdf --cv
```

Text typed directly:

```bash
python -m escox4.extract --text "We are looking for a data scientist with Python, SQL and PyTorch experience."
```

Many documents at once (a folder of .txt and .pdf files, or a .jsonl file with one ad per line):

```bash
python -m escox4.extract my_ads_folder/
python -m escox4.extract examples/job_ads.jsonl
```

The first run builds the skill index, which takes a few minutes and is done only once.

## What you get

The skills are printed on screen and saved in the folder `escox4_output/`:

- `skills.csv` opens in Excel: document, skill, tier, taxonomies, confidence, evidence, identifiers
- `skills.json` holds the same for use in code

"Evidence" is the exact words of your text that show the skill is there.

## Web page

If you prefer a page where you paste text or upload a PDF:

```bash
python -m escox4.app
```

It prints a link to open in your browser.

## Options

| Option | What it does |
|---|---|
| `--cv` | the documents are CVs (default: job ads or job descriptions) |
| `--out FOLDER` | where to save the results |
| `--taxonomies ESCO,Lightcast` | search only some taxonomies |
| `--no-llm` | skip the language-model check: faster, but more wrong matches |
| `--config FILE` | use another settings file |

## How it works

1. The text is cut into sentences.
2. For each sentence, the closest skills in the three taxonomies are retrieved, by meaning and by
   exact wording.
3. A reranking model orders the candidates.
4. A language model checks each candidate and must quote the words that prove it. A skill is
   kept only if that quote is really in your text.
5. Each kept skill gets its tier.

## Google Colab

```python
!git clone <this repository>
%cd ESCOX4
!pip -q install -r requirements.txt
!python -m escox4.extract examples/job_ad.txt
```

Choose a GPU runtime first (Runtime → Change runtime type).

## Check the installation without a GPU

In `config.yaml` set `embed_backend: hash`, `rerank_backend: none` and `llm_backend: mock`.
Everything then runs on a laptop in seconds. The skills returned in this mode are not
meaningful: it only shows that the installation works.

## Models

| Purpose | Model |
|---|---|
| Finding candidate skills | Qwen/Qwen3-Embedding-0.6B |
| Reranking | BAAI/bge-reranker-v2-m3 |
| Checking and tiers | Qwen/Qwen2.5-7B-Instruct |

You can change them in `config.yaml`.

## What is in the repository

```
escox4/            the code
config.yaml        all settings, with comments
data/taxonomies/   the three taxonomies in one table
examples/          an invented job ad, an invented CV and three invented ads in one file
```

## Data and licences

- **ESCO** is published by the European Commission and may be reused with attribution.
- **O*NET** 31.0 data is licensed under CC BY 4.0 (U.S. Department of Labor, Employment and
  Training Administration).
- **Lightcast** skill names and identifiers come from Lightcast's published lists. Check
  Lightcast's terms before you redistribute them.

## Acknowledgement

ESCOX 4.0 is developed within the SKILLAB project, funded by the European Union's Horizon Europe
programme under grant agreement No 101132663.
