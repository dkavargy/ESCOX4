"""Model wrappers. Each has a real backend for Colab and a tiny stand-in so the whole
pipeline can be smoke-tested on a CPU in seconds (the stand-ins are NOT for results)."""
import json
import re
import zlib

import numpy as np

from .common import log, norm


# ----------------------------------------------------------------------------- embeddings
class Embedder:
    def __init__(self, cfg):
        m = cfg["models"]
        self.backend = m["embed_backend"]
        self.batch = m["embed_batch"]
        self.instruction = m.get("query_instruction") or ""
        if self.backend == "st":
            import torch
            from sentence_transformers import SentenceTransformer
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            kw = {"torch_dtype": torch.float16} if dev == "cuda" else {}
            log(f"Loading embedding model {m['embed_model']} on {dev} ...")
            self.model = SentenceTransformer(m["embed_model"], device=dev, model_kwargs=kw)
            self.model.max_seq_length = m["embed_max_len"]
        elif self.backend == "hash":
            log("Embedding backend 'hash' (smoke test only - results are meaningless)")
        else:
            raise ValueError(self.backend)

    def encode(self, texts, is_query=False, show=True):
        texts = list(texts)
        if self.backend == "hash":
            return _hash_embed(texts)
        kw = {"prompt": self.instruction} if (is_query and self.instruction) else {}
        e = self.model.encode(texts, batch_size=self.batch, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=show, **kw)
        return e.astype(np.float32)


def _hash_embed(texts, dim=768):
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        s = " " + norm(t)[:400] + " "
        for n in (3, 4, 5):
            for j in range(len(s) - n + 1):
                out[i, zlib.crc32(s[j:j + n].encode()) % dim] += 1.0
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    return out


# ----------------------------------------------------------------------------- reranker
class Reranker:
    def __init__(self, cfg):
        m = cfg["models"]
        self.backend = m["rerank_backend"]
        self.batch = m["rerank_batch"]
        if self.backend == "st":
            import torch
            from sentence_transformers import CrossEncoder
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            log(f"Loading reranker {m['rerank_model']} on {dev} ...")
            self.model = CrossEncoder(m["rerank_model"], device=dev, max_length=m["rerank_max_len"])
        elif self.backend != "none":
            raise ValueError(self.backend)

    def score(self, pairs, fallback):
        """pairs: list of (sentence, skill text). Returns scores in 0..1."""
        if self.backend == "none" or not pairs:
            return np.asarray(fallback, dtype=np.float32)
        s = np.asarray(self.model.predict(pairs, batch_size=self.batch, show_progress_bar=False), dtype=np.float32)
        if s.size and (s.min() < 0 or s.max() > 1):  # raw logits -> probabilities
            s = 1 / (1 + np.exp(-s))
        return s


# ----------------------------------------------------------------------------- LLM
class LLM:
    def __init__(self, cfg, model=None):
        m = dict(cfg["models"])
        if model:
            m["llm_model"] = model
        self.backend = m["llm_backend"]
        self.batch = m["llm_batch"]
        self.max_new = m["llm_max_new_tokens"]
        if self.backend == "hf":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            log(f"Loading LLM {m['llm_model']} ...")
            self.tok = AutoTokenizer.from_pretrained(m["llm_model"], padding_side="left")
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            kw = {"device_map": "auto"}
            if m.get("llm_4bit"):
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
            else:
                kw["torch_dtype"] = torch.float16
            self.model = AutoModelForCausalLM.from_pretrained(m["llm_model"], **kw)
            self.model.eval()
            if torch.cuda.is_available():                         # long prompts in big batches do not fit a small GPU
                gb = torch.cuda.get_device_properties(0).total_memory / 1e9
                big = sum(p.numel() for p in self.model.parameters()) > 10e9
                cap = 8 if gb >= 32 else 4 if gb >= 20 else (2 if big else 4)
                if self.batch > cap:
                    log(f"   GPU has {gb:.0f} GB: using batches of {cap} prompts instead of {self.batch}")
                    self.batch = cap
        elif self.backend not in ("none", "mock"):
            raise ValueError(self.backend)

    @property
    def active(self):
        return self.backend != "none"

    def chat(self, prompts, system="You are a careful labour-market analyst. Answer with JSON only.", bar=None):
        """prompts: list of user messages. Returns list of raw text answers.
        bar: text for a progress bar (shown when there is more than one batch); None = no bar."""
        if self.backend == "mock":
            return [_mock_answer(p) for p in prompts]
        import torch
        out = []
        steps = range(0, len(prompts), self.batch)
        if bar and len(prompts) > self.batch:
            try:
                from tqdm import tqdm
                steps = tqdm(steps, desc=bar, unit="batch", dynamic_ncols=True, mininterval=2)
            except ImportError:
                pass
        for i in steps:
            chunk = prompts[i:i + self.batch]
            texts = [self.tok.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": p}],
                tokenize=False, add_generation_prompt=True) for p in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=6000).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
            for g in gen:
                out.append(self.tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True))
        return out


def parse_json(text, default):
    """Pull the first JSON array or object out of an LLM answer; never raises."""
    if not text:
        return default
    text = re.sub(r"```(?:json)?", "", text)
    for opener, closer in (("[", "]"), ("{", "}")):
        a, b = text.find(opener), text.rfind(closer)
        if a != -1 and b > a:
            try:
                return json.loads(text[a:b + 1])
            except ValueError:
                continue
    return default


_OBJ = re.compile(r'\{\s*"id"\s*:\s*"?(\d+)"?\s*(?:,\s*"ok"\s*:\s*(true|false)\s*)?(?:,\s*"quote"\s*:\s*"(.*?)"\s*)?\}', re.S)


def parse_kept(text):
    """Read the verifier's answer: {candidate number: quote} for the candidates it kept.
    Returns None when the answer cannot be used at all. Survives answers that were cut off
    mid-way or contain unescaped quotation marks, by reading the objects one by one."""
    if text is None:
        return None
    t = re.sub(r"```(?:json)?", "", text).strip()
    parsed = parse_json(t, None)
    if isinstance(parsed, dict):
        parsed = [parsed]
    if isinstance(parsed, list):
        out = {}
        for it in parsed:
            if isinstance(it, dict) and str(it.get("id", "")).strip().isdigit() and it.get("ok", True):
                out[int(str(it["id"]).strip())] = str(it.get("quote") or "")
        return out
    found = _OBJ.findall(t)
    if found:
        return {int(i): q.replace('\\"', '"') for i, ok, q in found if ok != "false"}
    return {} if t.replace(" ", "") in ("[]", "") and t != "" else None


def _mock_answer(prompt):
    """Smoke-test stand-in: accepts a candidate when its name appears in its evidence sentence."""
    if "PRELABEL TASK" in prompt:
        ad = norm(prompt.split("ADVERTISEMENT:")[1].split("SKILLS:")[0])
        items = re.findall(r"^(\d+)\. (.+?) \|\| ", prompt, flags=re.M)
        ai = re.compile(r"learning|neural|artificial|vision|pytorch|tensorflow", re.I)
        out = []
        for i, n in items:
            ok = norm(n.split("(")[0]) in ad
            out.append({"id": int(i), "required": ok, "tier": ("ai_specific" if ai.search(n) else "other") if ok else "",
                        "reason": "named in the ad" if ok else "not found in the ad"})
        return json.dumps(out)
    if "TIER TASK" in prompt:
        items = re.findall(r"^(\d+)\. (.+)$", prompt, flags=re.M)
        ai = re.compile(r"learning|neural|artificial|vision|language|llm|generative|pytorch|tensorflow|ai\b", re.I)
        en = re.compile(r"python|data|statistic|sql|spark|cloud|algorithm", re.I)
        return json.dumps([{"id": int(i), "tier": "ai_specific" if ai.search(n) else
                            "ai_enabling" if en.search(n) else "general_digital"} for i, n in items])
    res = []
    for cid, name, sent in re.findall(r"^\[(\d+)\] skill: (.+?) \|\| (?:meaning: .*? \|\| )?sentence: (.+)$",
                                      prompt, flags=re.M):
        base = norm(name.split("(")[0])
        ok = bool(base) and base in norm(sent)
        res.append({"id": int(cid), "ok": ok, "quote": sent[:80] if ok else ""})
    return json.dumps(res)
