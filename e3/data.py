"""Samples for E3: WikiText-103 language modeling, synthetic code retrieval, and SQuAD reading.

A sample holds token-id lists:
  prefix  always raw (chat header for QA; BOS or nothing for LM)
  doc     the context; the trainer splits it into raw head / compressed chunks / raw tail
  query   always raw (question plus assistant header; empty for LM)
  target  the scored tokens (answer plus end-of-turn token, or the LM continuation)
and "kind", "set" and "span": the token span inside doc that holds the needed information
(the queried fact, or the gold SQuAD answer inside its paragraph), used to report accuracy by where it ended up.

Retrieval comes in two template families. Family A (train + in-distribution eval) reuses the
phrasings of the earlier CPU calibration data. Family B uses different wording, colors and objects
and is never trained on, so it measures whether compression generalizes beyond the training template.
"""
import bisect
import random
import re

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

WIKITEXT = {
    "train": ["wikitext-103-raw-v1/train-00000-of-00002.parquet", "wikitext-103-raw-v1/train-00001-of-00002.parquet"],
    "validation": ["wikitext-103-raw-v1/validation-00000-of-00001.parquet"],
    "test": ["wikitext-103-raw-v1/test-00000-of-00001.parquet"],
}
SQUAD = {"train": "plain_text/train-00000-of-00001.parquet",
         "validation": "plain_text/validation-00000-of-00001.parquet"}

FAMILIES = {
    "A": {
        "colors": ["red", "blue", "yellow", "purple", "orange", "silver", "white", "black", "brown", "pink"],
        "objects": ["crate", "drawer", "cabinet", "folder", "box", "case", "bin", "trunk", "satchel", "canister"],
        "facts": ["Note: the {c} {o} is labeled with code {k}.",
                  "For reference, the label on the {c} {o} reads {k}.",
                  "The {c} {o} was tagged with the number {k}."],
        "questions": ["What code is the {c} {o} labeled with? Reply with only the code.",
                      "Which number is on the label of the {c} {o}? Answer with the number only."],
    },
    "B": {
        "colors": ["green", "gray", "golden", "teal", "maroon", "beige", "navy", "ivory", "olive", "violet"],
        "objects": ["locker", "basket", "envelope", "suitcase", "jar", "barrel", "backpack", "chest", "pouch", "carton"],
        "facts": ["Inventory log: the {o} marked {c} carries serial {k}.",
                  "Someone wrote the number {k} on the {c} {o}."],
        "questions": ["What serial number does the {c} {o} carry? Give just the number.",
                      "Which number was written on the {c} {o}? Respond with the number alone."],
    },
}


def clean(text):
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r" ([,.;:!?)])", r"\1", text)
    text = re.sub(r"([(]) ", r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't")
    return re.sub(r"\s+", " ", text).strip()


def wikitext_articles(split, cache_dir=None, max_articles=None):
    docs, current = [], []
    for name in WIKITEXT[split]:
        path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset", cache_dir=cache_dir)
        for line in pq.read_table(path).column("text").to_pylist():
            if re.fullmatch(r" = [^=].* = \n", line):
                if current:
                    docs.append(clean(" ".join(current)))
                current = []
                if max_articles and len(docs) >= max_articles:
                    return [d for d in docs if len(d) > 1500]
            elif line.strip() and not line.startswith(" = "):
                current.append(line)
    if current:
        docs.append(clean(" ".join(current)))
    return [d for d in docs if len(d) > 1500]


def squad_rows(split, cache_dir=None):
    path = hf_hub_download("rajpurkar/squad", SQUAD[split], repo_type="dataset", cache_dir=cache_dir)
    return pq.read_table(path, columns=["title", "context", "question", "answers"]).to_pylist()


class Format:
    """Chat-template pieces for QA samples, derived from the tokenizer's own template."""

    def __init__(self, tok):
        self.tok = tok
        marker, answer = "DOC", "ANS"
        if tok.chat_template:
            user = [{"role": "user", "content": marker}]
            text = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
            self.pre, self.post = text.split(marker)
            full = tok.apply_chat_template(user + [{"role": "assistant", "content": answer}], tokenize=False)
            self.end = self.ids(full.split(answer, 1)[1])[:1]
        else:
            self.pre, self.post, self.end = "", "\nAnswer:", self.ids("\n")[:1]
        self.bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        if self.bos and self.ids(self.pre)[:1] == self.bos:
            self.bos = []  # the template already starts with BOS

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def qa(self, doc, question, answer, span, kind, name):
        return {"kind": kind, "set": name, "prefix": self.bos + self.ids(self.pre), "doc": doc,
                "query": self.ids("\n" + question + self.post), "target": self.ids(answer) + self.end, "span": span,
                "answer": answer}


class TokenStream:
    """Concatenated token ids of many texts, with the offsets where each text starts."""

    def __init__(self, tok, texts, limit, sep=""):
        self.ids, self.starts, batch = [], [], []
        for text in texts:
            batch.append(sep + text)
            if len(batch) == 256:
                self._add(tok, batch)
                batch = []
                if len(self.ids) >= limit:
                    return
        if batch:
            self._add(tok, batch)

    def _add(self, tok, texts):
        for ids in tok(texts, add_special_tokens=False)["input_ids"]:
            self.starts.append(len(self.ids))
            self.ids.extend(ids)

    def window(self, rng, length):
        start = rng.randrange(0, len(self.ids) - length)
        return start, self.ids[start:start + length]


class Sampler:
    def __init__(self, tok, articles, squad=None, lm_tokens=20_000_000, filler_tokens=2_000_000, seed=0):
        self.tok, self.fmt = tok, Format(tok)
        rng = random.Random(seed)
        articles = list(articles)
        rng.shuffle(articles)
        self.lm = TokenStream(tok, articles, lm_tokens, sep="\n\n")
        sentences = (s for doc in articles for s in re.split(r"(?<=[.!?]) ", doc) if not re.search(r"\d", s))
        self.filler = TokenStream(tok, sentences, filler_tokens, sep=" ")
        self.squad = squad

    def lm_sample(self, rng, ctx_tokens, target_tokens, name="lm"):
        _, ids = self.lm.window(rng, ctx_tokens + target_tokens)
        return {"kind": "lm", "set": name, "prefix": list(self.fmt.bos), "doc": ids[:ctx_tokens],
                "query": [], "target": ids[ctx_tokens:], "span": None}

    def kv_sample(self, rng, ctx_tokens, family="A", n_facts=1, digits=(3, 3), name=None):
        fam = FAMILIES[family]
        pairs = rng.sample([(c, o) for c in fam["colors"] for o in fam["objects"]], n_facts)
        facts = []
        for c, o in pairs:
            n = rng.randint(*digits)
            code = str(rng.randint(10 ** (n - 1), 10 ** n - 1))
            facts.append((c, o, code, self.fmt.ids(" " + rng.choice(fam["facts"]).format(c=c, o=o, k=code))))
        need = max(0, ctx_tokens - sum(len(f[3]) for f in facts))
        start, window = self.filler.window(rng, need)
        # insertion points: sentence starts inside the window, plus both ends
        starts = self.filler.starts
        inside = starts[bisect.bisect_right(starts, start):bisect.bisect_left(starts, start + need)]
        cuts = sorted({0, need} | {s - start for s in inside})
        at = sorted(rng.choice(cuts) for _ in facts)
        order = list(range(len(facts)))
        rng.shuffle(order)
        doc, spans, prev = [], {}, 0
        for cut, i in zip(at, order):
            doc.extend(window[prev:cut])
            spans[i] = (len(doc), len(doc) + len(facts[i][3]))
            doc.extend(facts[i][3])
            prev = cut
        doc.extend(window[prev:])
        q = rng.randrange(len(facts))
        c, o, code, _ = facts[q]
        question = rng.choice(fam["questions"]).format(c=c, o=o)
        return self.fmt.qa(doc, question, code, spans[q], "kv", name or f"kv_{family}")

    def squad_sample(self, rng, ctx_tokens, name="squad"):
        row = rng.choice(self.squad)
        paragraphs, total = [row["context"]], len(self.fmt.ids(row["context"]))
        while total < ctx_tokens:
            other = rng.choice(self.squad)
            if other["title"] != row["title"]:
                paragraphs.append(other["context"])
                total += len(self.fmt.ids(other["context"])) + 1
        gold = rng.randrange(len(paragraphs))
        paragraphs[0], paragraphs[gold] = paragraphs[gold], paragraphs[0]
        doc, span = [], None
        for i, text in enumerate(paragraphs):
            sep = "\n\n" if i else ""
            ids = self.fmt.ids(sep + text)
            if i == gold:
                # token span of the gold answer (approximate: prefix tokenized on its own)
                start, answer = row["answers"]["answer_start"][0], row["answers"]["text"][0]
                before = len(self.fmt.ids(sep + text[:start]))
                span = (len(doc) + before, len(doc) + before + len(self.fmt.ids(answer)))
            doc.extend(ids)
        question = "Answer with a short phrase copied from the documents.\nQuestion: " + row["question"]
        return self.fmt.qa(doc, question, row["answers"]["text"][0], span, "squad", name)
