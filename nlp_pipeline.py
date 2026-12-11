"""10-K text -> customer->supplier edges (real-data mode).

Pipeline per filing:  clean HTML -> keep supply-chain sentences -> embed in batches ->
cosine vs. anchor descriptions -> spaCy ORG entities in the kept sentences -> weights.
Heavy models are imported lazily and can be injected, which is how the unit tests run offline.
"""
import json, re
from pathlib import Path
import numpy as np
import pandas as pd
from config import CUSTOMER_TICKERS, MAX_SUPPLIERS_TO_TRACK

KEYWORDS = re.compile(r"\b(suppl(?:y|ier|iers)|vendor|vendors|manufactur\w+|sole[- ]source|single[- ]source|"
                      r"contract manufacturer|component\w*|rel(?:y|ies|iance) on|depend\w* on|procure\w*)\b", re.I)
ANCHORS = [
    "We rely on a single supplier or sole-source vendor for key components of our products.",
    "A significant portion of our components are manufactured by third-party contract manufacturers.",
    "We depend on suppliers under supply agreements to provide materials and services.",
]
SUFFIX = re.compile(r"\b(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|holdings?|group|sa|ag|nv|the)\b")


# ----------------------------------------------------------------- text handling
def clean_filing(raw: str) -> str:
    """Pull the main 10-K document out of EDGAR's full-submission.txt and strip markup."""
    m = re.search(r"<TYPE>10-K.*?<TEXT>(.*?)</TEXT>", raw, re.S | re.I)
    body = m.group(1) if m else raw
    try:
        from bs4 import BeautifulSoup
        try:
            soup = BeautifulSoup(body, "lxml")
        except Exception:
            soup = BeautifulSoup(body, "html.parser")
        for t in soup(["script", "style", "table"]):   # tables are mostly financial statements
            t.decompose()
        body = soup.get_text(" ")
    except ImportError:
        body = re.sub(r"<[^>]+>", " ", body)
    return re.sub(r"\s+", " ", body)


def filing_date(raw: str):
    m = re.search(r"FILED AS OF DATE:\s*(\d{8})", raw)
    return pd.Timestamp(m.group(1)) if m else None


def acceptance_time(path):
    """EDGAR acceptance in local Eastern wall time, as recorded in the header."""
    with path.open("rb") as stream:
        header = stream.read(16384).split(b"</SEC-HEADER>", 1)[0]
    match = re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})", header)
    if match:
        return pd.to_datetime(match[1].decode("ascii"), format="%Y%m%d%H%M%S")
    return None


def candidate_sentences(text: str, max_n=600):
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = [s for s in sents if 40 <= len(s) <= 600 and KEYWORDS.search(s)]
    return out[:max_n]


def score_sentences(sentences, embedder, anchors=ANCHORS, batch_size=64):
    """Max cosine similarity of each sentence to any anchor. `embedder.encode` must L2-normalise."""
    if not sentences:
        return np.array([])
    A = np.asarray(embedder.encode(anchors, normalize_embeddings=True))
    E = np.asarray(embedder.encode(sentences, batch_size=batch_size, normalize_embeddings=True))
    return (E @ A.T).max(axis=1)


def extract_orgs(sentences, scores, nlp, threshold=0.35):
    """Keep named objects of explicit purchases, sourcing, or foundry arrangements."""
    keep = [(s, sc) for s, sc in zip(sentences, scores) if sc >= threshold]
    found = {}
    if not keep:
        return found
    for doc, (_, sc) in zip(nlp.pipe([s for s, _ in keep], batch_size=64), keep):
        for ent in doc.ents:
            prefix = doc.text[:ent.start_char]
            if ent.label_ == "ORG" and DIRECT_PURCHASE.search(prefix):
                found.setdefault(ent.text.strip(), []).append(float(sc))
    return found


# Match the affirmative issuer statement up to the entity's starting offset.
# Limiting the object phrase prevents a later customer or competitor inheriting the role.
DIRECT_PURCHASE = re.compile(
    r"(?:^|[.!?]\s+)we\s+(?:(?:purchase|buy|source|procure)\s+"
    r"(?:(?:our|certain|semiconductor|raw|silicon|memory|chips|components|wafers|materials|products|parts)\s+){1,5}from"
    r"|have foundry arrangements with|utilize foundries, such as)\s+$", re.I)


# Entity extraction checks this expression against the prefix ending at each
# entity. A sentence without any matching prefix can never produce an edge.
DIRECT_PURCHASE_IN_SENTENCE = re.compile(DIRECT_PURCHASE.pattern.removesuffix("$"), DIRECT_PURCHASE.flags)


def edge_weight(scores, scale=3.0):
    """Heuristic in [0,1]: sum of sentence scores / scale, so repeated strong mentions matter."""
    return float(min(1.0, sum(scores) / scale))


# ----------------------------------------------------------------- name -> ticker
def normalize_name(n: str) -> str:
    n = re.sub(r"[^a-z0-9 ]", " ", n.lower())
    n = SUFFIX.sub(" ", n)
    return re.sub(r"\s+", " ", n).strip()


class NameResolver:
    def __init__(self, sec_company_tickers: dict, min_score=92):
        self.table = {}
        for rec in sec_company_tickers.values():
            self.table.setdefault(normalize_name(rec["title"]), set()).add(rec["ticker"].replace(".", "-"))

    def resolve(self, org: str):
        k = normalize_name(org)
        if len(k) < 3 or k in {"system", "systems", "esg", "aerospace technologies"}:
            return None
        hits = self.table.get(k, set())
        return next(iter(hits)) if len(hits) == 1 else None


# ----------------------------------------------------------------- point-in-time vintages
def build_vintages(records, resolver, customers=CUSTOMER_TICKERS, start="2014-01-01", end="2025-12-31",
                   max_suppliers=MAX_SUPPLIERS_TO_TRACK):
    """records: list of dict(customer, filed (Timestamp), orgs {name: [scores]}).

    Quarterly vintages. A vintage dated Q only contains filings with filed < Q, and for each
    customer only its most recent filing, so no future text ever reaches the past.
    """
    edges = []   # (customer, filed, supplier_ticker, weight)
    for r in records:
        for org, scores in r["orgs"].items():
            t = resolver.resolve(org)
            if t and t != r["customer"] and t not in customers:
                edges.append((r["customer"], r["filed"], t, edge_weight(scores)))
    E = pd.DataFrame(edges, columns=["customer", "filed", "supplier", "w"])
    if E.empty:
        raise RuntimeError("No supplier edges extracted; check filings/NLP models.")
    E = E.groupby(["customer", "filed", "supplier"], as_index=False)["w"].max()
    filings = pd.DataFrame([(r["customer"], r["filed"]) for r in records],
                          columns=["customer", "filed"]).drop_duplicates()
    suppliers = sorted(E["supplier"].unique())
    graphs = []
    for q in pd.date_range(start, end, freq="QS"):
        history = E[E["filed"] < q]
        if history.empty:
            continue
        top = history.groupby("supplier")["w"].sum().nlargest(max_suppliers).index
        latest = filings[filings["filed"] < q].groupby("customer", as_index=False)["filed"].max()
        sub = history[history["supplier"].isin(top)].merge(latest, on=["customer", "filed"])
        W = sub.pivot_table(index="supplier", columns="customer", values="w", aggfunc="max")
        W = W.reindex(index=suppliers, columns=list(customers)).fillna(0.0)
        graphs.append((q, W))
    return graphs, suppliers


# ----------------------------------------------------------------- driver
def _load_models():
    import spacy
    from sentence_transformers import SentenceTransformer
    try:
        nlp = spacy.load("en_core_web_sm", disable=["lemmatizer", "parser"])
        nlp.add_pipe("sentencizer") if "sentencizer" not in nlp.pipe_names else None
    except OSError as e:
        raise RuntimeError("Run: python -m spacy download en_core_web_sm") from e
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return nlp, embedder


def parse_all_filings(filings_dir, cache_path, log=print):
    cache_path = Path(cache_path).with_suffix(".direct-v2.json")
    cache = json.loads(Path(cache_path).read_text()) if Path(cache_path).exists() else {}
    nlp = embedder = None
    recs = []
    for f in sorted(Path(filings_dir).glob("*/10-K/*/full-submission.txt")):
        ticker, acc = f.parents[2].name, f.parent.name
        key = f"{ticker}/{acc}"
        if key not in cache:
            raw = f.read_text(errors="ignore")
            filed = filing_date(raw)
            if filed is None:
                continue
            candidates = candidate_sentences(clean_filing(raw))
            sents = [s for s in candidates if DIRECT_PURCHASE_IN_SENTENCE.search(s)]
            orgs = {}
            if sents:
                if nlp is None:
                    nlp, embedder = _load_models()
                sc = score_sentences(sents, embedder)
                orgs = extract_orgs(sents, sc, nlp)
            cache[key] = dict(customer=ticker, filed=str(filed.date()), orgs=orgs)
            log(f"    parsed {key}: {len(sents)} candidate sentences, {len(cache[key]['orgs'])} orgs")
            Path(cache_path).write_text(json.dumps(cache))
        c = cache[key]
        accepted = acceptance_time(f)
        # Without a clock time the filing is only safely usable after the filed day.
        available = accepted if accepted is not None else pd.Timestamp(c["filed"]) + pd.Timedelta(days=1)
        recs.append(dict(customer=c["customer"], filed=available, accepted=accepted,
                         accession=acc, orgs=c["orgs"]))
    return recs
