"""Lexical and semantic ranking for small candidate pools."""
import logging
import math
import re
from collections import Counter
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS]


def bm25(query, papers):
    docs = [Counter(tokens(p["title"] + " " + p["title"] + " " + p["abstract"])) for p in papers]
    lengths = [sum(d.values()) for d in docs]
    avg = sum(lengths) / len(docs) or 1
    scores = [0.] * len(docs)
    for term in set(tokens(query)):
        df = sum(term in d for d in docs)
        idf = math.log1p((len(docs) - df + .5) / (df + .5))
        for i, d in enumerate(docs):
            tf = d[term]
            scores[i] += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * lengths[i] / avg))
    return scores


def ranks(scores):
    return sorted(range(len(scores)), key=scores.__getitem__, reverse=True)


@lru_cache(maxsize=1)
def local_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        logging.getLogger(__name__).warning("Using BM25 screening because the local encoder is unavailable: %s", error)
        return None


def fused_order(lexical, semantic):
    lex_position = {index: rank for rank, index in enumerate(lexical)}
    sem_position = {index: rank for rank, index in enumerate(semantic)}
    return ranks([1/(10+lex_position[i])+1/(10+sem_position[i]) for i in range(len(lexical))])


def rank_candidates(query, papers, weight):
    import datetime
    lexical = bm25(query, papers)
    model = local_model()
    similarities = [0.] * len(papers)
    order = ranks(lexical)
    if model is not None:
        vectors = model.encode([query]+[p["title"]+". "+p["abstract"] for p in papers], normalize_embeddings=True)
        similarities = vectors[1:] @ vectors[0]
        order = fused_order(order, ranks(similarities))
    result = []
    query_terms = set(tokens(query))
    for position, i in enumerate(order):
        paper = dict(papers[i])
        matched = query_terms.intersection(tokens(paper["title"]+" "+paper["abstract"]))
        coverage = len(matched)/max(1,len(query_terms))
        similarity = max(0.,float(similarities[i]))
        score = max(coverage*.85,similarity) if query_terms else 0.
        year = paper.get("published_year")
        recent = max(0.,1-(datetime.date.today().year-year)/10) if isinstance(year,int) else 0.
        priority = (1-weight)*(1-position/len(order))+weight*min(1.,recent)
        evidence = "Matched terms: " + (", ".join(sorted(matched)) or "none")
        if model is not None:
            evidence += f". Embedding cosine similarity: {similarity:.2f}"
        paper.update(relevance_score=round(100*score,1), semantic_score=round(100*similarity,1),
                     composite_score=priority, recency_factor=round(100*min(1.,recent),1), year=year,
                     screening_evidence=evidence, ranking_method="hybrid" if model is not None else "bm25")
        result.append(paper)
    return sorted(result,key=lambda p:p["composite_score"],reverse=True)
