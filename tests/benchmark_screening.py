"""Compare candidate rankings on a frozen local pool. Run from the project root."""
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ingestion.screening_agent import RelevanceScreeningAgent
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


from src.ingestion.screening_rank import bm25, ranks, fused_order


def main():
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    fixture = json.loads((ROOT / "tests/screening_cases.json").read_text())
    papers = fixture["papers"]
    agent = RelevanceScreeningAgent()
    started = perf_counter()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    print("Model load seconds", round(perf_counter()-started, 2))
    ids = [p["arxiv_id"] for p in papers]
    for case in fixture["queries"]:
        q = case["query"]
        gold = set(case["include"])
        print(case["split"], q)
        for method in ("baseline","bm25","embedding","hybrid"):
            times = []
            for _ in range(3):
                started = perf_counter()
                if method == "baseline":
                    order = [ids.index(p["arxiv_id"]) for p in agent.score_and_rank(q, papers, method='baseline', recency_weight=.2)]
                if method in ("bm25","hybrid"):
                    lexical = ranks(bm25(q,papers))
                    order = lexical
                if method in ("embedding","hybrid"):
                    vectors = model.encode([q]+[p["title"]+". "+p["abstract"] for p in papers], normalize_embeddings=True)
                    semantic = ranks(vectors[1:] @ vectors[0])
                    order = semantic
                    if method == "hybrid":
                        order = fused_order(lexical, semantic)
                times.append((perf_counter()-started)*1000)
            ranked = [ids[i] for i in order]
            hit = lambda k: len(gold.intersection(ranked[:k]))
            print(method, "P@3/P@10/R@3/R@10/ms", *(round(x,3) for x in (hit(3)/3,hit(10)/10,hit(3)/len(gold),hit(10)/len(gold),statistics.median(times))), "gold ranks", sorted(ranked.index(i)+1 for i in gold))


if __name__ == "__main__":
    main()
