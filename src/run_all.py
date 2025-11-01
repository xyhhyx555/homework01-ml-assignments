# src/run_all.py
import numpy as np
import pandas as pd

from src.dataset import load_digits_split
from src.exact_knn import topk_bruteforce
from src.ann_annoy import AnnoyANN
from src.ann_hnsw import HNSWANN
from src.metrics import Timer, accuracy_from_neighbors, recall_at_k


def evaluate_method(name, build_fn, query_fn, Xtr, ytr, Xte, yte, k=5, exact_topk=None):
    """统一评测：build时间、search时间、accuracy、（可选）recall@k"""
    # 建索引
    with Timer() as t_build:
        build_fn()
    # 查询
    with Timer() as t_search:
        nbrs = query_fn(Xte, k=k)
    # 分类准确率
    acc = accuracy_from_neighbors(ytr, nbrs, yte)
    # 近似召回
    rec = np.nan
    if exact_topk is not None:
        rec = recall_at_k(exact_topk, nbrs)
    return {
        "method": name,
        "build_s": round(t_build.elapsed, 4),
        "search_s_per_query": round(t_search.elapsed / Xte.shape[0], 6),
        "accuracy": round(float(acc), 4),
        "recall@k": (None if np.isnan(rec) else round(float(rec), 4)),
    }

def main(k=5):
    Xtr, ytr, Xte, yte = load_digits_split()

    # 1) 精确基线
    with Timer() as t_exact:
        exact_topk = topk_bruteforce(Xtr, Xte, k=k, batch_size=256)
    exact_acc = accuracy_from_neighbors(ytr, exact_topk, yte)

    rows = [{
        "method": "Exact-Brute",
        "build_s": 0.0,
        "search_s_per_query": round(t_exact.elapsed / Xte.shape[0], 6),
        "accuracy": round(float(exact_acc), 4),
        "recall@k": 1.0
    }]

    # 2) Annoy
    annoy = AnnoyANN(dim=Xtr.shape[1], n_trees=30, metric='euclidean', search_k=-1)
    rows.append(
        evaluate_method(
            name="Annoy(n_trees=30)",
            build_fn=lambda: annoy.build(Xtr),
            query_fn=lambda Xq, k=k: annoy.query(Xq, k=k),
            Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, k=k, exact_topk=exact_topk
        )
    )

    # 3) HNSW
    try:
        hnsw = HNSWANN(dim=Xtr.shape[1], space='l2', M=16, ef_construction=200, ef_search=64)
        rows.append(
            evaluate_method(
                name="HNSW(ef_search=64)",
                build_fn=lambda: hnsw.build(Xtr),
                query_fn=lambda Xq, k=k: hnsw.query(Xq, k=k),
                Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, k=k, exact_topk=exact_topk
            )
        )
    except Exception as e:
        rows.append({
            "method": "HNSW(ef_search=64) - FAILED",
            "build_s": None, "search_s_per_query": None, "accuracy": None, "recall@k": None
        })
        print("HNSW error:", e)

    df = pd.DataFrame(rows, columns=["method","build_s","search_s_per_query","accuracy","recall@k"])
    print("\n=== Results (k={}) ===".format(k))
    print(df.to_string(index=False))

if __name__ == "__main__":
    main(k=5)
