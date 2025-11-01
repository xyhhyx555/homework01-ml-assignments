# src/metrics.py
import time
import numpy as np
from collections import Counter

def majority_vote(labels):
    """labels: [k] 邻居标签 -> 返回投票后的类别"""
    cnt = Counter(labels)
    return cnt.most_common(1)[0][0]

def accuracy_from_neighbors(train_labels, neighbor_ids, true_labels):
    """
    neighbor_ids: [n_query, k]，每行是对应查询样本的k个邻居ID
    返回：top-1 多数投票分类准确率
    """
    preds = []
    for row in neighbor_ids:
        labs = train_labels[row]
        preds.append(majority_vote(labs))
    preds = np.array(preds, dtype=true_labels.dtype)
    return (preds == true_labels).mean()

def recall_at_k(exact_ids, approx_ids):
    """
    exact_ids, approx_ids: [n_query, k]
    计算逐行的重合比率再取平均
    """
    assert exact_ids.shape == approx_ids.shape
    k = exact_ids.shape[1]
    score = []
    for a, b in zip(exact_ids, approx_ids):
        score.append(len(set(a.tolist()) & set(b.tolist())) / k)
    return float(np.mean(score))

class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0
