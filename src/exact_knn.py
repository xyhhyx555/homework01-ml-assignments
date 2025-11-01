# src/exact_knn.py
import numpy as np

def topk_bruteforce(X_train, X_query, k=5, batch_size=256):
    """
    返回每个查询的 top-k 训练样本下标（欧氏距离最小）
    X_train: [N, d], X_query: [Q, d]
    """
    N, d = X_train.shape
    Q = X_query.shape[0]
    out = np.empty((Q, k), dtype=np.int32)

    # 分批以免内存暴涨
    for i in range(0, Q, batch_size):
        q = X_query[i:i+batch_size]               # [b, d]
        # 计算 pairwise 距离: ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q·x
        q2 = np.sum(q*q, axis=1, keepdims=True)   # [b, 1]
        x2 = np.sum(X_train*X_train, axis=1)      # [N]
        dist2 = q2 + x2[None, :] - 2.0 * q @ X_train.T  # [b, N]
        # 取前k最小的下标
        idx = np.argpartition(dist2, kth=k-1, axis=1)[:, :k]      # 未排序的前k
        # 如果想要排序的top-k：
        row_sorted = np.take_along_axis(dist2, idx, axis=1).argsort(axis=1)
        topk = np.take_along_axis(idx, row_sorted, axis=1)        # [b, k]
        out[i:i+q.shape[0]] = topk.astype(np.int32)
    return out
