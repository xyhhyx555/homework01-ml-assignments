# src/ann_hnsw.py
import numpy as np
import hnswlib

class HNSWANN:
    def __init__(self, dim, space='l2', M=16, ef_construction=200, ef_search=50):
        self.dim = dim
        self.index = hnswlib.Index(space=space, dim=dim)
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self._built = False

    def build(self, X_train):
        num = X_train.shape[0]
        self.index.init_index(max_elements=num, ef_construction=self.ef_construction, M=self.M)
        self.index.add_items(X_train, np.arange(num, dtype=np.int32))  # 显式指定ID=行号
        self.index.set_ef(self.ef_search)
        self._built = True

    def query(self, X_query, k=5):
        assert self._built
        labels, _ = self.index.knn_query(X_query, k=k)  # labels: [Q, k]
        return labels.astype(np.int32)
