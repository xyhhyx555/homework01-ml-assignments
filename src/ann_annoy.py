# src/ann_annoy.py
import numpy as np
from annoy import AnnoyIndex

class AnnoyANN:
    def __init__(self, dim, metric='euclidean', n_trees=20, search_k=-1):
        self.dim = dim
        self.metric = metric
        self.n_trees = n_trees
        self.search_k = search_k
        self.index = AnnoyIndex(dim, metric)

    def build(self, X_train):
        for i, v in enumerate(X_train):
            self.index.add_item(i, v.tolist())
        self.index.build(self.n_trees)   # 树越多，召回更高但建索引更慢

    def query(self, X_query, k=5):
        Q = X_query.shape[0]
        out = np.empty((Q, k), dtype=np.int32)
        for i, v in enumerate(X_query):
            ids = self.index.get_nns_by_vector(v.tolist(), n=k, search_k=self.search_k, include_distances=False)
            out[i] = np.array(ids, dtype=np.int32)
        return out
