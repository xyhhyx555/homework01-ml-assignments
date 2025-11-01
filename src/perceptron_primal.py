# src/perceptron_primal.py
import numpy as np
from dataclasses import dataclass

@dataclass
class PerceptronPrimalOVR:
    max_epochs: int = 20
    lr: float = 1.0
    shuffle: bool = True
    random_state: int = 42

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        self.W_ = np.zeros((n_classes, n_features), dtype=np.float32)
        self.b_ = np.zeros(n_classes, dtype=np.float32)
        self.n_updates_ = np.zeros(n_classes, dtype=np.int32)

        for k, cls in enumerate(self.classes_):
            y_bin = np.where(y == cls, 1, -1).astype(np.int8)
            w = np.zeros(n_features, dtype=np.float32)
            b = 0.0
            updates = 0
            idx = np.arange(X.shape[0])

            for _ in range(self.max_epochs):
                if self.shuffle: rng.shuffle(idx)
                for i in idx:
                    margin = y_bin[i] * (np.dot(w, X[i]) + b)
                    if margin <= 0.0:
                        w += self.lr * y_bin[i] * X[i]
                        b += self.lr * y_bin[i]
                        updates += 1

            self.W_[k] = w
            self.b_[k] = b
            self.n_updates_[k] = updates
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        # [n_samples, n_classes]
        return X @ self.W_.T + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        idx = np.argmax(scores, axis=1)
        return self.classes_[idx]
