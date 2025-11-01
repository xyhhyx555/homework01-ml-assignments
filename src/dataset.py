# src/dataset.py
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def load_digits_split(test_size=0.2, random_state=42):
    """加载 digits 数据集并拆分为 train/test，输出 float32 """
    ds = load_digits()
    X = ds.data.astype(np.float32)   # [n_samples, 64]
    y = ds.target.astype(np.int32)   # [n_samples]
    X /= 16.0                        # 像素标准化到[0,1]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, y_train, X_test, y_test
