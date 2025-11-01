# src/run_cls.py
import numpy as np
import pandas as pd

from src.dataset import load_digits_split
from src.metrics import Timer
from src.perceptron_primal import PerceptronPrimalOVR
from src.perceptron_dual import PerceptronDualOVR

# MLP 用 sklearn，便于一键跑
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def evaluate_clf(name, fit_fn, pred_fn, Xtr, ytr, Xte, yte, extra_fn=None):
    # 训练
    with Timer() as t_fit:
        _ = fit_fn()  # 如果 fit_fn 返回模型就接住；不返回也没关系
    # 预测
    with Timer() as t_pred:
        yhat = pred_fn(Xte)
    acc = (yhat == yte).mean()
    # 训练完成后再取额外信息（比如感知机的 updates 统计）
    extra = extra_fn() if callable(extra_fn) else {}
    return {
        "method": name,
        "train_s": round(t_fit.elapsed, 4),
        "pred_s_per_sample": round(t_pred.elapsed / Xte.shape[0], 6),
        "accuracy": round(float(acc), 4),
        **extra
    }


def main():
    Xtr, ytr, Xte, yte = load_digits_split()
    # 为了公平，所有方法统一做标准化（感知机不一定必须，但这样更稳）
    scaler = StandardScaler(with_mean=False)  # 稀疏友好；digits已在[0,1]，再标准化影响不大
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    rows = []

    # 1) 原始式感知机（OVR）
    primal = PerceptronPrimalOVR(max_epochs=20, lr=1.0, shuffle=True, random_state=42)
    rows.append(
        evaluate_clf(
            name="Perceptron (Primal-OVR)",
            fit_fn=lambda: primal.fit(Xtr_s, ytr),
            pred_fn=lambda X: primal.predict(X),
            Xtr=Xtr_s, ytr=ytr, Xte=Xte_s, yte=yte,
            extra_fn=lambda: {"updates_sum": int(primal.n_updates_.sum())}
        )
    )

    # 2) 对偶式感知机（OVR）
    dual = PerceptronDualOVR(max_epochs=20, lr=1.0, shuffle=True, random_state=42)
    rows.append(
        evaluate_clf(
            name="Perceptron (Dual-OVR)",
            fit_fn=lambda: dual.fit(Xtr_s, ytr),
            pred_fn=lambda X: dual.predict(X),
            Xtr=Xtr_s, ytr=ytr, Xte=Xte_s, yte=yte,
            extra_fn=lambda: {"updates_sum": int(dual.n_updates_.sum())}
        )
    )

    # 3) 多层感知机（MLP）
    mlp = MLPClassifier(hidden_layer_sizes=(128,), activation="relu",
                        solver="adam", learning_rate_init=1e-3,
                        batch_size=64, max_iter=300, random_state=42)
    rows.append(
        evaluate_clf(
            name="MLP(128, ReLU, Adam)",
            fit_fn=lambda: mlp.fit(Xtr_s, ytr),
            pred_fn=lambda X: mlp.predict(X),
            Xtr=Xtr_s, ytr=ytr, Xte=Xte_s, yte=yte
        )
    )

    df = pd.DataFrame(rows, columns=[
        "method","train_s","pred_s_per_sample","accuracy","updates_sum"
    ])
    print("\n=== Classifiers on digits ===")
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
