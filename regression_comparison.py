"""Diabetes veri seti üzerinde SVM, KNN, Random Forest, Karar Ağacı ve
Naive Bayes regresyon karşılaştırması (5 katlı çapraz doğrulama)."""
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


class NBRegressor(BaseEstimator, RegressorMixin):
    """Naive Bayes sınıflandırıcıdır. Hedef quantile aralıklarına bölünür,
    tahmin = sınıf olasılıkları ile sınıf ortalamalarının ağırlıklı toplamı."""

    def __init__(self, bins=10):
        self.bins = bins

    def fit(self, X, y):
        edges = np.quantile(y, np.linspace(0, 1, self.bins + 1))
        self.edges_ = edges
        b = np.clip(np.digitize(y, edges[1:-1]), 0, self.bins - 1)
        self.means_ = np.array([y[b == k].mean() for k in range(self.bins)])
        self.nb_ = GaussianNB().fit(X, b)
        return self

    def predict(self, X):
        return self.nb_.predict_proba(X) @ self.means_[self.nb_.classes_]


def main():
    X, y = load_diabetes(return_X_y=True)
    cv = KFold(5, shuffle=True, random_state=42)
    models = {
        "Linear (baz)": make_pipeline(StandardScaler(), LinearRegression()),
        "SVM (SVR)": GridSearchCV(
            make_pipeline(StandardScaler(), SVR()),
            {"svr__C": [1, 10, 100, 300], "svr__gamma": ["scale", 0.01, 0.03],
             "svr__epsilon": [1, 10]}, cv=3),
        "KNN": GridSearchCV(
            make_pipeline(StandardScaler(), KNeighborsRegressor()),
            {"kneighborsregressor__n_neighbors": [5, 10, 15, 20, 30]}, cv=3),
        "Random Forest": RandomForestRegressor(
            300, min_samples_leaf=3, random_state=0),
        "Karar Ağacı": GridSearchCV(
            DecisionTreeRegressor(random_state=0),
            {"max_depth": [2, 3, 4, 5, 8, None],
             "min_samples_leaf": [1, 5, 10, 20]}, cv=3),
        "Naive Bayes": NBRegressor(10),
    }
    rows = []
    for name, model in models.items():
        t = time.time()
        r = cross_validate(model, X, y, cv=cv, scoring=(
            "r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"))
        rows.append({"model": name,
                     "R2": r["test_r2"].mean(),
                     "RMSE": -r["test_neg_root_mean_squared_error"].mean(),
                     "MAE": -r["test_neg_mean_absolute_error"].mean(),
                     "sure_sn": time.time() - t})
        print(rows[-1])
    df = pd.DataFrame(rows).sort_values("R2", ascending=False).round(3)
    df.to_csv("results.csv", index=False)
    print(df.to_string(index=False))

    plt.figure(figsize=(8, 4))
    d = df.iloc[::-1]
    plt.barh(d["model"], d["R2"], color="#2A9D8F")
    plt.xlabel("R² (5 kat ortalaması)")
    plt.title("Diabetes veri seti: model karşılaştırması")
    plt.tight_layout()
    plt.savefig("results.png", dpi=150)


if __name__ == "__main__":
    main()
