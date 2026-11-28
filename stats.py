"""통계 함수 모듈 (statsmodels 없이 numpy/scipy로 직접 구현).

- welch_t: 두 집단 평균 차이의 Welch t-검정
- permutation_test: 표본이 작을 때 분포 가정 없이 쓰는 순열 검정
- ols: 최소제곱 회귀 + Newey-West(HAC) 표준오차 (시계열 자기상관 보정)
"""
import numpy as np
import pandas as pd
from scipy import stats as st


def welch_t(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = st.ttest_ind(a, b, equal_var=False)
    return {"mean_a": a.mean(), "mean_b": b.mean(), "diff": a.mean() - b.mean(),
            "t": t, "p": p, "n_a": len(a), "n_b": len(b)}


def permutation_test(a, b, n_iter=10000, seed=42):
    """라벨을 무작위로 섞어 '평균 차이가 우연히 이만큼 클 확률'을 계산."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, n_a = np.concatenate([a, b]), len(a)
    observed = a.mean() - b.mean()
    count = 0
    for _ in range(n_iter):
        rng.shuffle(pooled)
        if abs(pooled[:n_a].mean() - pooled[n_a:].mean()) >= abs(observed):
            count += 1
    return observed, (count + 1) / (n_iter + 1)


def ols(df: pd.DataFrame, y: str, xs: list, hac_lags: int = 2) -> pd.DataFrame:
    """y = b0 + Σ b_k x_k + e 를 정규방정식으로 추정한다.

    표준오차는 Newey-West HAC: 분기 단위 여론 시계열은 인접 시점 오차가
    서로 비슷하므로(자기상관), 일반 OLS 표준오차는 과소추정되기 쉽다.
    """
    d = df[[y] + xs].dropna()
    if len(d) <= len(xs) + 1:
        raise ValueError(f"관측치({len(d)})가 변수 수보다 적어 추정 불가")
    X = np.column_stack([np.ones(len(d))] + [d[x].to_numpy(float) for x in xs])
    Y = d[y].to_numpy(float)
    XtX_inv = np.linalg.pinv(X.T @ X)          # 다중공선성 시 pinv 로 안전하게
    beta = XtX_inv @ X.T @ Y
    resid = Y - X @ beta
    n, k = X.shape

    # Newey-West 'meat' 행렬: S = Σ_l w_l Σ_t (x_t e_t)(x_{t-l} e_{t-l})'
    Xe = X * resid[:, None]
    S = Xe.T @ Xe
    for lag in range(1, hac_lags + 1):
        w = 1 - lag / (hac_lags + 1)            # Bartlett 가중치
        G = Xe[lag:].T @ Xe[:-lag]
        S += w * (G + G.T)
    cov = XtX_inv @ S @ XtX_inv * n / (n - k)   # 소표본 보정
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * st.t.sf(np.abs(t), df=n - k)
    r2 = 1 - (resid @ resid) / ((Y - Y.mean()) @ (Y - Y.mean()))
    out = pd.DataFrame({"coef": beta, "se_hac": se, "t": t, "p": p},
                       index=["const"] + xs)
    out.attrs.update(n=n, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k), y=y)
    return out


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .1 else ""
