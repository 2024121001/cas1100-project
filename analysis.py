"""가설 1~3 검증 분석 모듈."""
import numpy as np
import pandas as pd
try:
    from . import stats as S
except ImportError:  # 파일들을 한 폴더에 두고 실행하는 경우
    import stats as S

EVENTS = ["export_ctrl", "covid", "summit_2023", "china_thaw"]
TARGETS = {"japan_temp": "일본 호감도", "china_temp": "중국 호감도",
           "japan_minus_china": "일본-중국 격차"}


def prepare(merged: pd.DataFrame) -> pd.DataFrame:
    """분석 표본(지지율이 있는 시점)만 남기고 지지율을 평균 중심화한다."""
    d = merged[~merged["excluded"]].copy()
    d["approve_c"] = d["approve_pct"] - d["approve_pct"].mean()   # 해석 편의를 위한 중심화
    d["cons_x_approve"] = d["conservative"] * d["approve_c"]       # 상호작용항(가설 2)
    return d


def group_means(d: pd.DataFrame) -> dict:
    by_pres = (d.groupby("president", sort=False)
                 .agg(n=("survey_month", "size"), approve=("approve_pct", "mean"),
                      japan=("japan_temp", "mean"), china=("china_temp", "mean"),
                      gap=("japan_minus_china", "mean")).round(1))
    by_cell = (d.groupby(["ideology", "approval_level"])
                 .agg(n=("survey_month", "size"), japan=("japan_temp", "mean"),
                      china=("china_temp", "mean"), gap=("japan_minus_china", "mean"))
                 .round(1))
    return {"by_president": by_pres, "by_cell": by_cell}


def test_h1(d: pd.DataFrame) -> pd.DataFrame:
    """가설 1: 보수 vs 진보 정부 시기 평균 차이 (Welch t + 순열검정)."""
    rows = []
    cons, prog = d[d["ideology"] == "보수"], d[d["ideology"] == "진보"]
    for col, label in TARGETS.items():
        r = S.welch_t(cons[col], prog[col])
        _, p_perm = S.permutation_test(cons[col], prog[col])
        rows.append({"변수": label, "보수 평균": r["mean_a"], "진보 평균": r["mean_b"],
                     "차이(보수-진보)": r["diff"], "t": r["t"], "p(Welch)": r["p"],
                     "p(순열)": p_perm})
    return pd.DataFrame(rows).round(3)


def regressions(d: pd.DataFrame) -> dict:
    """M1 성향만 / M2 +지지율·상호작용(가설 2) / M3 +추세·사건·미국호감도(가설 3 통제)."""
    specs = {
        "M1": ["conservative"],
        "M2": ["conservative", "approve_c", "cons_x_approve"],
        "M3": ["conservative", "approve_c", "cons_x_approve", "trend", *EVENTS],
        "M0_trend_events": ["trend", *EVENTS],          # 정부 변수 없이 추세+사건만
    }
    return {(y, m): S.ols(d, y, xs) for y in TARGETS for m, xs in specs.items()}


def approval_slopes(res: pd.DataFrame) -> dict:
    """상호작용 모형에서 성향별 '지지율 1%p 상승 효과' = 조건부 기울기."""
    b = res["coef"]
    return {"진보": b["approve_c"], "보수": b["approve_c"] + b["cons_x_approve"]}


def within_government(d: pd.DataFrame) -> pd.DataFrame:
    """정부 내 비교: 같은 정부 안에서 지지율이 오르내릴 때 호감도도 따라 움직이는가?
    장기 추세를 먼저 제거(선형 추세 잔차)한 뒤 상관을 본다."""
    rows = []
    for pres, g in d.groupby("president", sort=False):
        if len(g) < 4:
            continue
        row = {"정부": pres, "n": len(g),
               "지지율 범위": f"{g.approve_pct.min():.0f}~{g.approve_pct.max():.0f}%"}
        for col, label in TARGETS.items():
            gg = g[["trend", "approve_pct", col]].dropna()
            # 추세 제거: col ~ trend 회귀의 잔차
            coef = np.polyfit(gg["trend"], gg[col], 1)
            resid = gg[col] - np.polyval(coef, gg["trend"])
            row[f"r({label})"] = np.corrcoef(gg["approve_pct"], resid)[0, 1]
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def event_jumps(merged: pd.DataFrame) -> pd.DataFrame:
    """대표 사례: 사건 직전·직후 조사의 호감도 변화."""
    cases = [("2019-05", "2019-08", "일본 수출규제(2019.7)"),
             ("2020-01", "2020-07", "코로나19 확산(2020.2~)"),
             ("2022-10", "2023-07", "한일 정상회담(2023.3)"),
             ("2025-10", "2026-01", "한중 정상 상호 국빈방문"),
             ("2026-01", "2026-07", "이재명 지지율 하락(63→46%)")]
    m = merged.set_index("survey_month")
    rows = []
    for a, b, name in cases:
        rows.append({"사례": name, "전": a, "후": b,
                     "일본 변화": m.at[b, "japan_temp"] - m.at[a, "japan_temp"],
                     "중국 변화": m.at[b, "china_temp"] - m.at[a, "china_temp"],
                     "지지율 전→후": f"{m.at[a, 'approve_pct']:.0f}→{m.at[b, 'approve_pct']:.0f}"
                     if pd.notna(m.at[a, 'approve_pct']) and pd.notna(m.at[b, 'approve_pct']) else "-"})
    return pd.DataFrame(rows).round(1)
