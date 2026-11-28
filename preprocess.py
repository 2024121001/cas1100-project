"""데이터 적재·검증·전처리 모듈.

세 개의 원천 CSV(갤럽 분기 지지율, 한국리서치 호감도, 외교 사건 목록)를 읽어
'호감도 조사 시점' 단위의 분석용 데이터프레임(merged_dataset.csv)으로 결합한다.
"""
from pathlib import Path
import pandas as pd

_HERE = Path(__file__).resolve().parent
# data 폴더가 있으면 그 안에서, 없으면 이 파일과 같은 폴더에서 CSV를 찾는다
DATA_DIR = next((d for d in [_HERE / "data", _HERE.parent / "data"] if d.is_dir()), _HERE)

REQUIRED = {
    "gallup": ["president", "ideology", "term_year", "term_quarter",
               "year", "quarter", "approve_pct", "disapprove_pct"],
    "hrc": ["survey_month", "japan_temp", "china_temp", "us_temp"],
    "events": ["event", "start_month", "end_month", "target"],
}


def _read_csv(name: str, filename: str) -> pd.DataFrame:
    """CSV를 읽고 필수 컬럼이 있는지 검사한다. (BOM 포함 UTF-8 대응)"""
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"[{name}] 데이터 파일이 없습니다: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in REQUIRED[name] if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] 필수 컬럼 누락: {missing}")
    return df


def load_gallup() -> pd.DataFrame:
    df = _read_csv("gallup", "gallup_approval_quarterly.csv")
    # 같은 달력 분기에 두 대통령이 겹치면 결합이 모호해지므로 검사
    dup = df.duplicated(["year", "quarter"], keep=False)
    if dup.any():
        raise ValueError(f"달력 분기 중복:\n{df[dup]}")
    if not df["approve_pct"].between(0, 100).all():
        raise ValueError("approve_pct 범위 오류 (0~100 이어야 함)")
    return df


def load_hrc() -> pd.DataFrame:
    df = _read_csv("hrc", "hrc_favorability.csv")
    df["date"] = pd.to_datetime(df["survey_month"], format="%Y-%m")
    for col in ["japan_temp", "china_temp", "us_temp"]:
        bad = df[col].notna() & ~df[col].between(0, 100)
        if bad.any():
            raise ValueError(f"{col} 감정온도 범위 오류: {df.loc[bad, 'survey_month'].tolist()}")
    # (1) 신규 컬럼: 조사 월 -> 달력 연도·분기
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    return df.sort_values("date").reset_index(drop=True)


def load_events() -> pd.DataFrame:
    df = _read_csv("events", "events.csv")
    df["start"] = pd.to_datetime(df["start_month"], format="%Y-%m")
    df["end"] = pd.to_datetime(df["end_month"], format="%Y-%m")
    return df


def build_merged(save: bool = True) -> pd.DataFrame:
    """호감도 조사 시점마다 그 분기의 집권 대통령·지지율과 사건 더미를 붙인다."""
    gallup, hrc, events = load_gallup(), load_hrc(), load_events()

    # (2) 시점 정렬: 조사 월이 속한 달력 분기의 지지율을 매칭 (left join)
    merged = hrc.merge(
        gallup[["year", "quarter", "president", "ideology", "approve_pct"]],
        on=["year", "quarter"], how="left")

    # (3) 결측 처리: 직무정지·궐위 분기(2025.1~2025.6)는 지지율이 없으므로 표시 후 제외
    merged["excluded"] = merged["approve_pct"].isna()

    # (4) 신규 컬럼 생성
    ref = gallup[(gallup["year"] * 10 + gallup["quarter"]) >= 20172]  # 2017년 2분기(문재인 취임) 이후
    median_cut = ref["approve_pct"].median()
    merged["approval_level"] = merged["approve_pct"].apply(
        lambda x: None if pd.isna(x) else ("높음" if x >= median_cut else "낮음"))
    merged["conservative"] = (merged["ideology"] == "보수").astype(float)
    merged.loc[merged["excluded"], "conservative"] = float("nan")
    merged["japan_minus_china"] = (merged["japan_temp"] - merged["china_temp"]).round(1)
    merged["d_gap"] = merged["japan_minus_china"].diff().round(1)  # 직전 조사 대비 변화량
    merged["trend"] = ((merged["date"] - pd.Timestamp("2018-01-01")).dt.days / 365.25).round(3)

    # (5) 사건 더미: 조사 월이 사건 구간 [start, end] 안이면 1
    for _, ev in events.iterrows():
        merged[ev["event"]] = merged["date"].between(ev["start"], ev["end"]).astype(int)

    merged.attrs["median_cut"] = median_cut
    if save:
        cols = ["survey_month", "year", "quarter", "president", "ideology",
                "approve_pct", "approval_level", "japan_temp", "china_temp",
                "us_temp", "japan_minus_china", "d_gap", "trend",
                *events["event"].tolist(), "excluded"]
        merged[cols].to_csv(DATA_DIR / "merged_dataset.csv", index=False, encoding="utf-8-sig")
    return merged
