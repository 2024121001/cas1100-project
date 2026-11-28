"""실행 진입점: python main.py
데이터 결합 -> 가설 1~3 검증 -> 결과표(output/*.csv, results.txt)와 그래프(output/*.png) 저장
"""
import sys
import pandas as pd
from pathlib import Path
try:  # src 폴더 구조
    from src.preprocess import build_merged
    from src import analysis as A
    from src.stats import stars
    from src import plots
except ModuleNotFoundError as e:  # 모든 파일을 한 폴더에 둔 구조
    if e.name != "src":
        raise
    from preprocess import build_merged
    import analysis as A
    from stats import stars
    import plots

OUT = Path(__file__).resolve().parent / "output"
pd.set_option("display.width", 140)
pd.set_option("display.unicode.east_asian_width", True)


def fmt_reg(res):
    lines = [f"  {'변수':<16}{'계수':>8}{'HAC SE':>9}{'p':>8}"]
    for name, r in res.iterrows():
        lines.append(f"  {name:<16}{r.coef:>8.2f}{r.se_hac:>9.2f}{r.p:>8.3f} {stars(r.p)}")
    lines.append(f"  n={res.attrs['n']}  R²={res.attrs['r2']:.3f}  adj.R²={res.attrs['adj_r2']:.3f}")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    try:
        merged = build_merged()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[데이터 오류] {e}")
    d = A.prepare(merged)
    log = []
    p = lambda *s: (print(*s), log.append(" ".join(map(str, s))))

    p(f"전체 조사 시점 {len(merged)}개 / 분석 표본 {len(d)}개 "
      f"(제외: {', '.join(merged.loc[merged.excluded, 'survey_month'])})")
    p(f"지지율 높음/낮음 기준(2017.2Q 이후 분기 중앙값): {merged.attrs['median_cut']:.1f}%\n")

    g = A.group_means(d)
    p("[1] 정부별 평균\n" + g["by_president"].to_string())
    p("\n[1] 성향 × 지지율 수준별 평균\n" + g["by_cell"].to_string())

    h1 = A.test_h1(d)
    p("\n[2] 가설1 검정: 보수 vs 진보\n" + h1.to_string(index=False))
    h1.to_csv(OUT / "h1_tests.csv", index=False, encoding="utf-8-sig")

    regs = A.regressions(d)
    rows = []
    for (y, m), res in regs.items():
        p(f"\n[3] 회귀 {m}: {A.TARGETS[y]}\n" + fmt_reg(res))
        for name, r in res.iterrows():
            rows.append({"y": y, "model": m, "var": name, **r.to_dict(),
                         "n": res.attrs["n"], "r2": res.attrs["r2"]})
    pd.DataFrame(rows).round(4).to_csv(OUT / "regressions.csv", index=False, encoding="utf-8-sig")

    p("\n[3] 성향별 지지율 기울기 (M2, 지지율 1%p당 변화)")
    for y in A.TARGETS:
        sl = A.approval_slopes(regs[(y, "M2")])
        p(f"  {A.TARGETS[y]}: 진보 {sl['진보']:+.3f}, 보수 {sl['보수']:+.3f}")

    w = A.within_government(d)
    p("\n[4] 정부 내 비교 (추세 제거 후 지지율과의 상관)\n" + w.to_string(index=False))
    w.to_csv(OUT / "within_government.csv", index=False, encoding="utf-8-sig")

    ev = A.event_jumps(merged)
    p("\n[5] 사건 전후 사례\n" + ev.to_string(index=False))
    ev.to_csv(OUT / "event_cases.csv", index=False, encoding="utf-8-sig")

    (OUT / "results.txt").write_text("\n".join(log), encoding="utf-8")

    plots.make_all(merged, d, regs)
    print(f"\n그래프·결과 저장 완료 -> {OUT}")


if __name__ == "__main__":
    main()
