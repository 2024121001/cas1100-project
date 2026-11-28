"""그래프 생성 모듈 (matplotlib). 결과는 output/fig*.png 로 저장."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
OUT = (_HERE.parent if _HERE.name == "src" else _HERE) / "output"
JP, CN = "#2a78d6", "#eb6834"          # 일본=파랑, 중국=주황 (모든 그림에서 고정)
PROG, CONS = "#1baf7a", "#6250d6"      # 진보=청록, 보수=보라
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GOV_BANDS = [("문재인", "2017-05-10", "2022-05-09"), ("윤석열", "2022-05-10", "2024-12-14"),
             ("공백", "2024-12-14", "2025-06-04"), ("이재명", "2025-06-04", "2026-09-30")]


def _setup_font():
    """한글 폰트 자동 탐색: 없으면 경고만 하고 기본 폰트로 진행."""
    for name in ["Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic",
                 "Malgun Gothic", "AppleGothic"]:
        if any(name in f.name for f in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. 그래프의 한글이 깨질 수 있습니다.")
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})


def _grid(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_timeseries(merged):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.2]})
    for i, (name, s, e) in enumerate(GOV_BANDS):
        for a in (ax, ax2):
            a.axvspan(pd.Timestamp(s), pd.Timestamp(e),
                      color="#f1f0ec" if i % 2 == 0 else "#ffffff", zorder=0)
        ax.text(max(pd.Timestamp(s), pd.Timestamp("2018-01-01")) + pd.Timedelta(days=30), 47.5,
                name, color=MUTED, fontsize=9 if name != "공백" else 7)
    ax.plot(merged.date, merged.japan_temp, color=JP, lw=2, marker="o", ms=4, label="일본")
    ax.plot(merged.date, merged.china_temp, color=CN, lw=2, marker="o", ms=4, label="중국")
    ev = {"2019-07": "수출규제", "2020-02": "코로나19", "2023-03": "한일 정상회담",
          "2025-11": "시진핑 방한"}
    for m, lab in ev.items():
        x = pd.Timestamp(m)
        ax.axvline(x, color=MUTED, lw=0.8, ls=":")
        ax.text(x, 16.3, lab, rotation=90, fontsize=8, color=MUTED, ha="right", va="bottom")
    ax.set_ylim(15, 50); ax.set_ylabel("감정온도(도)")
    ax.set_title("일본·중국 호감도 추이 (한국리서치, 2018.2~2026.7)", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93))
    ax.text(merged.date.iloc[-1], merged.japan_temp.iloc[-1] + 1, "일본", color=INK, fontsize=9)
    ax.text(merged.date.iloc[-1], merged.china_temp.iloc[-1] + 1, "중국", color=INK, fontsize=9)
    _grid(ax)
    d = merged  # 결측(NaN) 구간에서 선이 끊기도록 그대로 사용
    ax2.plot(d.date, d.approve_pct, color=MUTED, lw=2, marker="o", ms=3)
    ax2.axhline(45, color=MUTED, lw=0.8, ls="--")
    ax2.text(d.date.iloc[0], 46, "중앙값 45%", fontsize=8, color=MUTED)
    ax2.set_ylabel("직무 긍정률(%)"); ax2.set_ylim(10, 85); _grid(ax2)
    ax2.set_xlim(pd.Timestamp("2017-12-01"), pd.Timestamp("2026-11-01"))
    fig.tight_layout(); fig.savefig(OUT / "fig1_timeseries.png", dpi=200); plt.close(fig)


def fig_group_means(d):
    g = d.groupby("president", sort=False)[["japan_temp", "china_temp"]].mean()
    x = np.arange(len(g)); w = 0.36
    fig, ax = plt.subplots(figsize=(6, 3.6))
    b1 = ax.bar(x - w / 2 - 0.01, g.japan_temp, w, color=JP, label="일본")
    b2 = ax.bar(x + w / 2 + 0.01, g.china_temp, w, color=CN, label="중국")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f", fontsize=9, color=INK, padding=2)
    ideol = d.groupby("president", sort=False).ideology.first()
    ax.set_xticks(x, [f"{p}\n({ideol[p]})" for p in g.index])
    ax.set_ylabel("평균 감정온도(도)"); ax.set_ylim(0, 50)
    ax.set_title("정부별 평균 호감도", loc="left", color=INK)
    ax.legend(frameon=False, ncol=2, loc="upper left"); _grid(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig2_group_means.png", dpi=200); plt.close(fig)


def fig_interaction(d, regs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    for ax, (col, title) in zip(axes, [("japan_temp", "일본 호감도"), ("china_temp", "중국 호감도")]):
        b = regs[(col, "M2")]["coef"]
        for ideo, color, mk, is_c in [("진보", PROG, "o", 0), ("보수", CONS, "^", 1)]:
            g = d[d.ideology == ideo]
            ax.scatter(g.approve_pct, g[col], color=color, marker=mk, s=40,
                       edgecolor="white", lw=1, label=f"{ideo} 정부", zorder=3)
            xs = np.linspace(g.approve_pct.min(), g.approve_pct.max(), 50)
            xc = xs - d.approve_pct.mean()
            ys = b["const"] + b["conservative"] * is_c + (b["approve_c"] + b["cons_x_approve"] * is_c) * xc
            ax.plot(xs, ys, color=color, lw=2)
        ax.set_title(f"지지율과 {title} (M2 적합선)", loc="left", color=INK)
        ax.set_xlabel("대통령 직무 긍정률(%)"); ax.set_ylabel("감정온도(도)"); _grid(ax)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "fig3_interaction.png", dpi=200); plt.close(fig)


def fig_r2(regs):
    labels = {"M1": "정부 성향만 (M1)", "M0_trend_events": "추세+사건만 (M0)",
              "M3": "전부 포함 (M3)"}
    ys = [("japan_temp", "일본"), ("china_temp", "중국"), ("japan_minus_china", "일본-중국 격차")]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(ys)); w = 0.26
    shades = ["#b7b6b0", "#52514e", "#0b0b0b"]
    for i, (m, lab) in enumerate(labels.items()):
        vals = [regs[(y, m)].attrs["r2"] for y, _ in ys]
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=shades[i], label=lab)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [n for _, n in ys]); ax.set_ylim(0, 1.1); ax.set_ylabel("설명력 R²")
    ax.set_title("무엇이 호감도를 더 잘 설명하나 (가설 3)", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left"); _grid(ax)
    fig.tight_layout(); fig.savefig(OUT / "fig4_r2.png", dpi=200); plt.close(fig)


def make_all(merged, d, regs):
    _setup_font()
    OUT.mkdir(exist_ok=True)
    fig_timeseries(merged)
    fig_group_means(d)
    fig_interaction(d, regs)
    fig_r2(regs)
