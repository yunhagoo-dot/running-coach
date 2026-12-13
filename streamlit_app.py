# -*- coding: utf-8 -*-
"""
러닝 코치 (Running Coach) - Streamlit 웹앱
F37.206 컴퓨팅 탐색 기말 프로젝트 / 산업공학과 2025-18585 구윤하

페이지 구성
  0. 홈            : 앱 개요, 주요 기능, 사용 방법
  1. 페이스 계산기  : 거리·시간·페이스 중 2개 입력 → 나머지 계산, 구간 기록표
  2. 기록 예측      : 최근 대회 기록 → VDOT 계산, 다른 거리 기록 예측, 훈련 페이스
  3. 훈련계획 생성기 : 목표 대회·기간·현재 주간거리 → 주차별 계획표 + 그래프 + CSV
  4. 러닝 기록 분석  : CSV 업로드/샘플/직접 입력 → 필터, 통계, 그래프, 추세 예측
"""
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="러닝 코치", page_icon="🏃", layout="wide")

RACES = {"5K": 5.0, "10K": 10.0, "하프마라톤": 21.0975, "풀마라톤": 42.195}
VDOT_MIN, VDOT_MAX = 20.0, 85.0   # 훈련계획에 쓸 수 있는 VDOT 범위
RUN_TYPES = ["Easy", "Long", "Tempo", "Interval", "Race"]
REQUIRED_COLS = ["date", "distance_km", "duration_min"]


# =====================================================================
# 공통 계산 함수
# =====================================================================
def fmt_time(minutes):
    """분(float) → 'H:MM:SS' 또는 'MM:SS' 문자열"""
    if minutes is None or not np.isfinite(minutes) or minutes < 0:
        return "-"
    total = int(round(minutes * 60))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def fmt_pace(min_per_km):
    """페이스(분/km) → 'M:SS/km'"""
    if min_per_km is None or not np.isfinite(min_per_km) or min_per_km <= 0:
        return "-"
    total = int(round(min_per_km * 60))
    m, s = divmod(total, 60)
    return f"{m}:{s:02d}/km"


def time_input(label, key, default=(0, 25, 0)):
    """시·분·초 입력 위젯 3개를 묶어 총 '분'을 반환"""
    st.markdown(f"**{label}**")
    c1, c2, c3 = st.columns(3)
    h = c1.number_input("시", 0, 23, default[0], key=f"{key}_h")
    m = c2.number_input("분", 0, 59, default[1], key=f"{key}_m")
    s = c3.number_input("초", 0, 59, default[2], key=f"{key}_s")
    return h * 60 + m + s / 60


# --- Jack Daniels & Gilbert VDOT 공식 ---------------------------------
def vo2_from_velocity(v):
    """속도 v(m/min)로 달릴 때 필요한 산소섭취량(ml/kg/min)"""
    return -4.60 + 0.182258 * v + 0.000104 * v ** 2


def pct_max(t):
    """t분 동안 유지 가능한 VO2max 비율"""
    return 0.8 + 0.1894393 * math.exp(-0.012778 * t) + 0.2989558 * math.exp(-0.1932605 * t)


def calc_vdot(distance_km, minutes):
    v = distance_km * 1000 / minutes
    return vo2_from_velocity(v) / pct_max(minutes)


def velocity_from_vo2(vo2):
    """vo2_from_velocity의 역함수(이차방정식의 양의 근), 단위 m/min"""
    a, b, c = 0.000104, 0.182258, -(4.60 + vo2)
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def predict_time(vdot, distance_km):
    """주어진 VDOT로 distance_km를 달리는 예상 시간(분) - 이분법으로 계산"""
    lo, hi = 1.0, 1000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if calc_vdot(distance_km, mid) > vdot:   # 너무 빠름 → 시간 늘림
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def riegel(t1, d1, d2, k=1.06):
    """Riegel 공식: T2 = T1 × (D2/D1)^1.06"""
    return t1 * (d2 / d1) ** k


def training_paces(vdot):
    """VDOT → 훈련 강도별 페이스(분/km) 범위"""
    def pace_at(frac):
        return 1000 / velocity_from_vo2(vdot * frac)

    marathon = predict_time(vdot, 42.195) / 42.195
    return {
        "Easy (회복·기초)": (pace_at(0.65), pace_at(0.74), "대화 가능한 편한 강도, 주간 거리의 대부분"),
        "Marathon (마라톤 페이스)": (marathon, marathon, "풀코스 목표 페이스, 장거리 후반부"),
        "Threshold (역치)": (pace_at(0.88), pace_at(0.88), "20~40분 유지 가능한 '편하게 힘든' 강도"),
        "Interval (인터벌)": (pace_at(0.98), pace_at(0.98), "3~5분 반복, VO2max 향상"),
        "Repetition (반복)": (pace_at(1.05), pace_at(1.05), "200~400m 빠른 반복, 스피드·주법"),
    }


def easy_pace_from_vdot(vdot):
    return training_paces(vdot)["Easy (회복·기초)"]


# =====================================================================
# 샘플 데이터 (재현 가능하도록 seed 고정)
# =====================================================================
@st.cache_data
def make_sample_log(seed=42, weeks=16):
    rng = np.random.default_rng(seed)
    start = date(2026, 8, 24)
    rows = []
    for w in range(weeks):
        fitness = w / weeks                       # 0 → 1 로 체력 향상
        days = sorted(rng.choice(7, size=4, replace=False))
        for i, d in enumerate(days):
            dt = start + timedelta(days=7 * w + int(d))
            if i == len(days) - 1:
                kind, dist = "Long", 12 + 8 * fitness + rng.normal(0, 1)
                pace = 6.3 - 0.5 * fitness + rng.normal(0, 0.12)
            elif i == 1 and w % 2 == 0:
                kind, dist = "Tempo", 7 + rng.normal(0, 0.8)
                pace = 5.25 - 0.45 * fitness + rng.normal(0, 0.08)
            elif i == 1:
                kind, dist = "Interval", 6 + rng.normal(0, 0.6)
                pace = 5.0 - 0.45 * fitness + rng.normal(0, 0.08)
            else:
                kind, dist = "Easy", 6 + 2 * fitness + rng.normal(0, 0.8)
                pace = 6.4 - 0.45 * fitness + rng.normal(0, 0.15)
            dist = max(3.0, round(dist, 2))
            hr = 128 + (6.5 - pace) * 22 + rng.normal(0, 4) - 6 * fitness
            rows.append([dt, kind, dist, round(dist * pace, 1), int(hr)])
    # 마지막 주 10K 대회
    rows.append([start + timedelta(days=7 * weeks + 6), "Race", 10.0, 47.5, 176])
    return pd.DataFrame(rows, columns=["date", "type", "distance_km", "duration_min", "avg_hr"])


def clean_log(df):
    """업로드/입력 데이터 검증 및 전처리. (정리된 df, 경고 메시지 목록) 반환"""
    msgs = []
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"필수 열이 없습니다: {', '.join(missing)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["distance_km", "duration_min"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "avg_hr" in df.columns:
        df["avg_hr"] = pd.to_numeric(df["avg_hr"], errors="coerce")
    else:
        df["avg_hr"] = np.nan
    if "type" not in df.columns:
        df["type"] = "Easy"
    df["type"] = df["type"].fillna("Easy").astype(str)
    n0 = len(df)
    df = df.dropna(subset=REQUIRED_COLS)
    df = df[(df["distance_km"] > 0) & (df["duration_min"] > 0)]
    df["pace"] = df["duration_min"] / df["distance_km"]
    df = df[(df["pace"] >= 2.5) & (df["pace"] <= 15)]       # 비현실적 값 제거
    if len(df) < n0:
        msgs.append(f"형식이 잘못되었거나 비현실적인 {n0 - len(df)}개 행을 제외했습니다.")
    return df.sort_values("date").reset_index(drop=True), msgs


# =====================================================================
# 세션 상태 초기화 (페이지 간 데이터 공유)
# =====================================================================
if "vdot" not in st.session_state:
    st.session_state.vdot = None          # 기록 예측/기록 분석에서 계산한 VDOT
    st.session_state.vdot_source = ""
if "log" not in st.session_state:
    st.session_state.log, _ = clean_log(make_sample_log())
    st.session_state.log_source = "샘플 데이터"


# =====================================================================
# 사이드바
# =====================================================================
st.sidebar.title("🏃 러닝 코치")
PAGES = ["🏠 홈", "⏱️ 페이스 계산기", "🔮 기록 예측 & 훈련 페이스", "📅 훈련계획 생성기", "📊 러닝 기록 분석"]
page = st.sidebar.radio("메뉴", PAGES)
st.sidebar.divider()
if st.session_state.vdot:
    st.sidebar.metric("현재 저장된 VDOT", f"{st.session_state.vdot:.1f}")
    st.sidebar.caption(f"출처: {st.session_state.vdot_source}")
else:
    st.sidebar.info("아직 저장된 VDOT가 없어요.\n'기록 예측' 또는 '기록 분석'에서 저장할 수 있어요.")
st.sidebar.caption("F37.206 컴퓨팅 탐색 기말 프로젝트\n산업공학과 구윤하")


# =====================================================================
# 0. 홈
# =====================================================================
def page_home():
    st.title("🏃 러닝 코치: 기록 예측부터 훈련계획까지")
    st.write(
        "러닝을 시작한 사람이 가장 자주 하는 고민은 **'이 페이스로 대회 나가면 몇 분이 나올까?'**, "
        "**'목표까지 매주 얼마나, 얼마나 빠르게 달려야 할까?'**, **'요즘 실력이 늘고 있나?'** 입니다. "
        "이 앱은 세 가지 질문에 숫자로 답해 주는 개인 러닝 도우미입니다."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.info("**⏱️ 페이스 계산기**\n\n거리·시간·페이스 중 2개만 넣으면 나머지를 계산하고 구간별 통과 시간을 보여줍니다.")
    c2.info("**🔮 기록 예측**\n\n최근 대회 기록으로 VDOT(달리기 체력 지수)를 구해 다른 거리 기록과 훈련 페이스를 예측합니다.")
    c3.info("**📅 훈련계획 생성기**\n\n목표 대회·기간·현재 주간 거리로 주차별 맞춤 훈련표를 만들고 CSV로 내려받습니다.")
    c4.info("**📊 러닝 기록 분석**\n\n내 기록(CSV)을 올리거나 직접 입력해 주간 거리, 페이스 추세, 심박 효율을 분석합니다.")

    st.subheader("📖 사용 방법")
    st.markdown(
        """
1. 왼쪽 **메뉴**에서 원하는 기능을 고릅니다.
2. **기록 예측** 페이지에서 최근 대회 기록을 넣고 **'VDOT 저장'** 을 누릅니다.
   (기록이 없다면 **러닝 기록 분석** 페이지에서 내 기록으로부터 VDOT를 추정해 저장할 수도 있어요.)
3. **훈련계획 생성기**로 가면 저장된 VDOT가 자동으로 불러와져 내 수준에 맞는 페이스가 계획표에 들어갑니다.
4. **러닝 기록 분석**에서는 샘플 데이터로 먼저 둘러본 뒤, 내 CSV를 올리거나 오늘 달린 기록을 추가해 보세요.
"""
    )
    st.subheader("🔗 기능 간 연계 흐름")
    st.graphviz_chart(
        """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#FFF1EC", fontname="sans-serif"];
  A [label="러닝 기록 분석\\n(CSV/직접 입력)"]; B [label="기록 예측\\n(대회 기록 입력)"];
  V [label="VDOT\\n(세션에 저장)", fillcolor="#FF6B4A", fontcolor="white"];
  P [label="훈련 페이스"]; T [label="훈련계획 생성기\\n(주차별 계획 + CSV)"];
  A -> V; B -> V; V -> P; V -> T; P -> T;
}
"""
    )
    st.subheader("🧮 사용한 계산 모델")
    st.markdown(
        """
- **Riegel 공식**: T₂ = T₁ × (D₂ / D₁)^1.06 — 한 거리의 기록으로 다른 거리 기록을 추정
- **Daniels–Gilbert VDOT 공식**: 속도별 산소 요구량과 시간별 유지 가능 비율로 '유효 VO₂max'를 계산 → 거리별 예상 기록과 훈련 강도별 페이스 산출
- **선형 회귀(numpy.polyfit)**: 날짜에 따른 페이스 변화 추세를 구해 향후 페이스를 예측
"""
    )
    st.caption("⚠️ 예측값은 일반적인 모델에 따른 추정치이며, 코스·날씨·컨디션에 따라 실제 기록은 달라질 수 있습니다.")


# =====================================================================
# 1. 페이스 계산기
# =====================================================================
def page_pace():
    st.title("⏱️ 페이스 계산기")
    st.write("거리, 시간, 페이스 중 **모르는 하나**를 고르고 나머지 두 값을 입력하세요.")

    mode = st.radio("무엇을 계산할까요?", ["페이스", "완주 시간", "거리"], horizontal=True)
    col_in, col_out = st.columns([1, 1])

    with col_in:
        st.subheader("입력")
        dist = minutes = pace = None
        if mode in ["페이스", "완주 시간"]:
            preset = st.selectbox("거리 선택", list(RACES.keys()) + ["직접 입력"], index=1)
            if preset == "직접 입력":
                dist = st.number_input("거리 (km)", 0.1, 300.0, 7.0, 0.1)
            else:
                dist = RACES[preset]
        if mode in ["페이스", "거리"]:
            minutes = time_input("기록 (시:분:초)", "pc_time", (0, 55, 0))
        if mode in ["완주 시간", "거리"]:
            st.markdown("**페이스 (분:초 /km)**")
            p1, p2 = st.columns(2)
            pm = p1.number_input("분", 2, 15, 5, key="pc_pm")
            ps = p2.number_input("초", 0, 59, 30, key="pc_ps")
            pace = pm + ps / 60

    with col_out:
        st.subheader("결과")
        if mode == "페이스":
            if minutes <= 0:
                st.warning("기록을 0보다 크게 입력해 주세요.")
                return
            pace = minutes / dist
        elif mode == "완주 시간":
            minutes = pace * dist
        else:
            if minutes <= 0:
                st.warning("기록을 0보다 크게 입력해 주세요.")
                return
            dist = minutes / pace

        speed = dist / (minutes / 60)
        m1, m2, m3 = st.columns(3)
        m1.metric("거리", f"{dist:.2f} km")
        m2.metric("완주 시간", fmt_time(minutes))
        m3.metric("페이스", fmt_pace(pace))
        st.metric("평균 속도", f"{speed:.2f} km/h", help="러닝머신 설정값으로 쓸 수 있어요.")
        if pace < 2.5:
            st.error("세계 기록보다 빠른 페이스예요. 입력값을 확인해 주세요.")
        elif pace > 12:
            st.info("걷기에 가까운 페이스예요.")

    st.divider()
    st.subheader("📍 구간별 통과 시간 (스플릿)")
    split = st.select_slider("구간 간격 (km)", options=[0.5, 1.0, 2.0, 5.0], value=1.0 if dist <= 21.1 else 5.0)
    strategy = st.radio("페이스 전략", ["이븐 페이스", "네거티브 스플릿 (후반 2% 빠르게)"], horizontal=True)
    marks = list(np.arange(split, dist, split)) + [dist]
    rows, prev = [], 0.0
    for km in marks:
        if strategy.startswith("이븐"):
            t = pace * km
        else:   # 전반은 1% 느리게, 후반은 1% 빠르게 → 전체 기록은 동일
            half = dist / 2
            t = pace * 1.01 * min(km, half) + pace * 0.99 * max(0, km - half)
        rows.append({"지점(km)": round(km, 2), "누적 시간": fmt_time(t), "구간 페이스": fmt_pace((t - prev) / (km - (rows[-1]["지점(km)"] if rows else 0)))})
        prev = t
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(400, 38 * (len(rows) + 1)))


# =====================================================================
# 2. 기록 예측 & 훈련 페이스
# =====================================================================
def page_predict():
    st.title("🔮 기록 예측 & 훈련 페이스")
    st.write("최근에 **전력으로** 달린 기록 하나를 입력하면, 다른 거리의 예상 기록과 강도별 훈련 페이스를 알려드려요.")

    c1, c2 = st.columns([1, 1])
    with c1:
        race = st.selectbox("기준 기록의 거리", list(RACES.keys()) + ["직접 입력"], index=1)
        d = st.number_input("거리 (km)", 1.0, 100.0, 7.0, 0.1) if race == "직접 입력" else RACES[race]
        t = time_input("기록 (시:분:초)", "pr_time", (0, 50, 0))
    if t <= 0:
        st.warning("기록을 입력해 주세요.")
        return
    pace = t / d
    if pace < 2.5 or pace > 12:
        st.error(f"입력한 기록의 페이스({fmt_pace(pace)})가 현실적인 범위를 벗어났어요. 다시 확인해 주세요.")
        return

    vdot = calc_vdot(d, t)
    with c2:
        st.metric("나의 VDOT", f"{vdot:.1f}", help="Daniels의 '유효 VO₂max'. 높을수록 지구력이 좋다는 뜻입니다.")
        level = ("입문" if vdot < 35 else "중급" if vdot < 45 else "상급" if vdot < 55 else "엘리트급")
        st.write(f"수준: **{level}** · 기준 페이스 {fmt_pace(pace)}")
        if not VDOT_MIN <= vdot <= VDOT_MAX:
            st.warning(f"VDOT {vdot:.1f}는 이 앱의 훈련계획 범위({VDOT_MIN:.0f}~{VDOT_MAX:.0f}) 밖이라 저장할 수 없어요. "
                       "예측 기록은 참고용으로만 봐 주세요.")
        elif st.button("💾 이 VDOT 저장 (훈련계획에 사용)", type="primary"):
            st.session_state.vdot = vdot
            st.session_state.vdot_source = f"기록 예측 ({race} {fmt_time(t)})"
            st.success("저장했어요! '훈련계획 생성기'에서 자동으로 사용됩니다.")

    st.subheader("🏁 거리별 예상 기록")
    rows = []
    for name, dist in RACES.items():
        tv, tr = predict_time(vdot, dist), riegel(t, d, dist)
        rows.append({"거리": name, "VDOT 예측": fmt_time(tv), "VDOT 페이스": fmt_pace(tv / dist),
                     "Riegel 예측": fmt_time(tr), "두 모델 차이": f"{abs(tv - tr):.1f}분", "_v": tv, "_r": tr})
    pred = pd.DataFrame(rows)
    st.dataframe(pred.drop(columns=["_v", "_r"]), hide_index=True, width="stretch")

    fig = go.Figure()
    fig.add_bar(x=pred["거리"], y=pred["_v"], name="VDOT 모델", marker_color="#FF6B4A")
    fig.add_bar(x=pred["거리"], y=pred["_r"], name="Riegel 공식", marker_color="#4A90E2")
    fig.update_layout(barmode="group", yaxis_title="예상 기록 (분)", height=360, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("두 모델은 짧은 거리에서는 비슷하지만, 기준 거리에서 멀어질수록 차이가 커집니다. "
               "풀마라톤 예측은 충분한 장거리 훈련을 했다는 가정이 필요해요.")

    st.subheader("🎯 강도별 훈련 페이스")
    tp = training_paces(vdot)
    tdf = pd.DataFrame([{"강도": k, "페이스": fmt_pace(a) if abs(a - b) < 1e-6 else f"{fmt_pace(b)} ~ {fmt_pace(a)}", "설명": desc}
                        for k, (a, b, desc) in tp.items()])
    st.dataframe(tdf, hide_index=True, width="stretch")

    st.subheader("📈 VDOT가 오르면 기록은 얼마나 줄까?")
    lo = float(min(max(VDOT_MIN, round(vdot) - 5), VDOT_MAX - 5))
    hi = float(max(min(VDOT_MAX, round(vdot) + 10), lo + 5))
    target = st.slider("목표 VDOT", lo, hi, float(min(max(round(vdot) + 3, lo), hi)), 0.5)
    goal_race = st.selectbox("확인할 거리", list(RACES.keys()), index=2, key="goal_race")
    gd = RACES[goal_race]
    now_t, new_t = predict_time(vdot, gd), predict_time(target, gd)
    st.write(f"VDOT {vdot:.1f} → {target:.1f} 이 되면 **{goal_race}** 예상 기록이 "
             f"**{fmt_time(now_t)} → {fmt_time(new_t)}** ({now_t - new_t:+.1f}분)로 바뀝니다.")
    xs = np.arange(30, 71, 1.0)
    curve = pd.DataFrame({"VDOT": xs, "예상 기록(분)": [predict_time(x, gd) for x in xs]})
    fig2 = px.line(curve, x="VDOT", y="예상 기록(분)", title=f"{goal_race}: VDOT별 예상 기록")
    fig2.add_scatter(x=[vdot, target], y=[now_t, new_t], mode="markers+text", text=["현재", "목표"],
                     textposition="top center", marker=dict(size=12, color=["#4A90E2", "#FF6B4A"]), showlegend=False)
    fig2.update_layout(height=360)
    st.plotly_chart(fig2, width="stretch")


# =====================================================================
# 3. 훈련계획 생성기
# =====================================================================
def build_plan(goal, weeks, base_km, runs, vdot, start_date):
    """주차별 훈련계획 DataFrame 생성"""
    gd = RACES[goal]
    peak_target = {"5K": 40, "10K": 50, "하프마라톤": 60, "풀마라톤": 75}[goal]
    peak_km = max(base_km * 1.1, min(peak_target, base_km * 1.8))

    taper = 1 if weeks <= 10 else 2 if goal != "풀마라톤" else 3
    n_base = max(1, round((weeks - taper) * 0.4))
    n_build = max(1, round((weeks - taper) * 0.35))
    n_peak = weeks - taper - n_base - n_build
    phases = ["기초기"] * n_base + ["강화기"] * n_build + ["실전기"] * n_peak + ["테이퍼"] * taper

    tp = training_paces(vdot)
    easy = f"{fmt_pace(tp['Easy (회복·기초)'][1])}~{fmt_pace(tp['Easy (회복·기초)'][0])}"
    thr = fmt_pace(tp["Threshold (역치)"][0])
    itv = fmt_pace(tp["Interval (인터벌)"][0])
    rp = fmt_pace(predict_time(vdot, gd) / gd)

    rows, vol = [], base_km
    for w in range(weeks):
        ph = phases[w]
        if ph == "테이퍼":
            k = weeks - w                      # 남은 주 수 (마지막 주 = 1)
            vol = peak_km * (0.4 + 0.2 * (k - 1))
            vol = min(vol, peak_km * 0.8)
        elif (w + 1) % 4 == 0:
            vol = rows[-1]["주간거리(km)"] * 0.8 if rows else base_km   # 회복 주
        elif rows and "회복주" in rows[-1]["단계"]:
            vol = max(r["주간거리(km)"] for r in rows)   # 회복주 다음 주는 회복 전 수준으로 복귀
        else:
            prev = rows[-1]["주간거리(km)"] if rows else base_km / 1.1
            vol = min(peak_km, prev * 1.1)     # 10% 규칙
        vol = math.floor(vol * 10) / 10        # 내림 처리해 반올림으로 10%를 넘지 않게 함
        is_recovery = ph != "테이퍼" and (w + 1) % 4 == 0
        long_km = round(min(vol * 0.32, gd * (0.75 if goal == "풀마라톤" else 1.2), 35), 1)

        if ph == "기초기" or is_recovery:
            quality = "이지런 마지막에 20초 질주(스트라이드) 6회"
        elif ph == "강화기":
            quality = f"역치런 {3 + min(w, 6)}km @ {thr}"
        elif ph == "실전기":
            quality = f"인터벌 1km × {min(4 + w // 3, 8)}회 @ {itv} (휴식 2~3분) + 목표 페이스 {min(gd, 8):.0f}km @ {rp}"
        else:
            quality = f"목표 페이스 {min(gd * 0.25, 5):.0f}km @ {rp} (짧고 가볍게)"
        n_easy = max(runs - 2, 1)
        easy_km = round(max(vol - long_km - 8, 3 * n_easy) / n_easy, 1)
        last = w == weeks - 1
        rows.append({
            "주차": w + 1,
            "시작일": (start_date + timedelta(weeks=w)).strftime("%m/%d"),
            "단계": ph + (" (회복주)" if is_recovery else ""),
            "주간거리(km)": vol,
            "장거리런": f"🏁 {goal} 대회!" if last else f"{long_km}km @ {easy}",
            "포인트 훈련": quality,
            "이지런": f"{n_easy}회 × {easy_km}km @ {easy}",
        })
    return pd.DataFrame(rows)


def page_plan():
    st.title("📅 맞춤 훈련계획 생성기")
    st.write("목표와 현재 상태를 입력하면 **기초기 → 강화기 → 실전기 → 테이퍼** 순서로 주차별 계획을 만들어 드려요.")

    with st.form("plan_form"):
        c1, c2, c3 = st.columns(3)
        goal = c1.selectbox("목표 대회", list(RACES.keys()), index=1)
        weeks = c1.slider("준비 기간 (주)", 6, 24, 12)
        base_km = c2.number_input("현재 주간 거리 (km)", 5.0, 150.0, 20.0, 1.0)
        runs = c2.slider("주당 달리기 횟수", 3, 6, 4)
        start_date = c3.date_input("훈련 시작일", date.today())
        saved = st.session_state.vdot
        default_vdot = float(min(max(round(saved, 1), VDOT_MIN), VDOT_MAX)) if saved else 40.0
        vdot = c3.number_input("VDOT (기록 예측 페이지에서 저장한 값이 자동 입력됨)", VDOT_MIN, VDOT_MAX,
                               default_vdot, 0.5)
        submitted = st.form_submit_button("📋 훈련계획 만들기", type="primary")

    if not saved:
        st.info("💡 VDOT를 모르면 '기록 예측' 페이지에서 최근 기록으로 계산·저장해 보세요. (지금은 입력값 사용)")
    if submitted:
        st.session_state.plan = build_plan(goal, weeks, base_km, runs, vdot, start_date)
        st.session_state.plan_meta = (goal, vdot)
    if "plan" not in st.session_state:
        st.caption("위 조건을 입력하고 버튼을 눌러 주세요.")
        return

    plan = st.session_state.plan
    goal, vdot = st.session_state.plan_meta
    gd = RACES[goal]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("목표 대회", goal)
    m2.metric("예상 기록", fmt_time(predict_time(vdot, gd)))
    m3.metric("최대 주간거리", f"{plan['주간거리(km)'].max():.0f} km")
    m4.metric("총 훈련거리", f"{plan['주간거리(km)'].sum():.0f} km")
    peak_need = {"5K": 25, "10K": 30, "하프마라톤": 40, "풀마라톤": 55}[goal]
    if plan["주간거리(km)"].max() < peak_need:
        st.warning(f"⚠️ 현재 주간거리로는 최대 주간거리가 {goal} 권장 수준({peak_need}km 이상)에 못 미쳐요. "
                   "준비 기간을 늘리거나 더 짧은 대회를 먼저 목표로 잡는 것을 추천해요.")

    color_map = {"기초기": "#9BC53D", "강화기": "#4A90E2", "실전기": "#FF6B4A", "테이퍼": "#B0B0B0"}
    plan["_phase"] = plan["단계"].str.replace(" (회복주)", "", regex=False)
    fig = px.bar(plan, x="주차", y="주간거리(km)", color="_phase", color_discrete_map=color_map,
                 hover_data=["단계", "장거리런"], labels={"_phase": "단계"}, title="주차별 훈련량")
    fig.update_layout(height=360, xaxis=dict(dtick=1))
    st.plotly_chart(fig, width="stretch")
    plan = plan.drop(columns=["_phase"])

    st.dataframe(plan, hide_index=True, width="stretch")
    st.download_button("⬇️ 계획표 CSV 다운로드", plan.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"training_plan_{goal}.csv", mime="text/csv")
    with st.expander("계획을 만드는 규칙"):
        st.markdown(
            """
- **10% 규칙**: 부상 예방을 위해 주간 거리는 전주 대비 최대 10%까지만 늘립니다. (회복주 다음 주에 원래 수준으로 돌아가는 경우는 예외)
- **회복주**: 4주마다 주간 거리를 20% 줄여 몸이 적응할 시간을 주고, 다음 주에는 회복 전 수준으로 돌아갑니다.
- **최대 주간거리**: 목표 대회별 권장치와 '현재 주간거리 × 1.8' 중 작은 값으로 제한합니다.
- **장거리런**: 주간 거리의 약 30%, 대회 거리에 따라 상한(최대 35km)을 둡니다.
- **단계별 포인트 훈련**: 기초기(스트라이드) → 강화기(역치런) → 실전기(인터벌·목표 페이스) → 테이퍼(가볍게).
- **페이스**: 모두 VDOT로 계산한 개인 맞춤 페이스입니다.
"""
        )


# =====================================================================
# 4. 러닝 기록 분석
# =====================================================================
def page_log():
    st.title("📊 러닝 기록 분석")

    with st.expander("📂 데이터 불러오기 / 기록 추가", expanded=False):
        t1, t2, t3 = st.tabs(["CSV 업로드", "기록 직접 추가", "샘플로 초기화"])
        with t1:
            st.write("필수 열: `date`, `distance_km`, `duration_min` · 선택 열: `type`, `avg_hr`")
            st.download_button("양식(샘플 CSV) 받기", make_sample_log().to_csv(index=False).encode("utf-8-sig"),
                               "sample_runs.csv", "text/csv")
            up = st.file_uploader("러닝 기록 CSV 파일", type=["csv"])
            if up is not None and st.button("이 파일로 분석하기"):
                try:
                    df, msgs = clean_log(pd.read_csv(up))
                    if df.empty:
                        st.error("사용할 수 있는 행이 없습니다. 파일 내용을 확인해 주세요.")
                    else:
                        st.session_state.log, st.session_state.log_source = df, up.name
                        for m in msgs:
                            st.warning(m)
                        st.success(f"{len(df)}개 기록을 불러왔어요.")
                except Exception as e:
                    st.error(f"파일을 읽지 못했어요: {e}")
        with t2:
            with st.form("add_run", clear_on_submit=True):
                a1, a2, a3, a4, a5 = st.columns(5)
                d = a1.date_input("날짜", date.today())
                ty = a2.selectbox("종류", RUN_TYPES)
                km = a3.number_input("거리(km)", 0.0, 100.0, 5.0, 0.1)
                mn = a4.number_input("시간(분)", 0.0, 600.0, 30.0, 0.5)
                hr = a5.number_input("평균심박(선택, 0=없음)", 0, 220, 0)
                if st.form_submit_button("➕ 추가"):
                    if km <= 0 or mn <= 0:
                        st.error("거리와 시간은 0보다 커야 해요.")
                    elif not 2.5 <= mn / km <= 15:
                        st.error(f"페이스 {fmt_pace(mn / km)}는 현실적인 범위(2:30~15:00/km)를 벗어났어요.")
                    else:
                        new = pd.DataFrame([{"date": d, "type": ty, "distance_km": km, "duration_min": mn,
                                             "avg_hr": hr if hr > 0 else np.nan}])
                        merged = pd.concat([st.session_state.log.drop(columns=["pace"]), new])
                        st.session_state.log, _ = clean_log(merged)
                        st.success(f"{d} {km}km 기록을 추가했어요.")
        with t3:
            if st.button("샘플 데이터로 되돌리기"):
                st.session_state.log, _ = clean_log(make_sample_log())
                st.session_state.log_source = "샘플 데이터"
                st.success("샘플 데이터로 초기화했어요.")

    log = st.session_state.log
    st.caption(f"현재 데이터: **{st.session_state.log_source}** · 전체 {len(log)}개 기록")
    if log.empty:
        st.warning("분석할 기록이 없어요.")
        return

    # ---- 필터 ----
    f1, f2 = st.columns([2, 1])
    dmin, dmax = log["date"].min().date(), log["date"].max().date()
    rng = f1.date_input("기간", (dmin, dmax), min_value=dmin, max_value=dmax)
    types = f2.multiselect("종류", sorted(log["type"].unique()), default=sorted(log["type"].unique()))
    if not isinstance(rng, (tuple, list)) or len(rng) != 2:
        st.info("기간의 끝 날짜까지 선택해 주세요.")
        return
    df = log[(log["date"].dt.date >= rng[0]) & (log["date"].dt.date <= rng[1]) & (log["type"].isin(types))]
    if df.empty:
        st.warning("선택한 조건에 맞는 기록이 없어요. 기간이나 종류를 바꿔 보세요.")
        return

    # ---- 요약 지표 ----
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("총 거리", f"{df['distance_km'].sum():.1f} km")
    k2.metric("달린 횟수", f"{len(df)}회")
    k3.metric("평균 페이스", fmt_pace(df["duration_min"].sum() / df["distance_km"].sum()))
    k4.metric("최장 거리", f"{df['distance_km'].max():.1f} km")
    k5.metric("총 시간", fmt_time(df["duration_min"].sum()))

    tab1, tab2, tab3, tab4 = st.tabs(["주간 거리", "페이스 추세", "심박 효율", "VDOT 추정"])
    with tab1:
        wk = df.set_index("date").resample("W-MON", label="left", closed="left")["distance_km"].sum().reset_index()
        wk.columns = ["주 시작일", "주간거리(km)"]
        wk["증가율(%)"] = wk["주간거리(km)"].pct_change().replace([np.inf, -np.inf], np.nan) * 100
        fig = px.bar(wk, x="주 시작일", y="주간거리(km)", title="주간 누적 거리")
        fig.add_scatter(x=wk["주 시작일"], y=wk["주간거리(km)"].rolling(4, min_periods=1).mean(),
                        mode="lines", name="4주 이동평균", line=dict(color="#FF6B4A"))
        fig.update_layout(height=380)
        st.plotly_chart(fig, width="stretch")
        risky = wk[wk["증가율(%)"] > 10]
        if len(risky):
            st.warning(f"⚠️ 전주 대비 10% 넘게 거리를 늘린 주가 {len(risky)}번 있어요: "
                       + ", ".join(risky["주 시작일"].dt.strftime("%m/%d")) + " — 부상 위험에 주의하세요.")
        else:
            st.success("주간 거리를 무리 없이(10% 이내) 늘려 왔어요.")
        c1, c2 = st.columns(2)
        pie = df.groupby("type")["distance_km"].sum().reset_index()
        c1.plotly_chart(px.pie(pie, names="type", values="distance_km", title="종류별 거리 비중", hole=0.4),
                        width="stretch")
        easy_share = pie.loc[pie["type"].isin(["Easy", "Long"]), "distance_km"].sum() / pie["distance_km"].sum() * 100
        c2.metric("편한 강도(Easy+Long) 비중", f"{easy_share:.0f}%")
        c2.caption("일반적으로 전체 거리의 약 80%를 편한 강도로 달리는 것이 권장됩니다(80/20 원칙).")

    with tab2:
        sel = st.selectbox("추세를 볼 종류", ["전체"] + sorted(df["type"].unique()), key="trend_type")
        tdf = df if sel == "전체" else df[df["type"] == sel]
        fig = px.scatter(tdf, x="date", y="pace", color="type", hover_data=["distance_km", "duration_min"],
                         labels={"pace": "페이스(분/km)", "date": "날짜"}, title="날짜별 페이스")
        fig.update_yaxes(autorange="reversed")
        if len(tdf) >= 3 and tdf["date"].nunique() >= 2:
            x = (tdf["date"] - tdf["date"].min()).dt.days.values
            slope, icpt = np.polyfit(x, tdf["pace"].values, 1)
            xs = np.array([0, x.max()])
            fig.add_scatter(x=tdf["date"].min() + pd.to_timedelta(xs, unit="D"), y=icpt + slope * xs,
                            mode="lines", name="추세선", line=dict(color="black", dash="dash"))
            st.plotly_chart(fig, width="stretch")
            per_month = slope * 30 * 60
            ahead = st.slider("몇 주 뒤 페이스를 예측할까요?", 1, 12, 4)
            fut = icpt + slope * (x.max() + 7 * ahead)
            c1, c2 = st.columns(2)
            c1.metric("한 달 페이스 변화", f"{per_month:+.0f}초/km", delta=f"{-per_month:+.0f}초",
                      delta_color="normal")
            c2.metric(f"{ahead}주 뒤 예상 평균 페이스", fmt_pace(fut))
            st.caption("음수(-)는 페이스가 빨라지고 있다는 뜻이에요. 단순 선형 추세이므로 먼 미래일수록 오차가 커집니다.")
        else:
            st.plotly_chart(fig, width="stretch")
            st.info("추세선을 그리려면 서로 다른 날짜의 기록이 3개 이상 필요해요.")

    with tab3:
        hdf = df.dropna(subset=["avg_hr"])
        if len(hdf) < 3:
            st.info("심박(avg_hr) 데이터가 있는 기록이 3개 이상 있어야 분석할 수 있어요.")
        else:
            hdf = hdf.assign(efficiency=(1000 / hdf["pace"]) / hdf["avg_hr"])   # 심박 1회당 이동 거리(m)
            c1, c2 = st.columns(2)
            f1_ = px.scatter(hdf, x="pace", y="avg_hr", color="type", trendline=None,
                             labels={"pace": "페이스(분/km)", "avg_hr": "평균 심박"}, title="페이스 vs 심박")
            c1.plotly_chart(f1_, width="stretch")
            hdf["월"] = hdf["date"].dt.strftime("%Y-%m")
            mon = hdf.groupby("월")["efficiency"].mean().reset_index()
            f2_ = px.line(mon, x="월", y="efficiency", markers=True, title="월별 심박 효율 (m/박동)",
                          labels={"efficiency": "심박 1회당 이동거리(m)"})
            c2.plotly_chart(f2_, width="stretch")
            if len(mon) >= 2:
                ch = (mon["efficiency"].iloc[-1] / mon["efficiency"].iloc[0] - 1) * 100
                st.write(f"첫 달 대비 마지막 달 심박 효율이 **{ch:+.1f}%** 변했어요. "
                         + ("같은 심박으로 더 빨리 달리게 됐다는 뜻이에요 👍" if ch > 0 else "피로 누적이나 더운 날씨의 영향일 수 있어요."))

    with tab4:
        cand = df[df["distance_km"] >= 3].copy()
        if cand.empty:
            st.info("3km 이상 기록이 있어야 VDOT를 추정할 수 있어요.")
        else:
            cand["VDOT"] = [calc_vdot(r.distance_km, r.duration_min) for r in cand.itertuples()]
            best = cand.loc[cand["VDOT"].idxmax()]
            st.write(f"선택한 기간에서 가장 좋은 기록: **{best['date']:%Y-%m-%d} {best['type']} "
                     f"{best['distance_km']:.1f}km {fmt_time(best['duration_min'])}** ({fmt_pace(best['pace'])})")
            st.metric("추정 VDOT", f"{best['VDOT']:.1f}")
            fig = px.scatter(cand, x="date", y="VDOT", color="type", title="기록별 VDOT (전력 질주가 아닌 기록은 낮게 나옴)")
            fig.update_layout(height=340)
            st.plotly_chart(fig, width="stretch")
            if not VDOT_MIN <= best["VDOT"] <= VDOT_MAX:
                st.warning(f"추정 VDOT가 훈련계획 범위({VDOT_MIN:.0f}~{VDOT_MAX:.0f}) 밖이라 저장할 수 없어요.")
            elif st.button("💾 이 VDOT 저장 (훈련계획에 사용)", type="primary", key="save_vdot_log"):
                st.session_state.vdot = float(best["VDOT"])
                st.session_state.vdot_source = f"기록 분석 ({best['date']:%m/%d} {best['distance_km']:.1f}km)"
                st.success("저장했어요! '훈련계획 생성기'에서 자동으로 사용됩니다.")

    with st.expander("📄 필터링된 원본 기록 보기"):
        show = df.assign(date=df["date"].dt.date, pace=df["pace"].map(fmt_pace))
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("⬇️ CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"), "my_runs_filtered.csv", "text/csv")


# =====================================================================
# 라우팅
# =====================================================================
{PAGES[0]: page_home, PAGES[1]: page_pace, PAGES[2]: page_predict,
 PAGES[3]: page_plan, PAGES[4]: page_log}[page]()
