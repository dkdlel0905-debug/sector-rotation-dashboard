import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

# =========================
# 상수 정의
# =========================
SECTOR_ETFS = {
    "XLK": "기술",
    "XLF": "금융",
    "XLV": "헬스케어",
    "XLY": "경기소비재",
    "XLC": "커뮤니케이션",
    "XLI": "산업재",
    "XLP": "필수소비재",
    "XLE": "에너지",
    "XLU": "유틸리티",
    "XLRE": "부동산",
    "XLB": "소재",
}
BENCHMARK = "SPY"

PERIOD_OPTIONS = {
    "1주": 5,
    "1개월": 21,
    "3개월": 63,
    "6개월": 126,
    "1년": 252,
}

# 모든 Plotly 차트 공통 레이아웃
common_layout = dict(
    template="plotly_white",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=20, r=20, t=40, b=20),
)


# =========================
# 유틸 / 데이터 로드
# =========================
def _unique_keep_order(items: list[str]) -> list[str]:
    """순서를 유지하면서 중복을 제거한다."""
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def format_sector_label(ticker: str) -> str:
    """티커를 '한국어 섹터명 (티커)' 형식으로 변환한다."""
    if ticker == BENCHMARK:
        return f"벤치마크 ({BENCHMARK})"
    return f"{SECTOR_ETFS.get(ticker, ticker)} ({ticker})"


@st.cache_data(ttl=300)
def load_market_data(tickers: tuple[str, ...]) -> pd.DataFrame:
    """yfinance에서 1년치 데이터를 한 번에 다운로드한다(캐싱 적용)."""
    df = yf.download(list(tickers), period="1y", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError("빈 데이터")
    df = df.dropna(how="all")
    return df


def build_field_df(raw: pd.DataFrame, field: str, tickers: list[str]) -> pd.DataFrame:
    """
    yfinance 멀티인덱스 반환 형태에서 특정 필드(예: Close/Volume)만 티커별 컬럼으로 추출한다.
    - 최신 형태: 레벨0=Price 항목, 레벨1=Ticker → raw[field][ticker]
    - 예외적으로 레벨 순서가 반대인 경우도 방어한다.
    """
    out = pd.DataFrame(index=raw.index)

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = raw.columns.get_level_values(0)
        lvl1 = raw.columns.get_level_values(1)

        if field in set(lvl0):
            field_df = raw[field].copy()
            out = field_df.reindex(columns=tickers)
        elif field in set(lvl1):
            # (티커, 필드) 형태로 들어온 경우 방어
            field_df = raw.xs(field, axis=1, level=1)
            out = field_df.reindex(columns=tickers)
        else:
            out = out.reindex(columns=tickers)
    else:
        # 단일 티커/구형 형태 방어
        if field in raw.columns:
            t = tickers[0] if tickers else field
            out[t] = raw[field]
        else:
            out = out.reindex(columns=tickers)

    out = out.dropna(how="all")
    return out


def tail_window(series: pd.Series, n: int) -> pd.Series:
    """최근 n영업일 범위로 자르되, 데이터가 부족하면 가능한 범위를 반환한다."""
    s = series.dropna()
    if s.empty:
        return s
    n_eff = min(n, len(s))
    return s.tail(n_eff)


# =========================
# 계산 함수
# =========================
def period_return_pct(series: pd.Series, n: int) -> float:
    """최근 n영업일 단순 수익률(%)을 계산한다."""
    w = tail_window(series, n)
    if len(w) < 2:
        return np.nan
    return (w.iloc[-1] / w.iloc[0] - 1) * 100.0


def normalized_cum_return_pct(series: pd.Series, n: int) -> pd.Series:
    """최근 n영업일 기간 시작값 대비 정규화 누적 수익률(%) 시계열을 반환한다."""
    w = tail_window(series, n)
    if len(w) < 2:
        return pd.Series(dtype=float)
    base = w.iloc[0]
    return (w / base - 1) * 100.0


def normalized_relative_strength_pct(sector_close: pd.Series, spy_close: pd.Series, n: int) -> pd.Series:
    """
    상대강도(%) 시계열:
    ratio = sector_close / spy_close
    (ratio / ratio_기간시작 - 1) * 100
    """
    df = pd.concat([sector_close, spy_close], axis=1).dropna()
    if df.empty:
        return pd.Series(dtype=float)
    df = df.tail(min(n, len(df)))
    if len(df) < 2:
        return pd.Series(dtype=float)

    ratio = df.iloc[:, 0] / df.iloc[:, 1]
    base = ratio.iloc[0]
    return (ratio / base - 1) * 100.0


def annualized_volatility_pct(close: pd.Series, window: int = 21) -> float:
    """최근 window일 일일수익률 표준편차를 연환산(%)으로 계산한다."""
    s = close.dropna()
    if len(s) < 2:
        return np.nan

    r = s.pct_change().dropna()
    if r.empty:
        return np.nan

    r = r.tail(min(window, len(r)))
    vol = r.std(ddof=0) * np.sqrt(252) * 100.0
    return float(vol)


def flow_ratio(volume: pd.Series, short: int = 5, long: int = 20) -> float:
    """자금 흐름 지표: 최근 short일 평균 거래량 / 최근 long일 평균 거래량."""
    v = volume.dropna()
    if v.empty:
        return np.nan

    v_short = v.tail(min(short, len(v))).mean()
    v_long = v.tail(min(long, len(v))).mean()
    if v_long == 0 or np.isnan(v_long):
        return np.nan
    return float(v_short / v_long)


def compute_sector_table_metrics(close_df: pd.DataFrame, vol_df: pd.DataFrame, sectors: list[str]) -> pd.DataFrame:
    """섹터 순위 테이블에 필요한 지표들을 계산해 DataFrame으로 반환한다."""
    records = []
    spy = close_df[BENCHMARK]

    for t in sectors:
        c = close_df[t]
        v = vol_df[t] if t in vol_df.columns else pd.Series(dtype=float)

        r_1w = period_return_pct(c, PERIOD_OPTIONS["1주"])
        r_1m = period_return_pct(c, PERIOD_OPTIONS["1개월"])
        r_3m = period_return_pct(c, PERIOD_OPTIONS["3개월"])

        rs_3m_series = normalized_relative_strength_pct(c, spy, PERIOD_OPTIONS["3개월"])
        rs_3m = rs_3m_series.iloc[-1] if not rs_3m_series.empty else np.nan

        vol_21 = annualized_volatility_pct(c, 21)

        records.append(
            {
                "섹터": SECTOR_ETFS.get(t, t),
                "티커": t,
                "1주 수익률(%)": r_1w,
                "1개월 수익률(%)": r_1m,
                "3개월 수익률(%)": r_3m,
                "상대강도(%)": rs_3m,
                "변동성(%)": vol_21,
                "자금흐름(5/20)": flow_ratio(v, 5, 20),
            }
        )

    return pd.DataFrame(records)


def format_return_with_arrows(x: float) -> str:
    """수익률 값을 'x% + (빨간/파란 표식 + ▲/▼)' 형태로 포맷한다."""
    if pd.isna(x):
        return "-"
    if x >= 0:
        return f"{x:.1f}% 🔴▲"
    return f"{x:.1f}% 🔵▼"


# =========================
# 차트 생성 함수
# =========================
def make_return_comparison_chart(close_df: pd.DataFrame, sectors: list[str], period_days: int) -> go.Figure:
    """기능1: 섹터별 정규화 누적 수익률 비교 라인 차트를 생성한다."""
    fig = go.Figure()

    # 섹터
    for t in sectors:
        s = normalized_cum_return_pct(close_df[t], period_days)
        if s.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=s.index,
                y=s.values,
                mode="lines",
                name=SECTOR_ETFS.get(t, t),
            )
        )

    # SPY 점선
    spy_s = normalized_cum_return_pct(close_df[BENCHMARK], period_days)
    if not spy_s.empty:
        fig.add_trace(
            go.Scatter(
                x=spy_s.index,
                y=spy_s.values,
                mode="lines",
                name="벤치마크 (SPY)",
                line=dict(dash="dash"),
            )
        )

    fig.update_layout(height=500, yaxis_title="수익률 (%)", **common_layout)
    return fig


def make_return_heatmap(close_df: pd.DataFrame, sectors: list[str]) -> go.Figure:
    """기능2: 기간별 섹터 수익률 히트맵을 생성한다."""
    rows = []
    for t in sectors:
        row = {"섹터": format_sector_label(t)}
        for p_label, days in PERIOD_OPTIONS.items():
            row[p_label] = period_return_pct(close_df[t], days)
        rows.append(row)

    hm_df = pd.DataFrame(rows).set_index("섹터")

    # 1개월 수익률 기준 내림차순 정렬
    if "1개월" in hm_df.columns:
        hm_df = hm_df.sort_values("1개월", ascending=False)

    z = hm_df.values.astype(float)
    text = np.vectorize(lambda v: "-" if np.isnan(v) else f"{v:.1f}%")(z)

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(hm_df.columns),
            y=list(hm_df.index),
            colorscale="RdBu_r",
            zmid=0,
            text=text,
            texttemplate="%{text}",
            hovertemplate="섹터: %{y}<br>기간: %{x}<br>수익률: %{z:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(height=500, xaxis_title="", yaxis_title="", **common_layout)
    return fig


def make_relative_strength_chart(close_df: pd.DataFrame, sectors: list[str], period_days: int) -> go.Figure:
    """기능3: 상대강도(섹터/벤치마크) 변화율 라인 차트를 생성한다."""
    fig = go.Figure()
    spy = close_df[BENCHMARK]

    for t in sectors:
        rs = normalized_relative_strength_pct(close_df[t], spy, period_days)
        if rs.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=rs.index,
                y=rs.values,
                mode="lines",
                name=SECTOR_ETFS.get(t, t),
            )
        )

    fig.add_hline(y=0, line_dash="dash", line_width=1)
    fig.update_layout(height=500, yaxis_title="상대강도 변화율 (%)", **common_layout)
    return fig


def make_flow_chart(volume_df: pd.DataFrame, sectors: list[str]) -> go.Figure:
    """기능4: 거래량 기반 자금 흐름(5일/20일) 수평 막대 차트를 생성한다."""
    items = []
    for t in sectors:
        ratio = flow_ratio(volume_df[t], 5, 20) if t in volume_df.columns else np.nan
        items.append((format_sector_label(t), ratio))

    flow_df = pd.DataFrame(items, columns=["섹터", "지표"]).dropna()
    flow_df = flow_df.sort_values("지표", ascending=False)

    colors = ["green" if v > 1 else "red" for v in flow_df["지표"].values]

    fig = go.Figure(
        data=go.Bar(
            x=flow_df["지표"],
            y=flow_df["섹터"],
            orientation="h",
            marker=dict(color=colors),
            hovertemplate="섹터: %{y}<br>5일/20일: %{x:.2f}<extra></extra>",
        )
    )

    fig.add_vline(x=1.0, line_dash="dash", line_width=1)
    fig.update_layout(height=450, xaxis_title="최근 5일 평균 거래량 / 20일 평균 거래량", yaxis_title="", **common_layout)
    fig.update_yaxes(autorange="reversed")  # 높은 값이 위로
    return fig


# =========================
# 메인 앱
# =========================
def main() -> None:
    """Streamlit 앱 엔트리포인트."""
    st.set_page_config(page_title="S&P500 섹터 로테이션", page_icon="🔄", layout="wide")

    # 사이드바
    st.sidebar.title("🔄 S&P500 섹터 로테이션 분석")
    period_label = st.sidebar.radio("📊 분석 기간", list(PERIOD_OPTIONS.keys()), index=2)  # 기본 3개월
    selected_sectors = st.sidebar.multiselect(
        "🔍 섹터 선택",
        list(SECTOR_ETFS.keys()),
        default=list(SECTOR_ETFS.keys()),
        format_func=lambda x: f"{SECTOR_ETFS[x]} ({x})",
    )

    st.sidebar.caption(
        "데이터 출처: Yahoo Finance (yfinance)\n\n"
        "면책 조항: 본 대시보드는 교육/정보 제공 목적이며, 투자 판단의 근거로 사용될 수 없습니다."
    )

    if len(selected_sectors) == 0:
        st.warning("최소 1개 섹터를 선택하세요.")
        st.stop()

    tickers = _unique_keep_order(selected_sectors + [BENCHMARK])

    # 데이터 로드 (에러 핸들링)
    try:
        raw = load_market_data(tuple(tickers))
    except Exception:
        st.error("데이터를 불러올 수 없습니다. 잠시 후 다시 시도해주세요.")
        st.stop()

    close_df = build_field_df(raw, "Close", tickers)
    volume_df = build_field_df(raw, "Volume", tickers)

    # 벤치마크 필수 체크 + 인덱스 정렬
    if BENCHMARK not in close_df.columns or close_df[BENCHMARK].dropna().empty:
        st.error("데이터를 불러올 수 없습니다. 잠시 후 다시 시도해주세요.")
        st.stop()

    # 벤치마크 기준으로 유효 날짜 정렬
    valid_index = close_df[BENCHMARK].dropna().index
    close_df = close_df.loc[valid_index].dropna(how="all")
    volume_df = volume_df.loc[valid_index].dropna(how="all")

    # 선택 섹터 중 실제 데이터가 있는 것만 사용
    valid_sectors = [t for t in selected_sectors if t in close_df.columns and not close_df[t].dropna().empty]
    if len(valid_sectors) == 0:
        st.warning("선택한 섹터의 데이터를 찾을 수 없습니다. 다른 섹터를 선택해보세요.")
        st.stop()

    # 메인 타이틀
    st.title("🔄 S&P500 섹터 로테이션 분석 대시보드")
    st.caption("선택 기간 기준 섹터 수익률/상대강도/자금 흐름을 한눈에 비교합니다.")

    # 핵심 지표 계산 (상단 metric)
    period_days = PERIOD_OPTIONS[period_label]
    period_ret = {t: period_return_pct(close_df[t], period_days) for t in valid_sectors}
    period_rs = {
        t: (normalized_relative_strength_pct(close_df[t], close_df[BENCHMARK], period_days).iloc[-1]
            if not normalized_relative_strength_pct(close_df[t], close_df[BENCHMARK], period_days).empty
            else np.nan)
        for t in valid_sectors
    }
    vol_map = {t: annualized_volatility_pct(close_df[t], 21) for t in valid_sectors}

    # NaN 제거 후 최고/최저 선정
    ret_series = pd.Series(period_ret).dropna()
    rs_series = pd.Series(period_rs).dropna()
    vol_series = pd.Series(vol_map).dropna()

    best_ret_t = ret_series.idxmax() if not ret_series.empty else None
    worst_ret_t = ret_series.idxmin() if not ret_series.empty else None
    best_rs_t = rs_series.idxmax() if not rs_series.empty else None
    avg_vol = float(vol_series.mean()) if not vol_series.empty else np.nan

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        if best_ret_t is None:
            st.metric("🏆 최고 수익 섹터", "-", "-")
        else:
            st.metric("🏆 최고 수익 섹터", format_sector_label(best_ret_t), f"{period_ret[best_ret_t]:.1f}%")

    with c2:
        if worst_ret_t is None:
            st.metric("📉 최저 수익 섹터", "-", "-")
        else:
            st.metric("📉 최저 수익 섹터", format_sector_label(worst_ret_t), f"{period_ret[worst_ret_t]:.1f}%")

    with c3:
        if best_rs_t is None:
            st.metric("💪 최고 상대강도 섹터", "-", "-")
        else:
            st.metric("💪 최고 상대강도 섹터", format_sector_label(best_rs_t), f"{period_rs[best_rs_t]:.1f}%")

    with c4:
        if pd.isna(avg_vol):
            st.metric("📊 평균 변동성", "-", None)
        else:
            st.metric("📊 평균 변동성", f"{avg_vol:.1f}%", None)

    st.divider()

    tabs = st.tabs(["📈 수익률 비교", "🗺️ 수익률 히트맵", "💪 상대강도", "💰 자금 흐름", "🏆 섹터 순위"])

    # 탭 1: 수익률 비교
    with tabs[0]:
        st.subheader("📈 섹터별 수익률 비교")
        st.caption(f"선택 기간({period_label}) 동안의 **정규화 누적 수익률(%)**을 비교합니다. (SPY는 점선)")
        fig1 = make_return_comparison_chart(close_df, valid_sectors, period_days)
        st.plotly_chart(fig1, use_container_width=True)

    # 탭 2: 히트맵
    with tabs[1]:
        st.subheader("🗺️ 섹터 수익률 히트맵")
        st.caption("기간별 단순 수익률(%)을 한눈에 비교합니다. (빨강=양수, 파랑=음수)")
        fig2 = make_return_heatmap(close_df, valid_sectors)
        st.plotly_chart(fig2, use_container_width=True)

    # 탭 3: 상대강도
    with tabs[2]:
        st.subheader("💪 상대강도 (Relative Strength)")
        st.caption(f"섹터/벤치마크(SPY) 비율의 변화율(%)입니다. **0% 위 = 시장 대비 아웃퍼폼**")
        fig3 = make_relative_strength_chart(close_df, valid_sectors, period_days)
        st.plotly_chart(fig3, use_container_width=True)

    # 탭 4: 자금 흐름
    with tabs[3]:
        st.subheader("💰 자금 흐름 분석")
        st.caption("최근 5일 평균 거래량 / 20일 평균 거래량 비율로 자금 유입/유출을 추정합니다. (기준선=1.0)")
        fig4 = make_flow_chart(volume_df, valid_sectors)
        st.plotly_chart(fig4, use_container_width=True)

    # 탭 5: 섹터 순위
    with tabs[4]:
        st.subheader("🏆 섹터 순위 테이블")
        st.caption("정렬 기준을 선택해 섹터의 강도/리스크를 비교하세요.")

        sort_key = st.selectbox("정렬 기준", ["1개월 수익률", "3개월 수익률", "상대강도", "변동성"], index=0)

        metrics_df = compute_sector_table_metrics(close_df, volume_df, valid_sectors)

        # 정렬 컬럼 매핑
        sort_map = {
            "1개월 수익률": "1개월 수익률(%)",
            "3개월 수익률": "3개월 수익률(%)",
            "상대강도": "상대강도(%)",
            "변동성": "변동성(%)",
        }
        sort_col = sort_map[sort_key]
        ascending = True if sort_key == "변동성" else False

        metrics_df_sorted = metrics_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
        metrics_df_sorted.insert(0, "순위", range(1, len(metrics_df_sorted) + 1))

        # 수익률 컬럼 소수점 1자리로 반올림 (숫자 유지)
        for col in ["1주 수익률(%)", "1개월 수익률(%)", "3개월 수익률(%)", "상대강도(%)", "변동성(%)"]:
            metrics_df_sorted[col] = metrics_df_sorted[col].round(1)

        # 최종 컬럼 구성
        final_cols = [
            "순위",
            "섹터",
            "티커",
            "1주 수익률(%)",
            "1개월 수익률(%)",
            "3개월 수익률(%)",
            "상대강도(%)",
            "변동성(%)",
        ]

        st.dataframe(
            metrics_df_sorted[final_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "순위": st.column_config.NumberColumn("순위", format="%d"),
                "1주 수익률(%)": st.column_config.NumberColumn("1주 수익률(%)", format="%.1f%%"),
                "1개월 수익률(%)": st.column_config.NumberColumn("1개월 수익률(%)", format="%.1f%%"),
                "3개월 수익률(%)": st.column_config.NumberColumn("3개월 수익률(%)", format="%.1f%%"),
                "상대강도(%)": st.column_config.NumberColumn("상대강도(%)", format="%.1f%%"),
                "변동성(%)": st.column_config.NumberColumn("변동성(%)", format="%.1f%%"),
            },
        )

    st.caption("면책 조항: 본 대시보드는 정보 제공 목적이며, 투자 손익에 대한 책임을 지지 않습니다.")


if __name__ == "__main__":

    main()
