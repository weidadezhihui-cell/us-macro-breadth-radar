#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
德鲁肯米勒宏观广度与顺周期先导雷达 - 每日数据更新脚本
File: scripts/update_macro_radar.py
Dependencies: pip install -r requirements.txt
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

import pandas as pd
import requests
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("MacroBreadthRadar")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "macro_data.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

FRED_API_KEY = os.environ.get("FRED_API_KEY", "f1946064340aaab5cd2540cfa398d11e").strip()
FRED_JSON_URL = (
    "https://api.stlouisfed.org/fred/series/observations"
    f"?series_id=BAMLH0A0HYM2&api_key={FRED_API_KEY}&file_type=json&sort_order=desc&limit=200"
)
FRED_JSON_TIMEOUT_SEC = 15
FRED_JSON_MAX_ATTEMPTS = 2
FRED_HY_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAMLH0A0HYM2"
FRED_HY_TXT_URL = "https://fred.stlouisfed.org/data/BAMLH0A0HYM2.txt"
FRED_FALLBACK_TIMEOUT_SEC = 8
FRED_FALLBACK_MAX_ATTEMPTS = 1

# 数据源标识会写入 macro_data.json 并由前端显著展示，确保代理估算值永远不会被误认为官方真实利差
CREDIT_SOURCE_OFFICIAL = "FRED官方"
CREDIT_SOURCE_PROXY = "HYG/IEF代理估算"

# 若维基百科成分股表限流时，启用覆盖标普 11 大行业的 100 只核心代表股计算腾落线
FALLBACK_SP100_BASKET = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "LLY", "AVGO", "JPM",
    "TSLA", "UNH", "XOM", "V", "MA", "PG", "COST", "JNJ", "HD", "MRK",
    "ABBV", "CVX", "CRM", "BAC", "NFLX", "WMT", "AMD", "PEP", "KO", "TMO",
    "LIN", "ORCL", "ACN", "MCD", "CSCO", "WFC", "ABT", "PM", "GE", "IBM",
    "CAT", "ISRG", "TXN", "VZ", "INTU", "AMGN", "QCOM", "DIS", "NOW", "GS",
    "NEE", "DHR", "SPGI", "PFE", "UNP", "RTX", "HON", "LOW", "UBER", "ETN",
    "BKNG", "AMAT", "T", "COP", "PGR", "AXP", "SYK", "ELV", "BLK", "TJX",
    "C", "VRTX", "LMT", "BSX", "NKE", "REGN", "SCHW", "PLD", "MMC", "MDT",
    "CB", "ADP", "BMY", "ADI", "GILD", "DE", "SBUX", "AMT", "LRCX", "CI",
    "SLB", "MU", "FI", "SO", "DUK", "SHW", "ITW", "EOG", "CSX", "FDX",
]


class BreadthResult(NamedTuple):
    ad_cum: pd.Series
    pct_above_50d: float
    rsp_spy_ratio: pd.Series
    spy_close: pd.Series
    constituent_count: int


def range_drawdown_pct(series: pd.Series) -> float:
    """以区间高低差为分母衡量当前值距区间高点的回撤：0 = 正处区间高点，-100 = 已跌至区间低点。

    累计腾落线是围绕零轴摆动的净涨家数累加值，可以为负，因此不存在有意义的“百分比涨跌幅”；
    改用高低区间占比作为标尺，才能让回撤幅度在不同时间段之间可比。
    """
    span = float(series.max()) - float(series.min())
    if span <= 0:
        return 0.0
    return (float(series.iloc[-1]) - float(series.max())) / span * 100.0


def range_position_pct(series: pd.Series) -> float:
    """当前值在区间高低差中的分位：100 = 区间高点，0 = 区间低点"""
    span = float(series.max()) - float(series.min())
    if span <= 0:
        return 100.0
    return (float(series.iloc[-1]) - float(series.min())) / span * 100.0


def to_naive_daily_index(index: pd.Index) -> pd.DatetimeIndex:
    """统一日期索引为无时区的自然日（yfinance 不同版本返回的索引时区属性不一致）"""
    idx = pd.to_datetime(index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def get_sp500_tickers() -> List[str]:
    """获取标普500成分股列表（失败则无缝回退至100只全行业代表篮子）"""
    try:
        resp = requests.get(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers=HEADERS,
            timeout=10,
        )
        if resp.status_code == 200:
            tables = pd.read_html(io.StringIO(resp.text))
            syms = tables[0]["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
            if len(syms) >= 450:
                logger.info("成功获取 %d 只标普 500 成分股用于计算真实腾落线", len(syms))
                return syms
    except Exception as exc:
        logger.warning("拉取维基百科成分股列表失败，启用内置百股全行业代表篮子: %s", exc)
    return FALLBACK_SP100_BASKET


def compute_ad_line_and_breadth() -> BreadthResult:
    """批量下载成分股近 8 个月收盘价，计算累计腾落线 (A-D Line) 与站上 50 日均线比例"""
    tickers = get_sp500_tickers()
    raw = yf.download(tickers + ["SPY", "RSP"], period="8mo", auto_adjust=True, progress=False, threads=True)
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    closes.index = to_naive_daily_index(closes.index)
    closes = closes.dropna(how="all")

    spy_close = closes["SPY"].dropna()
    rsp_close = closes["RSP"].dropna()
    comp_cols = [c for c in closes.columns if c not in ("SPY", "RSP")]
    comp_df = closes[comp_cols].ffill()

    daily_diff = comp_df.diff()
    advancers = (daily_diff > 0).sum(axis=1)
    decliners = (daily_diff < 0).sum(axis=1)
    net_adv = (advancers - decliners).iloc[1:]
    ad_cum = net_adv.cumsum()

    # 计算最新交易日站上 50 日均线的成分股百分比
    ma50 = comp_df.rolling(50).mean()
    valid_latest = comp_df.iloc[-1].dropna().index
    above_50 = (comp_df.loc[comp_df.index[-1], valid_latest] > ma50.loc[ma50.index[-1], valid_latest]).mean() * 100.0

    rsp_spy_ratio = (rsp_close / spy_close).dropna()
    return BreadthResult(
        ad_cum=ad_cum,
        pct_above_50d=float(round(above_50, 1)),
        rsp_spy_ratio=rsp_spy_ratio,
        spy_close=spy_close,
        constituent_count=len(comp_cols),
    )


def _redact_url(url: str) -> str:
    """日志里抹掉 api_key，避免密钥出现在 GitHub Actions 输出中"""
    return re.sub(r"(api_key=)[^&]+", r"\1***", url)


def _fetch_text_with_retries(url: str, timeout: int, max_attempts: int) -> Optional[str]:
    """带浏览器 UA 的 GET；全部尝试失败才返回 None"""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:
            logger.warning(
                "请求 %s 第 %d/%d 次失败: %s", _redact_url(url), attempt, max_attempts, exc
            )
            if attempt < max_attempts:
                time.sleep(2 ** (attempt - 1) * 2)
    return None


def _parse_fred_json(text: str) -> Optional[pd.Series]:
    """解析 FRED observations JSON：跳过 "." 占位，按日期升序"""
    try:
        observations = json.loads(text)["observations"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    rows = []
    for obs in observations:
        raw = str(obs.get("value", "")).strip()
        if raw in ("", "."):
            continue
        try:
            rows.append((pd.Timestamp(obs["date"]), float(raw)))
        except (KeyError, TypeError, ValueError):
            continue
    if not rows:
        return None
    series = pd.Series(dict(rows)).sort_index()
    series.index = series.index.normalize()
    return series


def _parse_fred_csv(text: str) -> Optional[pd.Series]:
    """解析 fredgraph.csv（首列日期 + 次列数值；被反爬拦截时常返回 HTML，列数不足即判定无效）"""
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return None
    if df.shape[1] < 2:
        return None
    df = df.iloc[:, :2]
    df.columns = ["DATE", "VALUE"]
    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
    df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
    df = df.dropna().sort_values("DATE")
    if df.empty:
        return None
    return pd.Series(df["VALUE"].values, index=df["DATE"].dt.normalize())


def _parse_fred_txt(text: str) -> Optional[pd.Series]:
    """解析官方 data/BAMLH0A0HYM2.txt 的「日期 空格 数值」定宽表（节假日以 "." 占位，直接跳过）"""
    rows = []
    for line in text.splitlines():
        matched = re.match(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\S+)\s*$", line)
        if not matched:
            continue
        try:
            rows.append((pd.Timestamp(matched.group(1)), float(matched.group(2))))
        except ValueError:
            continue
    if not rows:
        return None
    series = pd.Series(dict(rows)).sort_index()
    series.index = series.index.normalize()
    return series


class CreditSpreadResult(NamedTuple):
    series: pd.Series
    source: str
    as_of_date: str


def _official_credit_result(series: pd.Series) -> CreditSpreadResult:
    return CreditSpreadResult(
        series=series.tail(160),
        source=CREDIT_SOURCE_OFFICIAL,
        as_of_date=series.index[-1].strftime("%Y-%m-%d"),
    )


def fetch_fred_hy_spread() -> CreditSpreadResult:
    """优先 FRED JSON API，其次 CSV/TXT，全部失败才降级为 HYG/IEF 代理估算"""
    if FRED_API_KEY:
        text = _fetch_text_with_retries(
            FRED_JSON_URL, timeout=FRED_JSON_TIMEOUT_SEC, max_attempts=FRED_JSON_MAX_ATTEMPTS
        )
        if text is not None:
            series = _parse_fred_json(text)
            if series is not None and len(series) >= 30:
                logger.info("成功从 FRED JSON API 获取 %d 条 BAMLH0A0HYM2 观测值", len(series))
                return _official_credit_result(series)
            logger.warning("FRED JSON API 返回内容无法解析为有效利差序列")

    official_sources = (
        ("fredgraph.csv", FRED_HY_CSV_URL, _parse_fred_csv),
        ("data/BAMLH0A0HYM2.txt", FRED_HY_TXT_URL, _parse_fred_txt),
    )
    for label, url, parser in official_sources:
        text = _fetch_text_with_retries(
            url, timeout=FRED_FALLBACK_TIMEOUT_SEC, max_attempts=FRED_FALLBACK_MAX_ATTEMPTS
        )
        if text is None:
            continue
        series = parser(text)
        if series is None or len(series) < 30:
            logger.warning("FRED 官方源 %s 返回内容无法解析为有效利差序列（疑似反爬页面）", label)
            continue
        logger.info("成功从 FRED 官方源 %s 获取 %d 条 BAMLH0A0HYM2 观测值", label, len(series))
        return _official_credit_result(series)

    logger.warning("FRED JSON/CSV/TXT 均不可用，降级为 HYG/IEF 代理估算（非真实 OAS，仅供方向参考）")
    proxy = yf.download(["HYG", "IEF"], period="8mo", auto_adjust=True, progress=False)["Close"]
    ratio = (proxy["IEF"] / proxy["HYG"]).dropna()
    norm_oas = 3.30 + (ratio - ratio.mean()) / max(ratio.std(), 1e-6) * 0.45
    norm_oas.index = to_naive_daily_index(norm_oas.index)
    norm_oas = norm_oas.round(2)
    return CreditSpreadResult(
        series=norm_oas,
        source=CREDIT_SOURCE_PROXY,
        as_of_date=norm_oas.index[-1].strftime("%Y-%m-%d"),
    )


def analyze_single_etf(ticker: str, vol_proxy_ticker: str | None = None) -> Dict[str, float]:
    """计算单个先导标的：最新价、距过去 6 个月(126日)前高距离、20日成交量比值、20日涨跌幅"""
    tk = yf.Ticker(ticker)
    hist = tk.history(period="8mo", auto_adjust=True)
    hist.index = to_naive_daily_index(hist.index)
    hist = hist.dropna(subset=["Close"])

    close_s = hist["Close"]
    vol_s = hist["Volume"]

    # 期铜连续合约 HG=F 换月时成交量偶有失真，允许使用铜 ETF (CPER) 辅助计算真实资金量比
    if vol_proxy_ticker:
        v_hist = yf.Ticker(vol_proxy_ticker).history(period="3mo", auto_adjust=True)
        if not v_hist.empty and v_hist["Volume"].tail(20).mean() > 0:
            vol_s = v_hist["Volume"]

    latest_close = float(close_s.iloc[-1])
    # 取不含今日的过去 126 个交易日最高收盘价作为“6个月前高”基准
    prior_window = close_s.iloc[-127:-1] if len(close_s) > 25 else close_s.iloc[:-1]
    prior_6m_high = float(prior_window.max())
    pct_to_high = ((latest_close - prior_6m_high) / max(prior_6m_high, 1e-6)) * 100.0

    avg_vol_20d = float(vol_s.iloc[-21:-1].mean()) if len(vol_s) >= 22 else float(vol_s.mean())
    vol_ratio = float(vol_s.iloc[-1]) / max(avg_vol_20d, 1.0)

    close_20d_ago = float(close_s.iloc[-21]) if len(close_s) >= 21 else float(close_s.iloc[0])
    chg_20d = ((latest_close - close_20d_ago) / max(close_20d_ago, 1e-6)) * 100.0

    return {
        "close": round(latest_close, 2),
        "pct_to_6m_high": round(pct_to_high, 2),
        "vol_ratio_20d": round(vol_ratio, 2),
        "chg_20d_pct": round(chg_20d, 2),
    }


def main() -> None:
    logger.info("开始更新《美股宏观广度与顺周期先导雷达》...")
    breadth = compute_ad_line_and_breadth()
    ad_cum, pct_above_50d = breadth.ad_cum, breadth.pct_above_50d
    rsp_spy_ratio, spy_close = breadth.rsp_spy_ratio, breadth.spy_close
    credit = fetch_fred_hy_spread()
    oas_series = credit.series

    # 对齐过去约 6 个月 (126 个交易日)：SPY 归一化至 100 便于读取涨跌幅，
    # 腾落线保留“累计净涨家数”原始单位，由前端右侧独立 Y 轴绘制
    common_idx = spy_close.tail(126).index.intersection(ad_cum.index)
    spy_sub = spy_close.loc[common_idx]
    ad_sub = ad_cum.loc[common_idx]

    spy_norm = (spy_sub / float(spy_sub.iloc[0])) * 100.0

    # 腾落线统一以“6个月高低区间占比”为标尺（0 = 区间高点，-100 = 区间低点）
    ad_6m_drawdown = range_drawdown_pct(ad_sub)
    ad_6m_position = range_position_pct(ad_sub)
    ad_6m_span = float(ad_sub.max()) - float(ad_sub.min())

    # 判定顶背离：SPY 距近 60 日高点不足 2.5%，而腾落线已从其 60 日高点回落超过该区间高低差的 25%
    spy_60d_high = float(spy_sub.tail(60).max())
    spy_dist_60d = (float(spy_sub.iloc[-1]) - spy_60d_high) / spy_60d_high * 100.0
    ad_dist_60d = range_drawdown_pct(ad_sub.tail(60))
    is_top_divergence = bool(spy_dist_60d >= -2.5 and ad_dist_60d <= -25.0)

    # 20 日变动同样以区间高低差为分母，避免对可正可负的累计值计算无意义的百分比
    ad_20d_ago = float(ad_sub.iloc[-21]) if len(ad_sub) >= 21 else float(ad_sub.iloc[0])
    ad_chg_20d = ((float(ad_sub.iloc[-1]) - ad_20d_ago) / ad_6m_span * 100.0) if ad_6m_span > 0 else 0.0

    # 指数自身的 20 日涨跌幅：供前端区分“无顶背离”究竟是广度健康，还是指数与广度同步走弱
    spy_20d_ago = float(spy_sub.iloc[-21]) if len(spy_sub) >= 21 else float(spy_sub.iloc[0])
    spy_20d_chg = ((float(spy_sub.iloc[-1]) - spy_20d_ago) / spy_20d_ago) * 100.0

    rsp_20d_chg = ((float(rsp_spy_ratio.iloc[-1]) - float(rsp_spy_ratio.iloc[-21])) / float(rsp_spy_ratio.iloc[-21])) * 100.0

    # 信用利差统计
    latest_oas = round(float(oas_series.iloc[-1]), 2)
    oas_20d_ago = float(oas_series.iloc[-21]) if len(oas_series) >= 21 else float(oas_series.iloc[0])
    chg_20d_bps = int(round((latest_oas - oas_20d_ago) * 100))
    oas_chg_20d_pct = ((latest_oas - oas_20d_ago) / max(oas_20d_ago, 1e-6)) * 100.0

    # 四大顺周期与跨资产先导标的
    itb = analyze_single_etf("ITB")
    xrt = analyze_single_etf("XRT")
    iyt = analyze_single_etf("IYT")
    copper = analyze_single_etf("HG=F", vol_proxy_ticker="CPER")

    # 抽样约 18 个节点供前端折线图清爽渲染
    step = max(1, len(common_idx) // 18)
    sampled_idx = list(common_idx[::step])
    if common_idx[-1] not in sampled_idx:
        sampled_idx.append(common_idx[-1])

    oas_tail = oas_series.tail(126)
    oas_step = max(1, len(oas_tail) // 18)
    oas_idx = list(oas_tail.index[::oas_step])
    if oas_tail.index[-1] not in oas_idx:
        oas_idx.append(oas_tail.index[-1])

    trading_date = common_idx[-1].strftime("%Y-%m-%d")

    payload = {
        "date": f"{trading_date}（美股盘后自动同步）",
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "breadth_summary": {
            "is_top_divergence": is_top_divergence,
            "pct_above_50d": pct_above_50d,
            "spy_20d_chg_pct": round(spy_20d_chg, 2),
            "rsp_spy_20d_chg_pct": round(rsp_20d_chg, 2),
            "constituent_count": breadth.constituent_count,
            "ad_6m_drawdown_pct_of_range": round(ad_6m_drawdown, 1),
            "ad_6m_range_position_pct": round(ad_6m_position, 1),
            "dates": [d.strftime("%m-%d") for d in sampled_idx],
            "spy_norm": [round(float(spy_norm.loc[d]), 2) for d in sampled_idx],
            "ad_raw": [int(round(float(ad_sub.loc[d]))) for d in sampled_idx],
        },
        "credit_summary": {
            "latest_oas": latest_oas,
            "chg_20d_bps": chg_20d_bps,
            "credit_source": credit.source,
            "credit_as_of_date": credit.as_of_date,
            "dates": [d.strftime("%m-%d") for d in oas_idx],
            "oas_series": [round(float(oas_tail.loc[d]), 2) for d in oas_idx],
        },
        "indicators": [
            {
                "key": "ad_line",
                "name": "市场累计腾落线 (A-D Line)",
                "ticker": "S&P500 ADD",
                "close": int(round(float(ad_sub.iloc[-1]))),
                "unit": f"累计净涨家数 / {breadth.constituent_count} 只",
                "pct_to_6m_high": round(ad_6m_drawdown, 1),
                "range_position_pct": round(ad_6m_position, 1),
                "vol_ratio_20d": 1.00,
                "chg_20d_pct": round(ad_chg_20d, 1),
                "desc": "警告：指数高位而腾落线滞后顶背离" if is_top_divergence else f"当前 {pct_above_50d}% 标普成份股站上50日均线，腾落线处 6 个月区间 {ad_6m_position:.0f}% 分位",
            },
            {
                "key": "credit",
                "name": "高收益债信用利差",
                "ticker": "BAMLH0A0HYM2",
                "close": latest_oas,
                "unit": "%",
                "pct_to_6m_high": 0.0,
                "vol_ratio_20d": 1.00,
                "chg_20d_pct": round(oas_chg_20d_pct, 1),
                "credit_source": credit.source,
                "credit_as_of_date": credit.as_of_date,
                "desc": f"近20日变动 {chg_20d_bps:+d} bps（<3.0%宽松安全，>4.2%紧缩破位）· 数据源 {credit.source}，截至 {credit.as_of_date}",
            },
            {
                "key": "housing",
                "name": "美国住宅建筑商先导 ETF",
                "ticker": "ITB",
                **itb,
                "unit": "$",
                "desc": "对按揭利率与居民购房意愿最敏感的实体先导指标",
            },
            {
                "key": "retail",
                "name": "标普零售消费等权重 ETF",
                "ticker": "XRT",
                **xrt,
                "unit": "$",
                "desc": "等权重剔除巨头干扰，反映美国家庭真实刷卡消费力",
            },
            {
                "key": "transports",
                "name": "道琼斯卡车与运输 ETF",
                "ticker": "IYT",
                **iyt,
                "unit": "$",
                "desc": "商超与制造业补库存第一时间体现在卡车与铁路货运量",
            },
            {
                "key": "copper",
                "name": "铜博士期货主力 / 铜ETF",
                "ticker": "HG=F / CPER",
                **copper,
                "unit": "$/lb",
                "desc": "全球工业开工与电网建设温度计（量比锚定 CPER 真实成交）",
            },
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    logger.info(
        "成功生成 %s | 交易日: %s | 信用利差: %.2f%%（数据源 %s，截至 %s）",
        OUTPUT_PATH, trading_date, latest_oas, credit.source, credit.as_of_date,
    )


if __name__ == "__main__":
    main()
