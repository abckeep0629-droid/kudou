import base64
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import gspread
import jpholiday
import numpy as np
import pandas as pd
import yfinance as yf
from google.oauth2.service_account import Credentials
from gspread.utils import rowcol_to_a1

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]
JST = timezone(timedelta(hours=9))

# 必要に応じて東証の臨時休場日・年末年始を追加（YYYY-MM-DD）
EXTRA_CLOSED_DATES = {
    "2026-12-31",
    "2027-01-01",
}

ETF_PATTERN = re.compile(
    r"(ETF|ETN|REIT|上場投信|上場インデックス|連動型|投資法人|TOPIX-17|日経平均高配当株)",
    re.IGNORECASE,
)

TECH_HEADERS = [
    "コード", "ティッカー", "銘柄名", "基準日", "終値", "前日比(%)", "出来高倍率(20d)",
    "MA5", "MA25", "MA75", "MAクロス判定", "BB中線(20)", "BB+2σ", "BB-2σ",
    "BB+3σ", "BB-3σ", "BB状態", "RSI(14)", "RSI状態", "MACD", "Signal(9)",
    "Hist", "MACD判定", "複合BUY数", "複合SELL数", "更新日時",
    "前処理判定", "除外理由", "買いシグナル有効",
    "チャートパターン", "ネックライン", "損切り目安(L2-2%)",
]
TECH_COL_COUNT = len(TECH_HEADERS)

DIGEST_HEADERS = [
    "コード", "銘柄名", "終値", "前日比(%)", "出来高倍率(20d)",
    "MAクロス判定", "BB状態", "RSI(14)", "MACD判定",
    "チャートパターン", "ネックライン", "損切り目安(L2-2%)",
    "複合BUY数", "複合SELL数", "前処理判定", "買いシグナル有効",
]


@dataclass
class FilterResult:
    passed: bool
    severity: str  # "OK" | "WARN" | "BLOCK"
    reasons: list[str]


def is_tse_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.isoformat() in EXTRA_CLOSED_DATES:
        return False
    if d.month == 1 and d.day in (2, 3):
        return False
    if jpholiday.is_holiday(d):
        return False
    return True


def should_skip_by_calendar() -> bool:
    force_run = os.environ.get("FORCE_RUN", "false").lower() == "true"
    event_name = os.environ.get("EVENT_NAME", "")
    if event_name == "workflow_dispatch" and force_run:
        return False

    now_jst = datetime.now(JST)
    target_date = now_jst.date() if now_jst.hour >= 16 else (now_jst.date() - timedelta(days=1))
    return not is_tse_trading_day(target_date)


def get_gspread_client() -> gspread.Client:
    raw = os.environ["GCP_SERVICE_ACCOUNT_JSON"].strip()
    if not raw.startswith("{"):
        raw = base64.b64decode(raw).decode("utf-8")
    info = json.loads(raw)
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    return gspread.authorize(creds)


def is_etf_or_fund(name: str, theme: str = "", note: str = "") -> bool:
    return bool(ETF_PATTERN.search(f"{name} {theme} {note}"))


def _to_float(val):
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        return float(val) if np.isfinite(val) else None
    try:
        v = float(str(val).replace(",", "").replace("%", "").strip())
        return v if np.isfinite(v) else None
    except ValueError:
        return None


def prefilter_buy_candidate(
    *,
    excluded: bool,
    is_etf: bool,
    price,
    turnover_oku,
    vol_ratio,
    high20d_ratio,
    ret1m,
    above_ma75,
    ma75_slope,
    min_turnover_oku: float = 10.0,
    min_vol_ratio: float = 0.8,
    min_high20d_ratio: float = -0.15,
    min_ret1m: float = -0.12,
) -> FilterResult:
    reasons: list[str] = []

    if excluded:
        reasons.append("EXCLUDED_FLAG")
    if is_etf:
        reasons.append("ETF_REIT")
    if price is None or price <= 0:
        reasons.append("INVALID_PRICE")

    if turnover_oku is not None and turnover_oku < min_turnover_oku:
        reasons.append("LOW_TURNOVER")
    if vol_ratio is not None and vol_ratio < min_vol_ratio:
        reasons.append("LOW_VOLUME_RATIO")

    if high20d_ratio is not None and high20d_ratio < min_high20d_ratio:
        reasons.append("DEEP_DRAWDOWN_20D")
    if ret1m is not None and ret1m < min_ret1m:
        reasons.append("DOWNTREND_1M")
    if above_ma75 is False and (ma75_slope is None or ma75_slope <= 0):
        reasons.append("BELOW_FALLING_MA75")

    hard_blocks = {"EXCLUDED_FLAG", "ETF_REIT", "INVALID_PRICE", "LOW_TURNOVER"}
    if any(r in hard_blocks for r in reasons):
        return FilterResult(False, "BLOCK", reasons)
    if reasons:
        return FilterResult(False, "WARN", reasons)
    return FilterResult(True, "OK", [])


def detect_double_bottom(
    df: pd.DataFrame,
    vol_ratio: float | None,
    lookback: int = 60,
    min_gap: int = 5,
    max_bottom_diff: float = 0.06,
    min_depth: float = 0.05,
    max_breakout_ext: float = 0.08,
    min_break_vol_ratio: float = 1.1,
    stop_buffer: float = 0.02,
) -> tuple[str, float | None, float | None]:
    """
    直近 lookback 営業日からダブルボトム（W底）の形成・ネックライン抜けを検出する。
    戻り値: (状態文字列, ネックライン価格, 損切り目安価格)
      状態文字列: "W底抜け" | "W底形成" | ""
    """
    if len(df) < 25:
        return "", None, None

    sub = df.tail(lookback).copy()
    lows = sub["Low"].astype(float).values
    highs = sub["High"].astype(float).values
    closes = sub["Close"].astype(float).values
    n = len(sub)
    last_close = float(closes[-1])

    l1_end = max(min_gap + 1, n - 15)
    l1_idx = int(np.argmin(lows[:l1_end]))
    l1 = float(lows[l1_idx])

    l2_start = l1_idx + min_gap
    if l2_start >= n - 1:
        return "", None, None

    l2_rel = int(np.argmin(lows[l2_start:]))
    l2_idx = l2_start + l2_rel
    l2 = float(lows[l2_idx])

    if l1 <= 0 or l2 <= 0:
        return "", None, None

    if abs(l1 - l2) / min(l1, l2) > max_bottom_diff:
        return "", None, None

    if l2_idx - l1_idx < 3:
        return "", None, None
    neckline = float(np.max(highs[l1_idx + 1 : l2_idx]))
    if neckline <= 0:
        return "", None, None

    depth = (neckline - max(l1, l2)) / neckline
    if depth < min_depth:
        return "", None, None

    stop_loss = round(l2 * (1.0 - stop_buffer), 2)

    if last_close >= neckline and last_close <= neckline * (1.0 + max_breakout_ext):
        if vol_ratio is None or vol_ratio >= min_break_vol_ratio:
            return "W底抜け", round(neckline, 2), stop_loss
        return "W底形成", round(neckline, 2), stop_loss

    if last_close >= neckline * 0.97 and last_close < neckline:
        return "W底形成", round(neckline, 2), stop_loss

    return "", round(neckline, 2), stop_loss


def fetch_history(ticker: str, retries: int = 2) -> pd.DataFrame:
    for attempt in range(retries + 1):
        try:
            df = yf.Ticker(ticker).history(period="6mo", interval="1d", auto_adjust=False)
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"])
                if len(df) >= 26:
                    return df

            df2 = yf.download(
                ticker,
                period="6mo",
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            if df2 is not None and not df2.empty:
                if isinstance(df2.columns, pd.MultiIndex):
                    df2.columns = df2.columns.get_level_values(0)
                df2 = df2.dropna(subset=["Close"])
                if len(df2) >= 26:
                    return df2
        except Exception as e:
            print(f"[WARN] {ticker} history error (try {attempt + 1}): {e}")
        time.sleep(1.2 * (attempt + 1))
    return pd.DataFrame()


def calc_technical_row(
    code: str,
    ticker: str,
    name: str,
    df: pd.DataFrame,
    now_str: str,
    filter_res: FilterResult,
) -> list:
    close = df["Close"].astype(float)
    vol = df["Volume"].fillna(0).astype(float)

    last_date = df.index[-1].strftime("%Y-%m-%d")
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    chg_pct = round((last_close / prev_close - 1.0) * 100.0, 2) if prev_close else 0.0

    vol_ma20 = vol.rolling(20).mean().iloc[-1]
    vol_ratio_num = float(vol.iloc[-1] / vol_ma20) if vol_ma20 and vol_ma20 > 0 else None
    vol_ratio = round(vol_ratio_num, 2) if vol_ratio_num is not None else ""

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma25 = float(close.rolling(25).mean().iloc[-1])
    ma75 = float(close.rolling(75).mean().iloc[-1]) if len(close) >= 75 else np.nan

    ma5_prev = float(close.rolling(5).mean().iloc[-2])
    ma25_prev = float(close.rolling(25).mean().iloc[-2])
    if ma5_prev <= ma25_prev and ma5 > ma25:
        ma_cross = "GC(5/25)"
    elif ma5_prev >= ma25_prev and ma5 < ma25:
        ma_cross = "DC(5/25)"
    else:
        ma_cross = "上向き" if ma5 > ma25 else "下向き"

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    mid = float(bb_mid.iloc[-1])
    std = float(bb_std.iloc[-1]) if pd.notna(bb_std.iloc[-1]) else 0.0
    bb_p2, bb_m2 = mid + 2 * std, mid - 2 * std
    bb_p3, bb_m3 = mid + 3 * std, mid - 3 * std

    if last_close >= bb_p2 and std > 0:
        bb_state = "+2σ超"
    elif last_close <= bb_m2 and std > 0:
        bb_state = "-2σ割れ"
    else:
        bb_state = "レンジ内"

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])
    if np.isnan(rsi):
        rsi = 50.0
    rsi_state = "買われすぎ" if rsi >= 70 else ("売られすぎ" if rsi <= 30 else "中立")

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_s = ema12 - ema26
    sig_s = macd_s.ewm(span=9, adjust=False).mean()
    hist_s = macd_s - sig_s

    macd_val = float(macd_s.iloc[-1])
    sig_val = float(sig_s.iloc[-1])
    hist_val = float(hist_s.iloc[-1])
    hist_prev = float(hist_s.iloc[-2]) if len(hist_s) >= 2 else hist_val

    if hist_prev <= 0 and hist_val > 0:
        macd_state = "MACD GC"
    elif hist_prev >= 0 and hist_val < 0:
        macd_state = "MACD DC"
    else:
        macd_state = "強気" if hist_val > 0 else "弱気"

    pattern_state, neckline_val, stop_loss_val = detect_double_bottom(
        df,
        vol_ratio=vol_ratio_num,
    )
    if pattern_state == "W底抜け" and (ma_cross == "GC(5/25)" or macd_state == "MACD GC"):
        pattern_state = "W底強抜け"

    raw_buy
