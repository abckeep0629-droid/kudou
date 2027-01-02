import base64
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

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


def get_required_env(names: list[str], hint: str) -> str:
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    raise RuntimeError(f"Missing required environment variable ({' / '.join(names)}). {hint}")


def is_tse_trading_day(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    if d.isoformat() in EXTRA_CLOSED_DATES:
        return False
    if d.month == 1 and d.day in (1, 2, 3):
        return False
    if jpholiday.is_holiday(d):
        return False
    return True


def should_skip_by_calendar() -> bool:
    force_run = os.environ.get("FORCE_RUN", "false").strip().lower() in ("true", "1", "yes")
    event_name = (os.environ.get("EVENT_NAME") or os.environ.get("GITHUB_EVENT_NAME") or "").strip()
    if force_run or event_name == "workflow_dispatch":
        return False

    now_jst = datetime.now(JST)
    target_date = now_jst.date() if now_jst.hour >= 16 else (now_jst.date() - timedelta(days=1))
    return not is_tse_trading_day(target_date)


def get_gspread_client() -> gspread.Client:
    raw = get_required_env(
        ["GCP_SERVICE_ACCOUNT_JSON", "GOOGLE_CREDENTIALS_JSON"],
        "Set GCP_SERVICE_ACCOUNT_JSON in GitHub Actions env/secrets.",
    )
    if not raw.startswith("{"):
        raw = base64.b64decode(raw).decode("utf-8")
    info = json.loads(raw)
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    return gspread.authorize(creds)


def is_etf_or_fund(name: str, theme: str = "", note: str = "") -> bool:
    return bool(ETF_PATTERN.search(f"{name} {theme} {note}"))


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    return str(val).strip().lower() in ("true", "1", "yes", "y", "exclude", "excluded", "除外")


def _safe_sheet_cell(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return "" if not np.isfinite(f) else round(f, 4)
    if isinstance(val, (np.integer,)):
        return int(val)
    return str(val)


def _normalize_ticker(code: str, ticker: str) -> str:
    t = (ticker or "").strip()
    c = re.sub(r"\D", "", str(code or ""))
    if t:
        return t
    return f"{c}.T" if c else ""


def prefilter_buy_candidate(
    *,
    excluded: bool,
    is_etf: bool,
    price: float | None,
    turnover_oku: float | None,
    vol_ratio: float | None,
    high20d_ratio: float | None,
    ret1m: float | None,
    above_ma75: bool | None,
    ma75_slope: float | None,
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
    max_breakout_ext: float = 0.15,
    min_break_vol_ratio: float = 1.1,
    stop_buffer: float = 0.02,
) -> tuple[str, float | None, float | None]:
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
        return "",
