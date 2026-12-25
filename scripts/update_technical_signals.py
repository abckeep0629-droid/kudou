import json
import os
import re
import time
from datetime import datetime, timezone, timedelta

import gspread
import numpy as np
import pandas as pd
import yfinance as yf
from google.oauth2.service_account import Credentials

SPREADSHEET_ID = os.environ["CONFIG_SPREADSHEET_ID"]
SOURCE_SHEET_NAME = "Master_Tickers"
OUTPUT_SHEET_NAME = "Technical_Signals"

OUTPUT_HEADERS = [
    "コード",
    "ティッカー",
    "銘柄名",
    "基準日",
    "終値",
    "前日比(%)",
    "出来高倍率(20d)",
    "MA5",
    "MA25",
    "MA75",
    "MAクロス判定",
    "BB中線(20)",
    "BB+2σ",
    "BB-2σ",
    "BB+3σ",
    "BB-3σ",
    "BB状態",
    "RSI(14)",
    "RSI状態",
    "MACD",
    "Signal(9)",
    "Hist",
    "MACD判定",
    "複合BUY数",
    "複合SELL数",
    "更新日時",
]

EXCLUDED_FLAGS = {"TRUE", "1", "YES", "Y", "除外"}


def normalize_code(raw: str) -> str:
    s = re.sub(r"\.T\$", "", str(raw or "").strip(), flags=re.IGNORECASE)
    return s.upper() if re.match(r"^[0-9A-Z]{4}\$", s, flags=re.IGNORECASE) else ""


def get_gspread_client() -> gspread.Client:
    sa_json = os.environ["GCP_SERVICE_ACCOUNT_JSON"]
    info = json.loads(sa_json)
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_info(info, scopes=scopes)
    return gspread.authorize(creds)


def load_unique_targets(ws: gspread.Worksheet) -> list[dict]:
    values = ws.get_all_values()
    if len(values) <= 1:
        return []

    headers = [h.strip() for h in values[0]]
    idx = {
        name: headers.index(name) if name in headers else -1
        for name in ["コード", "ティッカー", "銘柄名", "備考・特徴", "除外フラグ"]
    }

    seen = set()
    targets = []
    skipped_excluded = 0

    for row in values[1:]:
        code_raw = row[idx["コード"]] if 0 <= idx["コード"] < len(row) else ""
        code = normalize_code(code_raw)
        if not code or code in seen:
            continue

        note = str(row[idx["備考・特徴"]]) if 0 <= idx["備考・特徴"] < len(row) else ""
        excl_raw = (
            str(row[idx["除外フラグ"]]).strip().upper()
            if 0 <= idx["除外フラグ"] < len(row)
            else ""
        )
        if excl_raw in EXCLUDED_FLAGS or "除外" in note:
            skipped_excluded += 1
            continue

        seen.add(code)
        ticker_raw = (
            str(row[idx["ティッカー"]]).strip()
            if 0 <= idx["ティッカー"] < len(row)
            else ""
        )
        ticker = ticker_raw if ticker_raw else f"{code}.T"
        name = (
            str(row[idx["銘柄名"]]).strip()
            if 0 <= idx["銘柄名"] < len(row)
            else ""
        )
        targets.append({"code": code, "ticker": ticker, "name": name})

    print(f"Loaded {len(targets)} unique targets (skipped excluded/note: {skipped_excluded})")
    return targets


def wilder_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0, 100.0)
    return rsi


def compute_indicators_and_signals(ticker: str, item: dict, now_str: str) -> list:
    df = yf.download(
        ticker,
        period="9mo",
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
if df is None or df.empty or len(df) < 40:
