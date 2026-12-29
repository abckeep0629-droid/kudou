import base64
import json
import os
import re
import time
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
]


def is_tse_trading_day(d: date) -> bool:
    if d.weekday() >= 5:  # 土・日
        return False
    if d.isoformat() in EXTRA_CLOSED_DATES:
        return False
    if d.month == 1 and d.day in (2, 3):  # 年始休場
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
    # 朝（16時前）の実行時は「前営業日」、夕方以降は「当日」を対象日として判定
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


def fetch_history(ticker: str, retries: int = 2) -> pd.DataFrame:
    for attempt in range(retries + 1):
        try:
            # 1) 通常の Ticker.history
            df = yf.Ticker(ticker).history(period="6mo", interval="1d", auto_adjust=False)
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"])
                if len(df) >= 26:
                    return df

            # 2) フォールバック: yf.download（共有IPでの空DF対策）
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


def calc_technical_row(code: str, ticker: str, name: str, df: pd.DataFrame, now_str: str) -> list:
    close = df["Close"].astype(float)
    vol = df["Volume"].fillna(0).astype(float)

    last_date = df.index[-1].strftime("%Y-%m-%d")
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    chg_pct = round((last_close / prev_close - 1.0) * 100.0, 2) if prev_close else 0.0

    vol_ma20 = vol.rolling(20).mean().iloc[-1]
    vol_ratio = round(float(vol.iloc[-1] / vol_ma20), 2) if vol_ma20 and vol_ma20 > 0 else ""

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma25 = float(close.rolling(25).mean().iloc[-1])
    ma75 = float(close.rolling(75).mean().iloc[-1]) if len(close) >= 75 else np.nan

    ma5_prev = float(close.rolling(5).mean().iloc[-2])
    ma25_prev = float(close.rolling(25).mean().iloc[-2])
    if ma5_prev <= ma25_prev and ma5 > ma25:
        ma_cross = "GC(5/25)"
    elif ma5_prev >= ma25_prev and ma5 < ma25:
        ma_cross = "DC(5/25)"
