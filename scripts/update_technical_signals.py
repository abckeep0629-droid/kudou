import json
import os
import re
import time
from datetime import datetime, timedelta, timezone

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
    "ローソク足形状",
    "チャートパターン",
    "パターン信頼度",
    "出来高急増上昇判定",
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
        print("Master_Tickers has no data rows.")
        return []

    headers = [h.strip() for h in values[0]]
    idx = {
        name: headers.index(name) if name in headers else -1
        for name in ["コード", "ティッカー", "銘柄名", "備考・特徴", "除外フラグ"]
    }

    seen = set()
    targets = []
    skipped_excluded = 0
    skipped_dup = 0

    for row in values[1:]:
        code_raw = row[idx["コード"]] if 0 <= idx["コード"] < len(row) else ""
        code = normalize_code(code_raw)
        if not code:
            continue
        if code in seen:
            skipped_dup += 1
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

    print(
        f"Loaded {len(targets)} unique targets "
        f"(skipped dup: {skipped_dup}, excluded/note: {skipped_excluded})"
    )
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


def detect_candle_pattern(df: pd.DataFrame, vol_ratio: float) -> tuple[str, int, int]:
    """直近足（+出来高）からローソク足シグナルを判定（参考表示用）"""
    if len(df) < 20 or not all(col in df.columns for col in ["Open", "High", "Low", "Close"]):
        return "-", 0, 0

    last = df.iloc[-1]
    o = float(last["Open"])
    h = float(last["High"])
    l = float(last["Low"])
    c = float(last["Close"])
    rng = max(h - l, 1e-9)
    body = abs(c - o)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    avg_rng = float((df["High"].tail(20).astype(float) - df["Low"].tail(20).astype(float)).mean())
    is_big_bar = avg_rng > 0 and rng >= avg_rng * 1.8 and body >= rng * 0.65
    is_vol_spike = np.isfinite(vol_ratio) and vol_ratio >= 1.5

    if is_big_bar and is_vol_spike:
        if c > o:
            return "大陽線+出来高(BUY)", 1, 0
        if c < o:
            return "大陰線+出来高(SELL)", 0, 1

    if lower_wick >= body * 2.0 and lower_wick >= rng * 0.55 and upper_wick <= rng * 0.15:
        return "ピンバー/下ひげ(BUY)", 1, 0

    if upper_wick >= body * 2.0 and upper_wick >= rng * 0.55 and lower_wick <= rng * 0.15:
        return "墓石型/上ひげ(SELL)", 0, 1

    return "-", 0, 0


def detect_chart_pattern(closes: pd.Series, tol: float = 0.03) -> tuple[str, str, int, int]:
    """直近9ヶ月日足からW底/逆三尊/W天井/三尊の近似判定（参考表示用）"""
    arr = closes.to_numpy(dtype=float)
    if len(arr) < 60:
        return "-", "低", 0, 0

    order = 5
    lows, highs = [], []
    for i in range(order, len(arr) - order):
        win = arr[i - order : i + order + 1]
        if arr[i] == win.min():
            lows.append((i, arr[i]))
        if arr[i] == win.max():
            highs.append((i, arr[i]))

    last_c = arr[-1]

    if len(lows) >= 2:
        (i1, l1), (i2, l2) = lows[-2], lows[-1]
        if abs(l1 - l2) / max(l1, 1e-9) <= tol and i2 - i1 >= 10:
            neck = arr[i1:i2].max()
            if last_c > neck * (1 - 0.005):
                return "ダブルボトム突破(BUY)", "中", 1, 0

    if len(highs) >= 2:
        (i1, h1), (i2, h2) = highs[-2], highs[-1]
        if abs(h1 - h2) / max(h1, 1e-9) <= tol and i2 - i1 >= 10:
            neck = arr[i1:i2].min()
            if last_c < neck * (1 + 0.005):
                return "ダブルトップ割れ(SELL)", "中", 0, 1

    if len(lows) >= 3:
        (_, l1), (i2, l2), (_, l3) = lows[-3], lows[-2], lows[-1]
        if l2 < l1 * (1 - tol) and l2 < l3 * (1 - tol) and abs(l1 - l3) / max(l1, 1e-9) <= tol:
            neck = arr[i2:].max()
            if last_c >= neck * 0.995:
                return "逆三尊突破(BUY)", "中", 1, 0

    if len(highs) >= 3:
        (_, h1), (i2, h2), (_, h3) = highs[-3], highs[-2], highs[-1]
        if h2 > h1 * (1 + tol) and h2 > h3 * (1 + tol) and abs(h1 - h3) / max(h1, 1e-9) <= tol:
            neck = arr[i2:].min()
            if last_c <= neck * 1.005:
                return "三尊天井割れ(SELL)", "中", 0, 1

    return "-", "低", 0, 0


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
        row = [""] * len(OUTPUT_HEADERS)
        row[0], row[1], row[2] = item["code"], item["ticker"], item["name"]
        row[16] = "データ不足/未取得"
        row[23], row[24] = 0, 0
        row[25] = now_str
        row[26], row[27], row[28], row[29] = "-", "-", "低", "-"
        return row

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna(subset=["Close"]).sort_index()
    closes = df["Close"].astype(float)
    volumes = df["Volume"].fillna(0.0).astype(float)

    ma5 = closes.rolling(5).mean()
    ma25 = closes.rolling(25).mean()
    ma75 = closes.rolling(75).mean()

    bb_mid = closes.rolling(20).mean()
    bb_sd = closes.rolling(20).std(ddof=0)
    bb_up2, bb_dn2 = bb_mid + 2 * bb_sd, bb_mid - 2 * bb_sd
    bb_up3, bb_dn3 = bb_mid + 3 * bb_sd, bb_mid - 3 * bb_sd

    rsi14 = wilder_rsi(closes, 14)

    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    hist = macd - signal

    vol_avg20 = volumes.rolling(20).mean()

    last_dt = df.index[-1].strftime("%Y-%m-%d")
    close_last = float(closes.iloc[-1])
    prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else close_last
    change_pct = ((close_last - prev_close) / prev_close * 100.0) if prev_close else np.nan
    vol_ratio = (
        (float(volumes.iloc[-1]) / float(vol_avg20.iloc[-1]))
        if pd.notna(vol_avg20.iloc[-1]) and vol_avg20.iloc[-1]
        else np.nan
    )

    buy_cnt = 0
    sell_cnt = 0

    # MAクロス
    ma_cross = "-"
    if (
        len(closes) >= 2
        and pd.notna(ma5.iloc[-2])
        and pd.notna(ma25.iloc[-2])
        and pd.notna(ma5.iloc[-1])
        and pd.notna(ma25.iloc[-1])
    ):
        if ma5.iloc[-2] <= ma25.iloc[-2] and ma5.iloc[-1] > ma25.iloc[-1]:
            ma_cross = "GC(5/25)"
            buy_cnt += 1
        elif ma5.iloc[-2] >= ma25.iloc[-2] and ma5.iloc[-1] < ma25.iloc[-1]:
            ma_cross = "DC(5/25)"
            sell_cnt += 1

    # BB状態
    bb_state = "圏内"
    if pd.notna(bb_up3.iloc[-1]) and close_last >= bb_up3.iloc[-1]:
        bb_state = "+3σ到達(SELL警戒)"
        sell_cnt += 1
    elif pd.notna(bb_dn3.iloc[-1]) and close_last <= bb_dn3.iloc[-1]:
        bb_state = "-3σ到達(BUY反発)"
        buy_cnt += 1
    elif pd.notna(bb_up2.iloc[-1]) and close_last >= bb_up2.iloc[-1]:
        bb_state = "+2σ到達"
        sell_cnt += 1
    elif pd.notna(bb_dn2.iloc[-1]) and close_last <= bb_dn2.iloc[-1]:
        bb_state = "-2σ到達"
        buy_cnt += 1

    # RSI状態
    rsi_state = "中立"
    r_last = rsi14.iloc[-1]
    r_prev = rsi14.iloc[-2] if len(rsi14) >= 2 else np.nan
    if pd.notna(r_last):
        if r_last <= 30 and pd.notna(r_prev) and r_last > r_prev:
            rsi_state = "売られすぎ
