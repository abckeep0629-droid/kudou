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


def normalize_code(raw: str) -> str:
    s = re.sub(r"\.T$", "", str(raw or "").strip(), flags=re.IGNORECASE)
    return s.upper() if re.match(r"^[0-9A-Z]{4}$", s, flags=re.IGNORECASE) else ""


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
    idx = {name: headers.index(name) if name in headers else -1 for name in [
        "コード", "ティッカー", "銘柄名", "備考・特徴", "除外フラグ"
    ]}

    seen = set()
    targets = []
    for row in values[1:]:
        code = normalize_code(row[idx["コード"]] if idx["コード"] >= 0 else "")
        if not code or code in seen:
            continue

        note = str(row[idx["備考・特徴"]]) if idx["備考・特徴"] >= 0 and idx["備考・特徴"] < len(row) else ""
        excl = str(row[idx["除外フラグ"]]).strip() if idx["除外フラグ"] >= 0 and idx["除外フラグ"] < len(row) else ""
        if excl or "除外" in note:
            continue

        seen.add(code)
        ticker = (
            str(row[idx["ティッカー"]]).strip()
            if idx["ティッカー"] >= 0 and idx["ティッカー"] < len(row) and str(row[idx["ティッカー"]]).strip()
            else f"{code}.T"
        )
        name = str(row[idx["銘柄名"]]).strip() if idx["銘柄名"] >= 0 and idx["銘柄名"] < len(row) else ""
        targets.append({"code": code, "ticker": ticker, "name": name})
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
        row = [""] * len(OUTPUT_HEADERS)
        row[0], row[1], row[2] = item["code"], item["ticker"], item["name"]
        row[16] = "データ不足/未取得"
        row[-1] = now_str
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
    vol_ratio = (float(volumes.iloc[-1]) / float(vol_avg20.iloc[-1])) if pd.notna(vol_avg20.iloc[-1]) and vol_avg20.iloc[-1] else np.nan

    buy_cnt = 0
    sell_cnt = 0

    # MAクロス
    ma_cross = "-"
    if len(closes) >= 2 and pd.notna(ma5.iloc[-2]) and pd.notna(ma25.iloc[-2]) and pd.notna(ma5.iloc[-1]) and pd.notna(ma25.iloc[-1]):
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
            rsi_state = "売られすぎ反転(BUY)"
            buy_cnt += 1
        elif r_last >= 70 and pd.notna(r_prev) and r_last < r_prev:
            rsi_state = "買われすぎ失速(SELL)"
            sell_cnt += 1
        elif r_last <= 30:
            rsi_state = "売られすぎ圏"
        elif r_last >= 70:
            rsi_state = "買われすぎ圏"

    # MACD判定
    macd_state = "-"
    if len(macd) >= 2 and all(pd.notna(x) for x in [macd.iloc[-2], signal.iloc[-2], macd.iloc[-1], signal.iloc[-1]]):
        if macd.iloc[-2] <= signal.iloc[-2] and macd.iloc[-1] > signal.iloc[-1]:
            macd_state = "GC(0線以下/BUY)" if macd.iloc[-1] < 0 else "GC(BUY)"
            buy_cnt += 1
        elif macd.iloc[-2] >= signal.iloc[-2] and macd.iloc[-1] < signal.iloc[-1]:
            macd_state = "DC(高値圏/SELL)" if macd.iloc[-1] > 0 else "DC(SELL)"
            sell_cnt += 1

    def r2(val):
        if val is None or pd.isna(val) or not np.isfinite(val):
            return ""
        return round(float(val), 2)

    return [
        item["code"],
        item["ticker"],
        item["name"],
        last_dt,
        r2(close_last),
        r2(change_pct),
        r2(vol_ratio),
        r2(ma5.iloc[-1]),
        r2(ma25.iloc[-1]),
        r2(ma75.iloc[-1]),
        ma_cross,
        r2(bb_mid.iloc[-1]),
        r2(bb_up2.iloc[-1]),
        r2(bb_dn2.iloc[-1]),
        r2(bb_up3.iloc[-1]),
        r2(bb_dn3.iloc[-1]),
        bb_state,
        r2(r_last),
        rsi_state,
        r2(macd.iloc[-1]),
        r2(signal.iloc[-1]),
        r2(hist.iloc[-1]),
        macd_state,
        buy_cnt,
        sell_cnt,
        now_str,
    ]


def get_or_create_output_ws(sh: gspread.Spreadsheet) -> gspread.Worksheet:
    try:
        ws = sh.worksheet(OUTPUT_SHEET_NAME)
    except gspread.WorksheetNotFound:
        ws = sh.add_worksheet(title=OUTPUT_SHEET_NAME, rows=200, cols=len(OUTPUT_HEADERS))

    current_header = ws.row_values(1)
    if current_header != OUTPUT_HEADERS:
        ws.update("A1", [OUTPUT_HEADERS])
    return ws


def main():
    jst = timezone(timedelta(hours=9))
    now_str = datetime.now(jst).strftime("%Y-%m-%d %H:%M")

    gc = get_gspread_client()
    sh = gc.open_by_key(SPREADSHEET_ID)
    src_ws = sh.worksheet(SOURCE_SHEET_NAME)
    out_ws = get_or_create_output_ws(sh)

    targets = load_unique_targets(src_ws)
    rows = []
    for item in targets:
        try:
            rows.append(compute_indicators_and_signals(item["ticker"], item, now_str))
        except Exception as e:
            err_row = [""] * len(OUTPUT_HEADERS)
            err_row[0], err_row[1], err_row[2] = item["code"], item["ticker"], item["name"]
            err_row[16] = f"取得エラー: {str(e)[:80]}"
            err_row[-1] = now_str
            rows.append(err_row)
        time.sleep(0.25)

    # 複合BUY数（降順）・複合SELL数（降順）でソート
    rows.sort(key=lambda r: (int(r[23] or 0), int(r[24] or 0)), reverse=True)

    # ヘッダー維持のまま一括置換
    if out_ws.row_count < len(rows) + 5:
        out_ws.resize(rows=len(rows) + 20, cols=len(OUTPUT_HEADERS))
    out_ws.batch_clear([f"A2:Z{max(out_ws.row_count, 2)}"])
    if rows:
        out_ws.update("A2", rows, value_input_option="USER_ENTERED")

    print(f"Updated {len(rows)} rows into {OUTPUT_SHEET_NAME} at {now_str}")


if __name__ == "__main__":
    main()
