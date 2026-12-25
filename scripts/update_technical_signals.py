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
]

EXCLUDED_FLAGS = {"TRUE", "1", "YES", "Y", "除外"}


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
    vol_ratio = (
        (float(volumes.iloc[-1]) / float(vol_avg20.iloc[-1]))
        if pd.notna(vol_avg20.iloc[-1]) and vol_avg20.iloc[-1]
        else np.nan
    )

    buy_cnt = 0
    sell_cnt = 0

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

    macd_state = "-"
    if len(macd) >= 2 and all(
        pd.notna(x) for x in [macd.iloc[-2], signal.iloc[-2], macd.iloc[-1], signal.iloc[-1]]
    ):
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
        ws.update("A1", [OUTPUT_HEADERS], value_input_option="RAW")
    return ws


def to_int_safe(val) -> int:
    try:
        if val is None or val == "":
            return 0
        return int(float(val))
    except (ValueError, TypeError):
        return 0


def deduplicate_rows_by_code(rows: list[list]) -> list[list]:
    seen_codes = set()
    unique_rows = []
    for r in rows:
        code = normalize_code(r[0] if len(r) > 0 else "")
        key = code or str(r[1] if len(r) > 1 else "").strip()
        if not key or key in seen_codes:
            continue
        seen_codes.add(key)
        unique_rows.append(r)
    return unique_rows


def main():
    jst = timezone(timedelta(hours=9))
    now_str = datetime.now(jst).strftime("%Y-%m-%d %H:%M")
    print(f"START update_technical_signals at {now_str}")

    gc = get_gspread_client()
    sh = gc.open_by_key(SPREADSHEET_ID)
    src_ws = sh.worksheet(SOURCE_SHEET_NAME)
    out_ws = get_or_create_output_ws(sh)

    targets = load_unique_targets(src_ws)
    rows = []
    err_cnt = 0
    for item in targets:
        try:
            row = compute_indicators_and_signals(item["ticker"], item, now_str)
            if str(row[16]).startswith("データ不足"):
                err_cnt += 1
            rows.append(row)
        except Exception as e:
            err_cnt += 1
            err_row = [""] * len(OUTPUT_HEADERS)
            err_row[0], err_row[1], err_row[2] = item["code"], item["ticker"], item["name"]
            err_row[16] = f"取得エラー: {str(e)[:80]}"
            err_row[23], err_row[24] = 0, 0
            err_row[-1] = now_str
            rows.append(err_row)
        time.sleep(0.25)

    rows = deduplicate_rows_by_code(rows)
    rows.sort(key=lambda r: (to_int_safe(r[23]), to_int_safe(r[24])), reverse=True)

    target_rows = max(len(rows) + 20, 200)
    if out_ws.row_count < len(rows) + 5:
        out_ws.resize(rows=target_rows, cols=len(OUTPUT_HEADERS))
    out_ws.batch_clear([f"A2:Z{max(out_ws.row_count, 2)}"])
    if rows:
        out_ws.update("A2", rows, value_input_option="RAW")
        end_row = len(rows) + 1
        out_ws.format(
            [
                f"E2:J{end_row}",
                f"L2:P{end_row}",
                f"R2:R{end_row}",
                f"T2:V{end_row}",
            ],
            {"numberFormat": {"type": "NUMBER", "pattern": "0.##"}},
        )
        out_ws.format(f"X2:Y{end_row}", {"numberFormat": {"type": "NUMBER", "pattern": "0"}})

    print(f"Updated {len(rows)} rows (short/errors: {err_cnt}) into {OUTPUT_SHEET_NAME} at {now_str}")


if __name__ == "__main__":
    main()
