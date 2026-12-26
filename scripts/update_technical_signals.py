import base64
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
from gspread.utils import rowcol_to_a1

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]
JST = timezone(timedelta(hours=9))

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
            df = yf.Ticker(ticker).history(period="6mo", interval="1d", auto_adjust=False)
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"])
                if len(df) >= 26:
                    return df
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

    buy_cnt = int(sum([
        ma_cross == "GC(5/25)",
        bb_state == "-2σ割れ",
        rsi <= 30,
        macd_state == "MACD GC",
    ]))
    sell_cnt = int(sum([
        ma_cross == "DC(5/25)",
        bb_state == "+2σ超",
        rsi >= 70,
        macd_state == "MACD DC",
    ]))

    return [
        code, ticker, name, last_date, round(last_close, 2), chg_pct, vol_ratio,
        round(ma5, 2), round(ma25, 2), "" if np.isnan(ma75) else round(ma75, 2), ma_cross,
        round(mid, 2), round(bb_p2, 2), round(bb_m2, 2), round(bb_p3, 2), round(bb_m3, 2), bb_state,
        round(rsi, 2), rsi_state,
        round(macd_val, 3), round(sig_val, 3), round(hist_val, 3), macd_state,
        buy_cnt, sell_cnt, now_str,
    ]


def sync_all(sh: gspread.Spreadsheet) -> None:
    ws_master = sh.worksheet("Master_Tickers")
    master_rows = ws_master.get_all_values()
    if len(master_rows) <= 1:
        return

    try:
        ws_tech = sh.worksheet("Technical_Signals")
        existing_tech = ws_tech.get_all_values()
    except gspread.WorksheetNotFound:
        ws_tech = sh.add_worksheet(title="Technical_Signals", rows=200, cols=26)
        existing_tech = []

    # 既存行をティッカー（またはコード）で退避し、取得失敗時の空上書きを防ぐ
    existing_map = {}
    for r in existing_tech[1:]:
        key = (r[1] if len(r) > 1 and r[1] else (r[0] if len(r) > 0 else "")).strip()
        if key:
            existing_map[key] = r

    headers = master_rows[0]
    turnover_col = next((i for i, h in enumerate(headers, start=1) if "売買代金" in str(h)), 19)
    if turnover_col == 19 and (len(headers) < 19 or "売買代金" not in str(headers[18])):
        ws_master.update_cell(1, turnover_col, "売買代金(億円)")

    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    tech_rows = []
    turnover_updates = []
    ok_count = 0

    for r in master_rows[1:]:
        code = (r[0] if len(r) > 0 else "").strip()
        ticker = (r[1] if len(r) > 1 else "").strip()
        name = (r[2] if len(r) > 2 else "").strip()
        theme = (r[4] if len(r) > 4 else "").strip()
        note = (r[5] if len(r) > 5 else "").strip()
        excluded = str(r[6] if len(r) > 6 else "").strip().upper() == "TRUE"

        if not code or not name:
            continue

        sym = ticker or (f"{code}.T" if re.match(r"^\d{3,4}[A-Z]?$", code) else "")
        df = fetch_history(sym) if (sym and not excluded) else pd.DataFrame()

        if not df.empty:
            ok_count += 1
            tech_rows.append(calc_technical_row(code, sym, name, df, now_str))
            last_row = df.dropna(subset=["Close", "Volume"])
            last_row = last_row[last_row["Volume"] > 0]
            if not last_row.empty and not is_etf_or_fund(name, theme, note):
                turnover_oku = round((float(last_row.iloc[-1]["Close"]) * float(last_row.iloc[-1]["Volume"])) / 1e8, 2)
                turnover_updates.append([turnover_oku])
            else:
                turnover_updates.append([""])
        else:
            # 取得失敗時は既存行を保持（列ズレ防止のため A〜C は Master_Tickers 基準に補正）
            prev = existing_map.get(sym) or existing_map.get(code)
            if prev and len(prev) >= 26:
                fixed = list(prev[:26])
                fixed[0], fixed[1], fixed[2] = code, sym, name
                tech_rows.append(fixed)
            else:
                tech_rows.append([code, sym, name] + [""] * 22 + [now_str])
            prev_turnover = r[turnover_col - 1].strip() if len(r) >= turnover_col else ""
            turnover_updates.append([prev_turnover if prev_turnover else ""])

        time.sleep(0.35)

    # 1. Technical_Signals を A1 から一括上書き（列ズレ防止）
    ws_tech.clear()
    ws_tech.update(range_name="A1", values=[TECH_HEADERS] + tech_rows)

    # 2. Master_Tickers の売買代金列を更新
    if turnover_updates:
        start_cell = rowcol_to_a1(2, turnover_col)
        end_cell = rowcol_to_a1(1 + len(turnover_updates), turnover_col)
        ws_master.update(range_name=f"{start_cell}:{end_cell}", values=turnover_updates)

    print(f"[INFO] Technical_Signals 同期完了: {ok_count}/{len(tech_rows)} 銘柄を新規取得")


def main() -> None:
    spreadsheet_id = os.environ["CONFIG_SPREADSHEET_ID"].strip()
    gc = get_gspread_client()
    sh = gc.open_by_key(spreadsheet_id)
    sync_all(sh)


if __name__ == "__main__":
    main()
