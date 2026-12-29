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
]
TECH_COL_COUNT = len(TECH_HEADERS)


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
    min_turnover_oku: float = 10.0,  # 売買代金 10億円以上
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

    raw_buy_cnt = int(sum([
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

    buy_cnt = 0 if filter_res.severity == "BLOCK" else raw_buy_cnt
    buy_active = bool(filter_res.passed and raw_buy_cnt > 0)

    return [
        code, ticker, name, last_date, round(last_close, 2), chg_pct, vol_ratio,
        round(ma5, 2), round(ma25, 2), "" if np.isnan(ma75) else round(ma75, 2), ma_cross,
        round(mid, 2), round(bb_p2, 2), round(bb_m2, 2), round(bb_p3, 2), round(bb_m3, 2), bb_state,
        round(rsi, 2), rsi_state,
        round(macd_val, 3), round(sig_val, 3), round(hist_val, 3), macd_state,
        buy_cnt, sell_cnt, now_str,
        filter_res.severity, "|".join(filter_res.reasons), buy_active,
    ]


def get_latest_existing_date(existing_tech: list[list[str]]) -> str:
    dates = []
    for r in existing_tech[1:]:
        if len(r) > 3:
            d = r[3].strip()
            if len(d) == 10 and d[4] == "-" and d[7] == "-":
                dates.append(d)
    return max(dates) if dates else ""


def guard_before_write(
    tech_rows: list[list],
    existing_tech: list[list[str]],
    ok_count: int,
    fetched_dates: list[str],
) -> tuple[bool, str]:
    force_run = os.environ.get("FORCE_RUN", "false").lower() == "true"
    total_rows = len(tech_rows)
    if total_rows == 0:
        return False, "tech_rows が空のため書き込み中止"

    if ok_count < total_rows * 0.5 and not force_run:
        return False, f"取得成功数不足 ({ok_count}/{total_rows}) のため既存シート保護"

    prev_date = get_latest_existing_date(existing_tech)
    new_date = max(fetched_dates) if fetched_dates else ""
    if prev_date and new_date and new_date <= prev_date and not force_run:
        return False, f"基準日未更新 (既存={prev_date}, 取得={new_date}) のためスキップ"

    return True, "OK"


def sync_all(sh: gspread.Spreadsheet) -> None:
    ws_master = sh.worksheet("Master_Tickers")
    master_rows = ws_master.get_all_values()
    if len(master_rows) <= 1:
        return

    try:
        ws_tech = sh.worksheet("Technical_Signals")
        existing_tech = ws_tech.get_all_values()
    except gspread.WorksheetNotFound:
        ws_tech = sh.add_worksheet(title="Technical_Signals", rows=200, cols=TECH_COL_COUNT)
        existing_tech = []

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
    fetched_dates = []
    ok_count = 0

    for r in master_rows[1:]:
        code = (r[0] if len(r) > 0 else "").strip()
        ticker = (r[1] if len(r) > 1 else "").strip()
        name = (r[2] if len(r) > 2 else "").strip()
        theme = (r[4] if len(r) > 4 else "").strip()
        note = (r[5] if len(r) > 5 else "").strip()
        excluded = str(r[6] if len(r) > 6 else "").strip().upper() == "TRUE"
        prev_turnover = _to_float(r[turnover_col - 1] if len(r) >= turnover_col else None)

        if not code or not name:
            continue

        sym = ticker or (f"{code}.T" if re.match(r"^\d{3,4}[A-Z]?$", code) else "")
        is_etf = is_etf_or_fund(name, theme, note)
        df = fetch_history(sym) if (sym and not excluded) else pd.DataFrame()

        if not df.empty:
            ok_count += 1
            close = df["Close"].astype(float)
            vol = df["Volume"].fillna(0).astype(float)
            last_close = float(close.iloc[-1])
            last_vol = float(vol.iloc[-1])

            vol_ma20 = vol.rolling(20).mean().iloc[-1]
            vol_ratio = (last_vol / float(vol_ma20)) if vol_ma20 and vol_ma20 > 0 else None

            high20 = float(close.iloc[-20:].max())
            high20d_ratio = ((last_close - high20) / high20) if high20 > 0 else None

            base_1m = float(close.iloc[-22]) if len(close) >= 22 else float(close.iloc[0])
            ret1m = ((last_close - base_1m) / base_1m) if base_1m > 0 else None

            if len(close) >= 75:
                ma75_s = close.rolling(75).mean()
                ma75_last = float(ma75_s.iloc[-1])
                above_ma75 = last_close >= ma75_last
                ma75_prev = float(ma75_s.iloc[-6]) if len(close) >= 80 else ma75_last
                ma75_slope = ma75_last - ma75_prev
            else:
                above_ma75 = None
                ma75_slope = None

            if last_vol > 0 and not is_etf:
                turnover_oku = round((last_close * last_vol) / 1e8, 2)
                turnover_updates.append([turnover_oku])
            else:
                turnover_oku = prev_turnover
                turnover_updates.append([prev_turnover if prev_turnover is not None else ""])

            filter_res = prefilter_buy_candidate(
                excluded=excluded,
                is_etf=is_etf,
                price=last_close,
                turnover_oku=turnover_oku,
                vol_ratio=vol_ratio,
                high20d_ratio=high20d_ratio,
                ret1m=ret1m,
                above_ma75=above_ma75,
                ma75_slope=ma75_slope,
            )

            row = calc_technical_row(code, sym, name, df, now_str, filter_res)
            tech_rows.append(row)
            fetched_dates.append(row[3])
        else:
            prev = existing_map.get(sym) or existing_map.get(code)
            if prev:
                fixed = list(prev[:TECH_COL_COUNT])
                while len(fixed) < TECH_COL_COUNT:
                    fixed.append("")
                fixed[0], fixed[1], fixed[2] = code, sym, name
                tech_rows.append(fixed)
            else:
                tech_rows.append([code, sym, name] + [""] * (TECH_COL_COUNT - 4) + [now_str])
            turnover_updates.append([prev_turnover if prev_turnover is not None else ""])

        time.sleep(0.35)

    can_write, reason = guard_before_write(tech_rows, existing_tech, ok_count, fetched_dates)
    if not can_write:
        print(f"[GUARD] {reason}")
        return

    ws_tech.clear()
    ws_tech.update(range_name="A1", values=[TECH_HEADERS] + tech_rows)

    if turnover_updates:
        start_cell = rowcol_to_a1(2, turnover_col)
        end_cell = rowcol_to_a1(1 + len(turnover_updates), turnover_col)
        ws_master.update(range_name=f"{start_cell}:{end_cell}", values=turnover_updates)

    print(f"[INFO] Technical_Signals 同期完了: {ok_count}/{len(tech_rows)} 銘柄を新規取得")


def main() -> None:
    if should_skip_by_calendar():
        print("[SKIP] 東証休場日のため更新をスキップしました。")
        return

    spreadsheet_id = os.environ["CONFIG_SPREADSHEET_ID"].strip()
    gc = get_gspread_client()
    sh = gc.open_by_key(spreadsheet_id)
    sync_all(sh)


if __name__ == "__main__":
    main()
