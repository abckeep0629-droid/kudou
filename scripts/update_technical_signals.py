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
        return "", None, None

    if abs(l1 - l2) / min(l1, l2) > max_bottom_diff:
        return "", None, None

    if l2_idx - l1_idx < 2:
        return "", None, None

    neckline = float(np.max(highs[l1_idx + 1 : l2_idx + 1]))
    if neckline <= 0:
        return "", None, None

    depth = (neckline - max(l1, l2)) / neckline
    if depth < min_depth:
        return "", None, None

    stop_loss = round(l2 * (1.0 - stop_buffer), 2)

    if neckline <= last_close <= neckline * (1.0 + max_breakout_ext):
        if vol_ratio is None or vol_ratio >= min_break_vol_ratio:
            return "W底抜け", round(neckline, 2), stop_loss
        return "W底形成", round(neckline, 2), stop_loss

    if neckline * 0.97 <= last_close < neckline:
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
) -> tuple[list[Any], list[Any], dict[str, Any]]:
    close = df["Close"].astype(float)
    vol = df["Volume"].fillna(0).astype(float)

    last_date = df.index[-1].strftime("%Y-%m-%d")
    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) >= 2 else last_close
    chg_pct = round((last_close / prev_close - 1.0) * 100.0, 2) if prev_close else 0.0

    vol_ma20 = vol.rolling(20).mean().iloc[-1]
    vol_ratio_num = float(vol.iloc[-1] / vol_ma20) if vol_ma20 and vol_ma20 > 0 else None
    vol_ratio: Any = round(vol_ratio_num, 2) if vol_ratio_num is not None else ""

    ma5_s = close.rolling(5).mean()
    ma25_s = close.rolling(25).mean()
    ma75_s = close.rolling(75).mean()

    ma5 = float(ma5_s.iloc[-1])
    ma25 = float(ma25_s.iloc[-1])
    ma75_val = float(ma75_s.iloc[-1]) if len(close) >= 75 and pd.notna(ma75_s.iloc[-1]) else None
    ma75_prev = float(ma75_s.iloc[-6]) if len(close) >= 80 and pd.notna(ma75_s.iloc[-6]) else None
    ma75_slope = (ma75_val - ma75_prev) if (ma75_val is not None and ma75_prev is not None) else None

    ma5_prev = float(ma5_s.iloc[-2])
    ma25_prev = float(ma25_s.iloc[-2])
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
    if not np.isfinite(rsi):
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

    buy_flags = {
        "ma": ma_cross in ("GC(5/25)", "上向き"),
        "bb": bb_state == "-2σ割れ",
        "rsi": rsi_state == "売られすぎ",
        "macd": macd_state in ("MACD GC", "強気"),
        "pattern": pattern_state in ("W底抜け", "W底強抜け", "W底形成"),
    }
    sell_flags = {
        "ma": ma_cross == "DC(5/25)",
        "bb": bb_state == "+2σ超",
        "rsi": rsi_state == "買われすぎ",
        "macd": macd_state in ("MACD DC", "弱気"),
        "pattern": False,
    }
    buy_count = int(sum(buy_flags.values()))
    sell_count = int(sum(sell_flags.values()))

    if filter_res.severity == "BLOCK":
        buy_signal_active = False
    elif filter_res.severity == "OK":
        buy_signal_active = buy_count >= 2
    else:
        buy_signal_active = buy_count >= 3

    reasons_str = "|".join(filter_res.reasons)
    buy_active_str = "TRUE" if buy_signal_active else "FALSE"

    row = [
        code,
        ticker,
        name,
        last_date,
        round(last_close, 2),
        chg_pct,
        vol_ratio,
        round(ma5, 2),
        round(ma25, 2),
        round(ma75_val, 2) if ma75_val is not None else "",
        ma_cross,
        round(mid, 2),
        round(bb_p2, 2),
        round(bb_m2, 2),
        round(bb_p3, 2),
        round(bb_m3, 2),
        bb_state,
        round(rsi, 2),
        rsi_state,
        round(macd_val, 4),
        round(sig_val, 4),
        round(hist_val, 4),
        macd_state,
        buy_count,
        sell_count,
        now_str,
        filter_res.severity,
        reasons_str,
        buy_active_str,
        pattern_state,
        neckline_val if neckline_val is not None else "",
        stop_loss_val if stop_loss_val is not None else "",
    ]
    assert len(row) == TECH_COL_COUNT, f"Column mismatch: {len(row)} != {TECH_COL_COUNT}"
    safe_row = [_safe_sheet_cell(v) for v in row]

    digest_row = [
        _safe_sheet_cell(v)
        for v in [
            code,
            name,
            round(last_close, 2),
            chg_pct,
            vol_ratio,
            ma_cross,
            bb_state,
            round(rsi, 2),
            macd_state,
            pattern_state,
            neckline_val if neckline_val is not None else "",
            stop_loss_val if stop_loss_val is not None else "",
            buy_count,
            sell_count,
            filter_res.severity,
            buy_active_str,
        ]
    ]

    meta = {
        "buy_count": buy_count,
        "sell_count": sell_count,
        "buy_signal_active": buy_signal_active,
        "last_close": last_close,
        "ma75": ma75_val,
        "ma75_slope": ma75_slope,
        "vol_ratio_num": vol_ratio_num,
    }
    return safe_row, digest_row, meta


def get_or_create_worksheet(sh: gspread.Spreadsheet, title: str, rows: int = 1000, cols: int = 40) -> gspread.Worksheet:
    try:
        return sh.worksheet(title)
    except gspread.WorksheetNotFound:
        return sh.add_worksheet(title=title, rows=rows, cols=cols)


def write_sheet_values(ws: gspread.Worksheet, headers: list[str], rows: list[list[Any]]) -> None:
    col_count = len(headers)
    total_rows = max(len(rows) + 1, 2)
    if ws.row_count < total_rows:
        ws.resize(rows=total_rows + 50, cols=max(ws.col_count, col_count))

    end_cell = rowcol_to_a1(total_rows, col_count)
    ws.batch_clear([f"A1:{end_cell}"])

    payload = [headers] + [
        (r + [""] * max(0, col_count - len(r)))[:col_count]
        for r in rows
    ]
    ws.update(range_name="A1", values=payload, value_input_option="USER_ENTERED")


def load_master_tickers(sh: gspread.Spreadsheet) -> list[dict[str, Any]]:
    tab_name = (os.environ.get("MASTER_TAB") or "Master_Tickers").strip()
    ws = sh.worksheet(tab_name)
    return ws.get_all_records()


def main() -> None:
    if should_skip_by_calendar():
        print("[INFO] Skipped by TSE trading calendar.")
        return

    sheet_id = get_required_env(
        ["SPREADSHEET_ID", "GSHEET_ID", "SHEET_ID"],
        "Add SPREADSHEET_ID to GitHub Actions Secrets and pass it in step env.",
    )
    tech_tab = (os.environ.get("TECH_TAB") or "Technical_Signals").strip()
    digest_tab = (os.environ.get("DIGEST_TAB") or "Signal_Digest").strip()

    gc = get_gspread_client()
    sh = gc.open_by_key(sheet_id)
    master_rows = load_master_tickers(sh)
    print(f"[INFO] Loaded {len(master_rows)} rows from Master_Tickers.")

    now_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M:%S")
    tech_rows: list[list[Any]] = []
    digest_rows: list[list[Any]] = []
    active_count = 0

    for rec in master_rows:
        code = str(rec.get("コード") or rec.get("code") or "").strip()
        name = str(rec.get("銘柄名") or rec.get("name") or "").strip()
        ticker = _normalize_ticker(code, str(rec.get("ティッカー") or rec.get("ticker") or ""))
        theme = str(rec.get("テーマ") or rec.get("subtheme") or "")
        note = str(rec.get("備考") or rec.get("notes") or "")
        excluded = _to_bool(rec.get("除外") or rec.get("exclude") or rec.get("excluded"))

        if not ticker:
            continue

        etf_flag = is_etf_or_fund(name, theme, note)
        df = fetch_history(ticker)

        if df.empty:
            gate = FilterResult(False, "BLOCK", ["NO_HISTORY"])
            fallback_raw = [
                code, ticker, name, "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
                0, 0, now_str, gate.severity, "|".join(gate.reasons), "FALSE", "", "", "",
            ]
            tech_rows.append([_safe_sheet_cell(v) for v in fallback_raw])
            continue

        close = df["Close"].astype(float)
        vol = df["Volume"].fillna(0).astype(float)
        price = float(close.iloc[-1])
        turnover_oku = float((close.iloc[-1] * vol.iloc[-1]) / 1e8) if len(vol) else None

        vol_ma20 = vol.rolling(20).mean().iloc[-1]
        vol_ratio_num = float(vol.iloc[-1] / vol_ma20) if vol_ma20 and vol_ma20 > 0 else None

        high20 = float(close.tail(20).max())
        high20d_ratio = (price / high20 - 1.0) if high20 > 0 else None

        ret1m = (price / float(close.iloc[-21]) - 1.0) if len(close) >= 21 and float(close.iloc[-21]) > 0 else None

        ma75_s = close.rolling(75).mean()
        ma75_val = float(ma75_s.iloc[-1]) if len(close) >= 75 and pd.notna(ma75_s.iloc[-1]) else None
        ma75_prev = float(ma75_s.iloc[-6]) if len(close) >= 80 and pd.notna(ma75_s.iloc[-6]) else None
        ma75_slope = (ma75_val - ma75_prev) if (ma75_val is not None and ma75_prev is not None) else None
        above_ma75 = (price >= ma75_val) if ma75_val is not None else None

        gate = prefilter_buy_candidate(
            excluded=excluded,
            is_etf=etf_flag,
            price=price,
            turnover_oku=turnover_oku,
            vol_ratio=vol_ratio_num,
            high20d_ratio=high20d_ratio,
            ret1m=ret1m,
            above_ma75=above_ma75,
            ma75_slope=ma75_slope,
        )

        tech_row, digest_row, meta = calc_technical_row(code, ticker, name, df, now_str, gate)
        tech_rows.append(tech_row)
        if meta["buy_signal_active"] or gate.severity != "BLOCK":
            digest_rows.append(digest_row)
        if meta["buy_signal_active"]:
            active_count += 1

    if not tech_rows:
        print("[WARN] No rows to write; skipping sheet update.")
        return

    ws_tech = get_or_create_worksheet(sh, tech_tab, rows=max(len(tech_rows) + 50, 200), cols=TECH_COL_COUNT + 2)
    write_sheet_values(ws_tech, TECH_HEADERS, tech_rows)

    ws_digest = get_or_create_worksheet(sh, digest_tab, rows=max(len(digest_rows) + 50, 200), cols=len(DIGEST_HEADERS) + 2)
    write_sheet_values(ws_digest, DIGEST_HEADERS, digest_rows)

    print(
        f"[INFO] Updated {tech_tab} ({len(tech_rows)} rows) and {digest_tab} "
        f"({len(digest_rows)} rows), active BUY={active_count}."
    )


if __name__ == "__main__":
    main()
