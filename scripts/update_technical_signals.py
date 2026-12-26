import base64
import json
import os
import re
import time
import gspread
import yfinance as yf
from google.oauth2.service_account import Credentials
from gspread.utils import rowcol_to_a1

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]

ETF_PATTERN = re.compile(
    r"(ETF|ETN|REIT|上場投信|上場インデックス|連動型|投資法人|TOPIX-17|日経平均高配当株)",
    re.IGNORECASE,
)


def get_gspread_client() -> gspread.Client:
    """GitHub Secrets の GCP_SERVICE_ACCOUNT_JSON（JSON/Base64）から認証する。"""
    raw = os.environ["GCP_SERVICE_ACCOUNT_JSON"].strip()
    if not raw.startswith("{"):
        raw = base64.b64decode(raw).decode("utf-8")
    info = json.loads(raw)
    creds = Credentials.from_service_account_info(info, scopes=SCOPES)
    return gspread.authorize(creds)


def is_etf_or_fund(name: str, theme: str = "", note: str = "") -> bool:
    return bool(ETF_PATTERN.search(f"{name} {theme} {note}"))


def fetch_turnover_oku(ticker: str) -> float | None:
    """直近営業日の (終値 * 出来高) / 1e8 を返す。取得不可時は None。"""
    try:
        hist = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        if hist is None or hist.empty:
            return None
        valid = hist.dropna(subset=["Close", "Volume"])
        valid = valid[valid["Volume"] > 0]
        if valid.empty:
            return None
        last_row = valid.iloc[-1]
        turnover_oku = (float(last_row["Close"]) * float(last_row["Volume"])) / 1e8
        return round(turnover_oku, 2)
    except Exception:
        return None


def sync_master_tickers_turnover(ws_master) -> None:
    """Master_Tickers の売買代金(億円)列（既定S列）に個別株の売買代金を反映する。"""
    rows = ws_master.get_all_values()
    if len(rows) <= 1:
        return

    headers = rows[0]
    turnover_col = None
    for idx, h in enumerate(headers, start=1):
        if "売買代金" in str(h):
            turnover_col = idx
            break
    if turnover_col is None:
        turnover_col = 19  # S列
        ws_master.update_cell(1, turnover_col, "売買代金(億円)")

    updates = []
    for r in rows[1:]:
        code = (r[0] if len(r) > 0 else "").strip()
        ticker = (r[1] if len(r) > 1 else "").strip()
        name = (r[2] if len(r) > 2 else "").strip()
        theme = (r[4] if len(r) > 4 else "").strip()
        note = (r[5] if len(r) > 5 else "").strip()
        excluded = str(r[6] if len(r) > 6 else "").strip().upper() == "TRUE"

        if not code or not name or excluded or is_etf_or_fund(name, theme, note):
            updates.append([""])
            continue

        sym = ticker or (f"{code}.T" if re.match(r"^\d{3,4}[A-Z]?$", code) else "")
        val = fetch_turnover_oku(sym) if sym else None
        updates.append([val if val is not None else "-"])
        time.sleep(0.15)

    start_cell = rowcol_to_a1(2, turnover_col)
    end_cell = rowcol_to_a1(1 + len(updates), turnover_col)
    ws_master.update(range_name=f"{start_cell}:{end_cell}", values=updates)


def main() -> None:
    spreadsheet_id = os.environ["CONFIG_SPREADSHEET_ID"].strip()
    gc = get_gspread_client()
    sh = gc.open_by_key(spreadsheet_id)
    ws_master = sh.worksheet("Master_Tickers")

    # 既存のテクニカル指標更新処理がある場合は、その直後に呼び出す
    try:
        sync_master_tickers_turnover(ws_master)
    except Exception as e:
        print(f"[WARN] Master_Tickers 売買代金同期スキップ: {e}")


if __name__ == "__main__":
    main()
