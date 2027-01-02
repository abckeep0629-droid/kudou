from scripts.signal_prefilter import prefilter_buy_candidate

rows_out = []
for row in merged_rows:  # Master_Tickers + Daily_History の結合レコード
    turnover_raw = row.get("turnover")
    turnover_oku = (turnover_raw / 1e8) if isinstance(turnover_raw, (int, float)) else row.get("turnover_oku")

    gate = prefilter_buy_candidate(
        excluded=bool(row.get("excluded", False)),
        is_etf=bool(row.get("is_etf", False)),
        price=row.get("close"),
        turnover_oku=turnover_oku,
        vol_ratio=row.get("vol_ratio"),
        high20d_ratio=row.get("high20d_ratio"),
        ret1m=row.get("ret1m"),
        above_ma75=row.get("above_ma75"),
        ma75_slope=row.get("ma75_slope"),
        min_turnover_oku=10.0,
        min_vol_ratio=0.8,
    )

    reasons = gate.reasons or []

    if gate.severity == "BLOCK":
        buy_signals = {}
        buy_count = 0
        buy_signal_active = False
        signal_tier = "BLOCKED"
    else:
        buy_signals = calc_five_category_signals(row) or {}
        buy_count = sum(1 for v in buy_signals.values() if bool(v))
        if gate.severity == "OK":
            buy_signal_active = buy_count >= 2
            signal_tier = "BUY_OK" if buy_signal_active else "NONE"
        else:  # WARN: 減点扱いで閾値を引き上げ（または別タグで保持）
            buy_signal_active = buy_count >= 3
            signal_tier = "BUY_WARN" if buy_signal_active else "WARN_ONLY"

    rows_out.append({
        **row,
        "filter_status": gate.severity,
        "filter_reasons": "|".join(reasons),
        "buy_signals": buy_signals,
        "buy_count": buy_count,
        "signal_tier": signal_tier,
        "buy_signal_active": buy_signal_active,
    })
