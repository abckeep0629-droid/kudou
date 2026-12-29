from scripts.signal_prefilter import prefilter_buy_candidate

rows_out = []
for row in merged_rows:  # Master_Tickers + Daily_History の結合レコード
    gate = prefilter_buy_candidate(row, min_turnover=1e9, min_vol_ratio=0.8)

    if gate.severity == "BLOCK":
        # 除外対象・売買代金不足などはシグナル判定をスキップ
        buy_signals = {}
        buy_signal_active = False
    else:
        # OK / WARN はシグナル判定へ進める（WARNは減点や別タグ扱いにする）
        buy_signals = calc_five_category_signals(row)
        buy_signal_active = gate.passed and any(buy_signals.values())

    rows_out.append({
        **row,
        "filter_status": gate.severity,
        "filter_reasons": "|".join(gate.reasons),
        "buy_signal_active": buy_signal_active,
    })
