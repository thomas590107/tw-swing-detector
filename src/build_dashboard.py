"""將量化研究結果與代表性標的歷史日線編譯為零外部 CDN 相依之單一獨立 HTML 互動儀表板。"""

from __future__ import annotations

import json
import logging
import math
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import FEATURED_CODES, OUTPUT_DIR, STUDY_START_DATE
from .evaluator import apply_cooldown
from .config import SIGNAL_COOLDOWN_BARS

LOGGER = logging.getLogger(__name__)


def _clean_num(val: object, digits: int = 2) -> float | int | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if digits == 0:
        return int(round(f))
    return round(f, digits)


def _sanitize_obj(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 4)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _build_embedded_symbols(
    universe_df: pd.DataFrame,
    index_panel: Dict[str, pd.DataFrame],
    stock_panel: Dict[str, pd.DataFrame],
    raw_masks: Dict[str, Dict[str, np.ndarray]],
) -> List[Dict[str, object]]:
    name_map = {str(r["code"]): (str(r["name"]), str(r["market"])) for _, r in universe_df.iterrows()}
    name_map["^TWII"] = ("台灣加權指數", "INDEX")
    name_map["OTC"] = ("櫃買指數 (TPEx)", "INDEX")

    all_panel = {**index_panel, **stock_panel}
    selected_codes = [c for c in FEATURED_CODES if c in all_panel]
    # 若代表股名單中有部分不在 180 檔池中，則依流動性排行補齊至 32 檔
    if len(selected_codes) < 32:
        for _, r in universe_df.iterrows():
            c = str(r["code"])
            if c in all_panel and c not in selected_codes:
                selected_codes.append(c)
            if len(selected_codes) >= 32:
                break

    payload: List[Dict[str, object]] = []
    setup_ids = ["L1", "L2", "L3", "H1", "H2", "H3"]

    for code in selected_codes:
        df = all_panel[code]
        mask_slice = (df["date"] >= STUDY_START_DATE).to_numpy()
        sub = df.loc[mask_slice].reset_index(drop=True)
        if sub.empty:
            continue

        # 預先套用冷卻期並對齊切片索引
        cooled_sig: Dict[str, List[int]] = {}
        for sid in setup_ids:
            full_cooled = apply_cooldown(raw_masks[sid][code], cooldown=SIGNAL_COOLDOWN_BARS)
            sub_cooled = full_cooled[mask_slice]
            cooled_sig[sid] = [int(i) for i in np.where(sub_cooled)[0]]

        # 精簡列陣列格式（市場寬度已抽離至共用 breadthMap）：
        # [date, o, h, l, c, v, ma5, ma20, ma60, rsi14, kd_k, kd_d, bias20, vol_r, bb_b, gt_atr, ex_div, rs20]
        bars: List[list] = []
        is_idx = bool(int(sub["is_index"].iloc[0])) if "is_index" in sub.columns else False
        px_digits = 2
        for i in range(len(sub)):
            r = sub.iloc[i]
            bars.append(
                [
                    str(r["date"]),
                    _clean_num(r["open"], px_digits),
                    _clean_num(r["high"], px_digits),
                    _clean_num(r["low"], px_digits),
                    _clean_num(r["close"], px_digits),
                    _clean_num(r["volume"], 0) or 0,
                    _clean_num(r["ma5"], px_digits),
                    _clean_num(r["ma20"], px_digits),
                    _clean_num(r["ma60"], px_digits),
                    _clean_num(r["rsi14"], 1),
                    _clean_num(r["kd_k"], 1),
                    _clean_num(r["kd_d"], 1),
                    _clean_num(r["bias20"], 2),
                    _clean_num(r["vol_ratio20"], 2),
                    _clean_num(r["bb_pct_b"], 2),
                    int(r["gt_atr_type"]),
                    int(r["is_ex_div"]),
                    _clean_num(r["rs_20d"], 2),
                ]
            )

        name, market = name_map.get(code, (code, "TWSE"))
        payload.append(
            {
                "code": code,
                "name": name,
                "market": market,
                "isIndex": is_idx,
                "signals": cooled_sig,
                "bars": bars,
            }
        )
    return payload


def build_dashboard_html(
    universe_df: pd.DataFrame,
    index_panel: Dict[str, pd.DataFrame],
    stock_panel: Dict[str, pd.DataFrame],
    eval_result: Dict[str, object],
    feature_df: pd.DataFrame,
    latest_signals: List[Dict[str, object]],
    latest_breadth: Dict[str, object],
) -> str:
    """產出完全獨立可離線開啟之單一 HTML 互動式研究儀表板。"""
    embedded_symbols = _build_embedded_symbols(universe_df, index_panel, stock_panel, eval_result["raw_masks"])
    embedded_codes = [s["code"] for s in embedded_symbols]

    # 抽離共用大盤市場寬度字典，避免重複寫入 32 檔個股 K 棒
    breadth_map: Dict[str, list] = {}
    ref_df = index_panel.get("^TWII")
    if ref_df is not None:
        sub_b = ref_df.loc[ref_df["date"] >= STUDY_START_DATE]
        for _, r in sub_b.iterrows():
            breadth_map[str(r["date"])] = [
                _clean_num(r["breadth_ma20"], 1),
                _clean_num(r["breadth_ma60"], 1),
                _clean_num(r["breadth_rsi_lt30"], 1),
                _clean_num(r["breadth_rsi_gt70"], 1),
            ]

    # 限制內嵌直方圖樣本量以保持單檔流暢（最多各 1000 筆隨機等距抽樣）
    dists = {}
    for sid, d in eval_result["oos_distributions"].items():
        errs = d["errors"]
        lags = d["lags"]
        if len(errs) > 1000:
            step = max(1, len(errs) // 1000)
            errs = errs[::step][:1000]
        if len(lags) > 1000:
            step = max(1, len(lags) // 1000)
            lags = lags[::step][:1000]
        dists[sid] = {"errors": errs, "lags": lags}

    data_obj = {
        "meta": {
            "studyStart": eval_result["study_start"],
            "inSampleEnd": eval_result["in_sample_end"],
            "oosStart": eval_result["out_of_sample_start"],
            "latestDate": eval_result["latest_date"],
            "stockCount": eval_result["stock_count"],
            "embeddedCodes": embedded_codes,
        },
        "breadthMap": breadth_map,
        "latestBreadth": latest_breadth,
        "setupDefs": eval_result["setup_defs"],
        "summaryByGroup": eval_result["summary_by_group"],
        "oosDistributions": dists,
        "featureDiscovery": feature_df.to_dict(orient="records"),
        "latestSignals": latest_signals[:250],
        "symbols": embedded_symbols,
    }

    safe_json = json.dumps(_sanitize_obj(data_obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    safe_json = safe_json.replace("</script>", "<\\/script>")

    html = _HTML_TEMPLATE.replace("__DASHBOARD_DATA_JSON__", safe_json)
    out_path = OUTPUT_DIR / "tw_swing_dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    LOGGER.info("已產出獨立單一 HTML 儀表板：%s (%.2f MB)", out_path, out_path.stat().st_size / (1024 * 1024))
    return str(out_path)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="description" content="台灣加權指數、櫃買指數與流動性前 180 檔個股之波段相對高低點量化研究與互動式驗證儀表板">
<title>台股波段高低點量化研究與實證儀表板</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22><rect width=%2232%22 height=%2232%22 rx=%226%22 fill=%22%230f4c81%22/><path d=%22M6 22l7-8 5 5 8-10%22 stroke=%22%23fff%22 stroke-width=%223%22 fill=%22none%22/></svg>">
<style>
  :root {
    color-scheme: light dark;
    --bg: #f4f6f9;
    --surface: #ffffff;
    --surface-2: #edf1f6;
    --border: #d5dce6;
    --text: #16202e;
    --muted: #526277;
    --accent: #0f4c81;
    --accent-soft: #e6f0fa;
    /* 台股習慣：紅漲／低點買進訊號，綠跌／高點賣出訊號 */
    --tw-up: #c62828;
    --tw-up-soft: #fdeaea;
    --tw-dn: #166534;
    --tw-dn-soft: #e7f6ec;
    --gt-low: #b45309;
    --gt-high: #1d4ed8;
    --shadow: 0 2px 10px rgba(15, 28, 46, 0.06);
    --radius: 10px;
    --font-ui: "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, -apple-system, sans-serif;
    --font-num: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }

  :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0f141c;
    --surface: #171f2b;
    --surface-2: #202a3a;
    --border: #2e3b4e;
    --text: #e6edf5;
    --muted: #98a6b8;
    --accent: #5fa8eb;
    --accent-soft: #1a2d42;
    --tw-up: #ef5350;
    --tw-up-soft: #3a1d22;
    --tw-dn: #34d399;
    --tw-dn-soft: #143226;
    --gt-low: #f59e0b;
    --gt-high: #60a5fa;
    --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
  }

  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0f141c;
      --surface: #171f2b;
      --surface-2: #202a3a;
      --border: #2e3b4e;
      --text: #e6edf5;
      --muted: #98a6b8;
      --accent: #5fa8eb;
      --accent-soft: #1a2d42;
      --tw-up: #ef5350;
      --tw-up-soft: #3a1d22;
      --tw-dn: #34d399;
      --tw-dn-soft: #143226;
      --gt-low: #f59e0b;
      --gt-high: #60a5fa;
      --shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--font-ui); font-size: 14px; line-height: 1.5; accent-color: var(--accent); }
  body { min-height: 100vh; display: flex; flex-direction: column; }

  .num { font-family: var(--font-num); font-variant-numeric: tabular-nums; }
  .sr-only {
    position: absolute; width: 1px; height: 1px; overflow: hidden;
    clip-path: inset(50%); white-space: nowrap;
  }

  header.site-header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 0.9rem 1.25rem;
    position: sticky;
    top: 0;
    z-index: 20;
    box-shadow: var(--shadow);
  }
  .header-inner {
    max-width: 1440px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
  }
  .brand h1 {
    margin: 0;
    font-size: 1.22rem;
    letter-spacing: 0.01em;
    font-weight: 700;
  }
  .brand-sub {
    color: var(--muted);
    font-size: 0.82rem;
    margin-top: 0.15rem;
  }
  .header-actions {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
  }
  .dev-badge {
    font-size: 0.82rem;
    padding: 0.28rem 0.65rem;
    border-radius: 6px;
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text);
    font-weight: 600;
  }
  button.btn {
    font-family: inherit;
    font-size: 0.85rem;
    padding: 0.38rem 0.78rem;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text);
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
  }
  button.btn:hover { background: var(--surface-2); border-color: var(--accent); }
  button.btn:focus-visible, select:focus-visible, input:focus-visible, a:focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  button.btn.active {
    background: var(--accent);
    color: #ffffff;
    border-color: var(--accent);
  }
  :root[data-theme="dark"] button.btn.active { color: #0f141c; font-weight: 700; }

  main.container {
    max-width: 1440px;
    width: 100%;
    margin: 0 auto;
    padding: 1rem 1.25rem 2rem;
    flex: 1;
  }

  /* KPI Strip */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.78rem 0.95rem;
    box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 0.78rem; color: var(--muted); }
  .kpi-val { font-size: 1.32rem; font-weight: 700; margin-top: 0.2rem; }
  .kpi-sub { font-size: 0.76rem; color: var(--muted); margin-top: 0.15rem; }
  .text-up { color: var(--tw-up); }
  .text-dn { color: var(--tw-dn); }
  .text-accent { color: var(--accent); }

  /* Tabs (single-row scrollable per Modern Web Guidance) */
  .tablist-wrap {
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
    background: var(--surface);
    border-radius: var(--radius) var(--radius) 0 0;
    padding: 0 0.5rem;
  }
  [role="tablist"] {
    display: flex;
    overflow-x: auto;
    gap: 0.25rem;
    scrollbar-width: thin;
  }
  [role="tab"] {
    position: relative;
    flex: none;
    background: transparent;
    border: 0;
    font-family: inherit;
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--muted);
    padding: 0.78rem 1rem;
    cursor: pointer;
    white-space: nowrap;
  }
  [role="tab"]:hover { color: var(--text); }
  [role="tab"][aria-selected="true"] { color: var(--accent); }
  [role="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    inset: auto 0 0;
    border-block-end: 3px solid var(--accent);
  }

  .panel-body {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 0;
    border-radius: 0 0 var(--radius) var(--radius);
    padding: 1rem;
    box-shadow: var(--shadow);
  }

  /* Alert Banner */
  .alert-banner {
    background: var(--tw-up-soft);
    border: 1px solid var(--tw-up);
    color: var(--text);
    padding: 0.65rem 0.9rem;
    border-radius: 6px;
    margin-bottom: 0.85rem;
    font-size: 0.88rem;
  }
  .info-banner {
    background: var(--accent-soft);
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 0.6rem 0.9rem;
    border-radius: 6px;
    margin-bottom: 0.85rem;
    font-size: 0.85rem;
  }

  /* Chart Tab Controls */
  .controls-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem 1rem;
    align-items: center;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.75rem;
  }
  .control-group {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
  }
  .control-group label { font-size: 0.82rem; color: var(--muted); font-weight: 600; }
  select, input[type="text"], input[type="search"], input[type="number"] {
    font-family: inherit;
    font-size: 0.86rem;
    padding: 0.35rem 0.55rem;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--surface);
    color: var(--text);
  }
  input[type="file"] { font-size: 0.8rem; max-width: 220px; color: var(--text); }

  .layer-toggles {
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem;
    font-size: 0.84rem;
    align-items: center;
    margin-bottom: 0.55rem;
  }
  .layer-toggles label {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    cursor: pointer;
    user-select: none;
  }
  .swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; }

  .readout-bar {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.42rem 0.75rem;
    font-size: 0.81rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 1.05rem;
    margin-bottom: 0.5rem;
    min-height: 2rem;
    align-items: center;
  }

  .canvas-box {
    position: relative;
    width: 100%;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    background: var(--surface);
    touch-action: none;
  }
  canvas { display: block; width: 100%; }

  /* Sandbox Sliders */
  .sandbox-panel {
    margin-top: 0.9rem;
    padding: 0.85rem 1rem;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .sandbox-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.65rem;
  }
  .sandbox-head h3 { margin: 0; font-size: 0.95rem; }
  .sliders-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 0.75rem 1rem;
  }
  .slider-item { display: flex; flex-direction: column; gap: 0.25rem; font-size: 0.82rem; }
  .slider-item input[type="range"] { width: 100%; }
  .sandbox-stats {
    margin-top: 0.75rem;
    padding-top: 0.65rem;
    border-top: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 0.75rem 1.4rem;
    font-size: 0.85rem;
  }

  /* Setup Rule Cards */
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(330px, 1fr));
    gap: 0.85rem;
    margin-bottom: 1.2rem;
  }
  .setup-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.95rem 1.05rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .setup-card.low-card { border-top: 4px solid var(--tw-up); }
  .setup-card.high-card { border-top: 4px solid var(--tw-dn); }
  .setup-title-row { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; }
  .setup-badge {
    font-size: 0.75rem; font-weight: 700; padding: 0.16rem 0.5rem; border-radius: 4px;
  }
  .badge-low { background: var(--tw-up-soft); color: var(--tw-up); }
  .badge-high { background: var(--tw-dn-soft); color: var(--tw-dn); }
  .setup-formula {
    background: var(--surface-2);
    border-radius: 6px;
    padding: 0.45rem 0.6rem;
    font-size: 0.8rem;
    color: var(--text);
  }
  .setup-metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.4rem;
    margin-top: 0.25rem;
  }
  .mini-stat {
    background: var(--surface-2);
    border-radius: 5px;
    padding: 0.35rem 0.45rem;
    text-align: center;
  }
  .mini-stat .k { font-size: 0.72rem; color: var(--muted); }
  .mini-stat .v { font-size: 0.92rem; font-weight: 700; }

  .charts-2col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 1rem;
    margin-bottom: 1.2rem;
  }
  .chart-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.85rem;
  }
  .chart-card h3 { margin: 0 0 0.5rem; font-size: 0.95rem; }

  /* Responsive & Sortable Tables */
  .table-wrapper {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(560px, 76vh);
    border: 1px solid var(--border);
    border-radius: 8px;
    container-type: inline-size;
  }
  table.data-table {
    width: 100%;
    min-inline-size: 680px;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.84rem;
  }
  table.data-table caption {
    text-align: left;
    padding: 0.6rem 0.75rem;
    font-weight: 700;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    color: var(--text);
  }
  table.data-table thead {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--surface-2);
  }
  table.data-table th, table.data-table td {
    padding: 0.5rem 0.65rem;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }
  table.data-table th.num-col, table.data-table td.num-col { text-align: right; }
  table.data-table th:has(> button) { padding: 0; }
  table.data-table th > button {
    width: 100%;
    min-height: 32px;
    padding: 0.5rem 0.65rem;
    background: transparent;
    border: 0;
    font-family: inherit;
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--text);
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 0.25rem;
    text-align: left;
  }
  table.data-table th.num-col > button { justify-content: flex-end; }
  table.data-table th > button:hover { background: var(--accent-soft); }
  table.data-table th[aria-sort="ascending"] > button::after { content: " ▲"; color: var(--accent); font-size: 0.7rem; }
  table.data-table th[aria-sort="descending"] > button::after { content: " ▼"; color: var(--accent); font-size: 0.7rem; }
  table.data-table tbody tr:hover { background: var(--accent-soft); }
  table.data-table tbody th {
    position: sticky;
    inset-inline-start: 0;
    background: var(--surface);
    z-index: 1;
    font-weight: 600;
  }
  table.data-table tbody tr:hover th { background: var(--accent-soft); }
  .stock-link {
    background: none; border: 0; padding: 0; color: var(--accent);
    font-family: inherit; font-weight: 700; cursor: pointer; text-decoration: underline;
  }

  .breadth-gauges {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
  }
  .gauge-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
  }
  .gauge-card progress { width: 100%; height: 10px; margin-top: 0.35rem; }

  footer.site-footer {
    border-top: 1px solid var(--border);
    background: var(--surface);
    padding: 0.85rem 1.25rem;
    font-size: 0.8rem;
    color: var(--muted);
    text-align: center;
  }

  /* Fallback for browsers without accent-color */
  @supports not (accent-color: #0f4c81) {
    input[type="checkbox"] { width: 16px; height: 16px; }
    progress { -webkit-appearance: none; appearance: none; background: var(--border); border-radius: 5px; }
    progress::-webkit-progress-bar { background: var(--border); border-radius: 5px; }
    progress::-webkit-progress-value { background: var(--accent); border-radius: 5px; }
    progress::-moz-progress-bar { background: var(--accent); border-radius: 5px; }
  }

  @media (max-width: 640px) {
    main.container { padding: 0.7rem 0.65rem 1.5rem; }
    .panel-body { padding: 0.7rem; }
    .setup-metrics-grid { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>
<header class="site-header">
  <div class="header-inner">
    <div class="brand">
      <h1>台灣股市波段高低點量化研究與實證儀表板</h1>
      <div class="brand-sub" id="meta-subtitle">載入研究摘要中...</div>
    </div>
    <div class="header-actions">
      <span class="dev-badge">開發者：Thomas</span>
      <button type="button" class="btn" id="theme-toggle-btn" aria-label="切換深淺色主題">切換主題</button>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpi-strip" aria-label="核心實證指標摘要" id="kpi-strip"></section>

  <div class="tablist-wrap">
    <div role="tablist" aria-label="分析功能分頁" id="main-tablist">
      <button type="button" role="tab" id="tab-chart" aria-selected="true">K 線與大盤寬度實證</button>
      <button type="button" role="tab" id="tab-setups" aria-selected="false">實戰條件卡與精準度驗證</button>
      <button type="button" role="tab" id="tab-features" aria-selected="false">反向特徵探勘排行榜</button>
      <button type="button" role="tab" id="tab-scanner" aria-selected="false">180 檔最新訊號掃描</button>
    </div>
  </div>

  <!-- Tab 1: Chart -->
  <section role="tabpanel" id="panel-chart" aria-labelledby="tab-chart">
    <div class="panel-body">
      <div id="alert-box" class="alert-banner" role="alert" hidden></div>

      <div class="controls-grid">
        <div class="control-group">
          <label for="symbol-filter">篩選：</label>
          <input type="search" id="symbol-filter" placeholder="代碼或名稱（例：2330）" style="width:165px">
          <label for="symbol-select">標的：</label>
          <select id="symbol-select"></select>
        </div>

        <div class="control-group" role="group" aria-label="時間區間快捷鍵">
          <button type="button" class="btn tf-btn" data-bars="130">近6月</button>
          <button type="button" class="btn tf-btn" data-bars="250">近1年</button>
          <button type="button" class="btn tf-btn active" data-bars="740">近3年</button>
          <button type="button" class="btn tf-btn" data-bars="1250">近5年</button>
          <button type="button" class="btn tf-btn" data-bars="0">全部10年</button>
        </div>

        <div class="control-group">
          <label for="subpane-select">副圖：</label>
          <select id="subpane-select">
            <option value="breadth">180檔大盤市場寬度 (%)</option>
            <option value="osc">RSI(14) 與 KD(9,3)</option>
            <option value="bias">20MA 乖離率 (%) 與量比</option>
          </select>
        </div>

        <div class="control-group">
          <label for="csv-upload">匯入 CSV：</label>
          <input type="file" id="csv-upload" accept=".csv,text/csv">
        </div>
      </div>

      <div class="layer-toggles">
        <label><input type="checkbox" id="chk-ma" checked> 均線 (MA5 / 20 / 60)</label>
        <label><input type="checkbox" id="chk-gt" checked> <span class="swatch" style="background:var(--gt-low)"></span>/<span class="swatch" style="background:var(--gt-high)"></span> 事後真實高低點 (Ground Truth)</label>
        <label><input type="checkbox" id="chk-low" checked> <span class="swatch" style="background:var(--tw-up)"></span> 低點訊號 (L1-L3)</label>
        <label><input type="checkbox" id="chk-high" checked> <span class="swatch" style="background:var(--tw-dn)"></span> 高點訊號 (H1-H3)</label>
        <label><input type="checkbox" id="chk-sandbox"> 套用下方沙盒參數重算訊號</label>
      </div>

      <div class="readout-bar num" id="crosshair-readout">將滑鼠移至圖表上可檢視當日未還原現貨價、均線、市場寬度與觸發條件；在圖表區滾輪可縮放、按住拖曳可平移。</div>

      <div class="canvas-box">
        <canvas id="main-chart-canvas" height="440" aria-label="未還原現貨 K 線與波段高低點對照圖"></canvas>
      </div>
      <div class="canvas-box" style="margin-top:0.5rem">
        <canvas id="sub-chart-canvas" height="175" aria-label="大盤市場寬度與動能副圖"></canvas>
      </div>

      <div class="sandbox-panel">
        <div class="sandbox-head">
          <h3>即時參數微調沙盒（動態驗證當前標的之命中率、價差誤差 % 與延遲天數）</h3>
          <button type="button" class="btn" id="sandbox-reset-btn">重設預設門檻</button>
        </div>
        <div class="sliders-grid">
          <div class="slider-item">
            <label for="sld-b-panic">大盤恐慌寬度門檻 (20MA % ≤ <span id="val-b-panic" class="num">25</span>%)</label>
            <input type="range" id="sld-b-panic" min="10" max="45" step="1" value="25">
          </div>
          <div class="slider-item">
            <label for="sld-b-hot">大盤過熱寬度門檻 (20MA % ≥ <span id="val-b-hot" class="num">75</span>%)</label>
            <input type="range" id="sld-b-hot" min="55" max="90" step="1" value="75">
          </div>
          <div class="slider-item">
            <label for="sld-rsi-os">超賣 RSI 門檻 (≤ <span id="val-rsi-os" class="num">34</span>)</label>
            <input type="range" id="sld-rsi-os" min="20" max="45" step="1" value="34">
          </div>
          <div class="slider-item">
            <label for="sld-rsi-ob">超買 RSI 門檻 (≥ <span id="val-rsi-ob" class="num">68</span>)</label>
            <input type="range" id="sld-rsi-ob" min="55" max="82" step="1" value="68">
          </div>
          <div class="slider-item">
            <label for="sld-cooldown">同方向冷卻期 (<span id="val-cooldown" class="num">10</span> 交易日)</label>
            <input type="range" id="sld-cooldown" min="3" max="25" step="1" value="10">
          </div>
        </div>
        <div class="sandbox-stats num" id="sandbox-stats"></div>
      </div>
    </div>
  </section>

  <!-- Tab 2: Setups & Validation -->
  <section role="tabpanel" id="panel-setups" aria-labelledby="tab-setups" hidden>
    <div class="panel-body">
      <div class="info-banner">
        所有門檻均<strong>嚴格僅於 In-Sample（2017–2022）探勘校正</strong>，以下卡片同時列示未曾偷看的 <strong>Out-of-Sample（2023–2026）純轉折精準度</strong>。低點價差誤差公式：(訊號收盤價 − 真實波段低點) ÷ 真實波段低點；高點價差誤差公式：(真實波段高點 − 訊號收盤價) ÷ 真實波段高點。
      </div>

      <h2 style="margin:0.2rem 0 0.7rem;font-size:1.05rem;">一、最終收斂之 6 組精簡實戰條件卡（3 低 ＋ 3 高）</h2>
      <div class="cards-grid" id="setup-cards-grid"></div>

      <h2 style="margin:0.4rem 0 0.7rem;font-size:1.05rem;">二、Out-of-Sample 誤差分布與確認延遲直方圖</h2>
      <div class="controls-grid" style="margin-bottom:0.65rem;padding-bottom:0.6rem;">
        <div class="control-group">
          <label for="dist-setup-select">檢視組合：</label>
          <select id="dist-setup-select">
            <option value="L_ALL">全部低點聯集 (L_ALL)</option>
            <option value="L1">L1 大盤恐慌共振低點</option>
            <option value="L2">L2 動能底背離洗盤低點</option>
            <option value="L3">L3 強勢量縮回測低點</option>
            <option value="H_ALL">全部高點聯集 (H_ALL)</option>
            <option value="H1">H1 大盤過熱／寬度背離高點</option>
            <option value="H2">H2 動能頂背離滯漲高點</option>
            <option value="H3">H3 極端正乖離反轉高點</option>
          </select>
        </div>
      </div>
      <div class="charts-2col">
        <div class="chart-card">
          <h3>命中訊號「價差誤差 (%)」分布（愈靠近 0 愈貼近絕對高低點）</h3>
          <canvas id="hist-error-canvas" height="230" aria-label="價差誤差百分比分布直方圖"></canvas>
        </div>
        <div class="chart-card">
          <h3>命中訊號「確認延遲天數」分布（負值=左側提前／正值=右側確認）</h3>
          <canvas id="hist-lag-canvas" height="230" aria-label="確認延遲天數分布直方圖"></canvas>
        </div>
      </div>

      <h2 style="margin:0.4rem 0 0.7rem;font-size:1.05rem;">三、穩健性對照表（ATR vs 固定百分比／全樣本 vs 排除除息 ±3 日／個股 vs 大盤）</h2>
      <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="robust-table-caption">
        <table class="data-table" id="robust-table">
          <caption id="robust-table-caption">Out-of-Sample (2023–2026) 與全期間大盤雙指數精準度對照</caption>
          <thead>
            <tr>
              <th scope="col">組合</th>
              <th scope="col" class="num-col">IS 命中率</th>
              <th scope="col" class="num-col">OOS ATR 命中率</th>
              <th scope="col" class="num-col">OOS 固定% 命中率</th>
              <th scope="col" class="num-col">排除除息命中率</th>
              <th scope="col" class="num-col">Lift (OOS)</th>
              <th scope="col" class="num-col">捕獲率 Recall</th>
              <th scope="col" class="num-col">價差誤差中位數</th>
              <th scope="col" class="num-col">延遲中位數</th>
              <th scope="col" class="num-col">誤報15日逆向</th>
              <th scope="col" class="num-col">大盤全期命中率</th>
            </tr>
          </thead>
          <tbody id="robust-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Tab 3: Feature Discovery -->
  <section role="tabpanel" id="panel-features" aria-labelledby="tab-features" hidden>
    <div class="panel-body">
      <div class="controls-grid">
        <div class="control-group">
          <label for="feat-dir-filter">方向篩選：</label>
          <select id="feat-dir-filter">
            <option value="ALL">全部因子</option>
            <option value="LOW">低點候選 (LOW)</option>
            <option value="HIGH">高點候選 (HIGH)</option>
          </select>
        </div>
        <span id="feat-status" class="num" style="color:var(--muted);font-size:0.83rem;">點擊欄位標題即可排序。</span>
      </div>
      <div id="feat-sort-live" class="sr-only" role="status" aria-live="polite"></div>
      <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="feat-table-caption">
        <table class="data-table" id="feat-table">
          <caption id="feat-table-caption">In-Sample (2017–2022) 單因子反向探勘排行榜（共 32 項技術與市場寬度因子）</caption>
          <thead>
            <tr>
              <th scope="col" data-type="text"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">方向</button></th>
              <th scope="col" data-type="text"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">因子代碼</button></th>
              <th scope="col" data-type="text"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">條件說明</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">訊號數</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">命中率%</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">嚴格命中%</button></th>
              <th scope="col" data-type="number" class="num-col" aria-sort="descending"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">Lift 倍數</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">價差誤差%</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">延遲中位數</button></th>
              <th scope="col" data-type="number" class="num-col"><button type="button" commandfor="feat-table" command="--sort" aria-description="Sortable">誤報逆向%</button></th>
            </tr>
          </thead>
          <tbody id="feat-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Tab 4: Latest Scanner -->
  <section role="tabpanel" id="panel-scanner" aria-labelledby="tab-scanner" hidden>
    <div class="panel-body">
      <div class="breadth-gauges" id="breadth-gauges"></div>
      <div class="controls-grid">
        <div class="control-group">
          <label for="scan-dir-filter">方向：</label>
          <select id="scan-dir-filter">
            <option value="ALL">全部</option>
            <option value="LOW">低點訊號 (L1-L3)</option>
            <option value="HIGH">高點訊號 (H1-H3)</option>
          </select>
          <label for="scan-search">搜尋代碼／名稱：</label>
          <input type="search" id="scan-search" placeholder="輸入關鍵字...">
        </div>
        <span id="scan-count" class="num" style="color:var(--muted);font-size:0.83rem;"></span>
      </div>
      <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="scan-table-caption">
        <table class="data-table" id="scan-table">
          <caption id="scan-table-caption">近 10 個交易日內 180 檔寬度池與大盤雙指數觸發清單</caption>
          <thead>
            <tr>
              <th scope="col">觸發日期</th>
              <th scope="col">代碼</th>
              <th scope="col">名稱</th>
              <th scope="col">市場</th>
              <th scope="col">觸發條件</th>
              <th scope="col" class="num-col">收盤價</th>
              <th scope="col" class="num-col">20MA乖離%</th>
              <th scope="col" class="num-col">RSI(14)</th>
              <th scope="col" class="num-col">KD K值</th>
              <th scope="col" class="num-col">20日RS%</th>
              <th scope="col" class="num-col">當日寬度%</th>
            </tr>
          </thead>
          <tbody id="scan-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<footer class="site-footer">
  台灣股市波段高低點量化研究與實證儀表板 ｜ 資料口徑：未還原現貨 OHLCV（對齊看盤軟體價格）｜ 本工具僅供量化研究與歷史統計驗證，不構成任何投資建議 ｜ <strong>開發者：Thomas</strong>
</footer>

<script id="dashboard-data" type="application/json">__DASHBOARD_DATA_JSON__</script>
<script>
(() => {
  "use strict";

  const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
  const embeddedSet = new Set(DATA.meta.embeddedCodes || []);
  const symbolMap = new Map();
  DATA.symbols.forEach((s) => symbolMap.set(s.code, s));
  const BREADTH_MAP = DATA.breadthMap || {};

  // 新 K 棒索引：[0:date, 1:o, 2:h, 3:l, 4:c, 5:v, 6:ma5, 7:ma20, 8:ma60, 9:rsi14, 10:kd_k, 11:kd_d, 12:bias20, 13:vol_r, 14:bb_b, 15:gt_atr, 16:ex_div, 17:rs20]
  function getBreadth(dateStr, idx) {
    const arr = BREADTH_MAP[dateStr];
    return arr ? arr[idx] : null;
  }

  const state = {
    activeCode: symbolMap.has("^TWII") ? "^TWII" : DATA.symbols[0]?.code,
    viewBars: 740,
    endIdx: -1, // -1 表示自動貼齊最後一根
    subpane: "breadth",
    showMA: true,
    showGT: true,
    showLow: true,
    showHigh: true,
    useSandbox: false,
    hoverIdx: -1,
    dragging: false,
    dragStartX: 0,
    dragStartEnd: 0,
    sandbox: { bPanic: 25, bHot: 75, rsiOs: 34, rsiOb: 68, cooldown: 10 },
  };

  function getCSSVar(name, fallback) {
    const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
  }

  function showAlert(msg) {
    const box = document.getElementById("alert-box");
    if (!msg) {
      box.hidden = true;
      box.textContent = "";
    } else {
      box.hidden = false;
      box.textContent = msg;
    }
  }

  function fmt(val, digits = 2) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return "—";
    return Number(val).toFixed(digits);
  }

  // 主題切換
  const themeBtn = document.getElementById("theme-toggle-btn");
  themeBtn.addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const isDark = curr ? curr === "dark" : prefersDark;
    document.documentElement.setAttribute("data-theme", isDark ? "light" : "dark");
    drawAllVisibleCharts();
  });

  // 初始化頁首與 KPI 卡
  function renderHeaderAndKPIs() {
    const m = DATA.meta;
    const b = DATA.latestBreadth;
    document.getElementById("meta-subtitle").textContent =
      `樣本池：加權＋櫃買＋${m.stockCount} 檔上市櫃普通股 ｜ 研究區間：${m.studyStart} ～ ${m.latestDate}（IS 探勘至 ${m.inSampleEnd} / OOS 驗證自 ${m.oosStart}）`;

    const oosLow = DATA.summaryByGroup.OOS_STOCKS_ATR.L_ALL;
    const oosHigh = DATA.summaryByGroup.OOS_STOCKS_ATR.H_ALL;
    const idxLow = DATA.summaryByGroup.FULL_INDICES_ATR.L_ALL;
    const idxHigh = DATA.summaryByGroup.FULL_INDICES_ATR.H_ALL;

    const cards = [
      {
        label: "OOS 低點聯集命中率",
        val: `${oosLow.hit_rate_pct}%`,
        sub: `Lift ${oosLow.lift}x ｜ 誤差中位數 ${oosLow.median_price_err_pct}% ｜ 延遲 ${oosLow.median_lag_days} 日`,
        cls: "text-up",
      },
      {
        label: "OOS 高點聯集命中率",
        val: `${oosHigh.hit_rate_pct}%`,
        sub: `Lift ${oosHigh.lift}x ｜ 誤差中位數 ${oosHigh.median_price_err_pct}% ｜ 延遲 ${oosHigh.median_lag_days} 日`,
        cls: "text-dn",
      },
      {
        label: "大盤雙指數全期命中率",
        val: `低 ${idxLow.hit_rate_pct}% / 高 ${idxHigh.hit_rate_pct}%`,
        sub: `加權＋櫃買（低 ${idxLow.hits}/${idxLow.signals}、高 ${idxHigh.hits}/${idxHigh.signals}）`,
        cls: "text-accent",
      },
      {
        label: "最新大盤市場寬度 (20MA)",
        val: `${fmt(b.breadth_ma20, 1)}%`,
        sub: `站上 60MA：${fmt(b.breadth_ma60, 1)}% ｜ 加權 ${fmt(b.taiex_close, 0)}`,
        cls: Number(b.breadth_ma20) <= 28 ? "text-up" : Number(b.breadth_ma20) >= 72 ? "text-dn" : "",
      },
      {
        label: "近 10 日觸發訊號數",
        val: `${DATA.latestSignals.length} 筆`,
        sub: `低點 ${DATA.latestSignals.filter((r) => r.direction === "LOW").length} / 高點 ${DATA.latestSignals.filter((r) => r.direction === "HIGH").length}`,
        cls: "",
      },
    ];

    const strip = document.getElementById("kpi-strip");
    strip.innerHTML = cards
      .map(
        (c) => `<div class="kpi-card">
          <div class="kpi-label">${c.label}</div>
          <div class="kpi-val num ${c.cls}">${c.val}</div>
          <div class="kpi-sub num">${c.sub}</div>
        </div>`
      )
      .join("");
  }

  // 分頁切換
  const tabs = [...document.querySelectorAll('#main-tablist [role="tab"]')];
  const panels = [...document.querySelectorAll('main [role="tabpanel"]')];

  function activateTab(tabEl) {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tabEl)));
    panels.forEach((p) => {
      p.hidden = p.getAttribute("aria-labelledby") !== tabEl.id;
    });
    tabEl.scrollIntoView({ block: "nearest", inline: "nearest" });
    drawAllVisibleCharts();
  }

  tabs.forEach((t) => {
    t.addEventListener("click", () => activateTab(t));
    t.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(t);
      if (e.key === "ArrowRight") {
        e.preventDefault();
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        activateTab(next);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        activateTab(prev);
      }
    });
  });

  // 標的選單與搜尋
  function populateSymbolSelect(filterText = "") {
    const sel = document.getElementById("symbol-select");
    const kw = filterText.trim().toLowerCase();
    const prev = state.activeCode;
    const list = [...symbolMap.values()].filter(
      (s) => !kw || s.code.toLowerCase().includes(kw) || s.name.toLowerCase().includes(kw)
    );
    sel.innerHTML = list
      .map((s) => `<option value="${s.code}">${s.code} ${s.name}${s.market === "INDEX" ? " [指數]" : s.market === "CSV" ? " [匯入]" : ""}</option>`)
      .join("");
    if (list.some((s) => s.code === prev)) {
      sel.value = prev;
    } else if (list.length > 0) {
      sel.value = list[0].code;
      state.activeCode = list[0].code;
    }
  }

  // 沙盒動態訊號計算
  function applyCooldownJS(rawIndices, cooldown) {
    const out = [];
    let last = -cooldown - 10;
    for (const i of rawIndices) {
      if (i - last > cooldown) {
        out.push(i);
        last = i;
      }
    }
    return out;
  }

  function computeSandboxSignals(sym) {
    const bars = sym.bars;
    const p = state.sandbox;
    const biasScale = sym.isIndex ? 0.45 : 1.0;
    const rawLow = [];
    const rawHigh = [];
    for (let i = 5; i < bars.length; i++) {
      const b = bars[i];
      const bp = bars[i - 1];
      const c = b[4], o = b[1], ma5 = b[6], rsi = b[9], k = b[10], d = b[11], bias = b[12], vr = b[13], bb = b[14];
      if (c === null || ma5 === null) continue;
      let minB20 = 100, maxB20 = 0, minRsi = 100, maxRsi = 0, minBias = 999, maxBias = -999;
      for (let j = i - 4; j <= i; j++) {
        const bj20 = getBreadth(bars[j][0], 0);
        if (bj20 !== null) { minB20 = Math.min(minB20, bj20); maxB20 = Math.max(maxB20, bj20); }
        if (bars[j][9] !== null) { minRsi = Math.min(minRsi, bars[j][9]); maxRsi = Math.max(maxRsi, bars[j][9]); }
        if (bars[j][12] !== null) { minBias = Math.min(minBias, bars[j][12]); maxBias = Math.max(maxBias, bars[j][12]); }
      }
      const reclaim5 = c > ma5 && bp[4] !== null && bp[6] !== null && bp[4] <= bp[6];
      const break5 = c < ma5 && bp[4] !== null && bp[6] !== null && bp[4] >= bp[6];
      const kdGold = k !== null && d !== null && bp[10] !== null && bp[11] !== null && k > d && bp[10] <= bp[11];
      const kdDead = k !== null && d !== null && bp[10] !== null && bp[11] !== null && k < d && bp[10] >= bp[11];
      const bullBar = c > o && c > bp[4] && (reclaim5 || kdGold || c > bp[2]);
      const bearBar = c < o && c < bp[4] && (break5 || kdDead || c < bp[3]);

      const panicHit = sym.market === "CSV" ? minBias <= -7 : (minB20 <= p.bPanic && (minRsi <= p.rsiOs + 4 || minBias <= -5 * biasScale));
      const osHit = (minRsi <= p.rsiOs && (bb === null || bb <= 0.25)) || (vr !== null && vr >= 1.5 && minBias <= -8 * biasScale);
      if ((panicHit || osHit) && (bullBar || (kdGold && k < 32)) && b[16] === 0) {
        rawLow.push(i);
      }

      const hotHit = sym.market === "CSV" ? maxBias >= 8 : (maxB20 >= p.bHot && (maxRsi >= p.rsiOb - 4 || maxBias >= 5 * biasScale));
      const obHit = (maxRsi >= p.rsiOb && (bb === null || bb >= 0.75)) || (vr !== null && vr >= 1.6 && maxBias >= 10 * biasScale);
      if ((hotHit || obHit) && (bearBar || (kdDead && k > 68))) {
        rawHigh.push(i);
      }
    }
    return {
      low: applyCooldownJS(rawLow, p.cooldown),
      high: applyCooldownJS(rawHigh, p.cooldown),
    };
  }

  function getActiveSignals(sym) {
    if (state.useSandbox || sym.market === "CSV") {
      return computeSandboxSignals(sym);
    }
    const lowSet = new Set();
    const highSet = new Set();
    ["L1", "L2", "L3"].forEach((k) => (sym.signals[k] || []).forEach((i) => lowSet.add(i)));
    ["H1", "H2", "H3"].forEach((k) => (sym.signals[k] || []).forEach((i) => highSet.add(i)));
    return {
      low: applyCooldownJS([...lowSet].sort((a, b) => a - b), state.sandbox.cooldown),
      high: applyCooldownJS([...highSet].sort((a, b) => a - b), state.sandbox.cooldown),
    };
  }

  function evaluateSymbolQuick(sym, sigs) {
    const bars = sym.bars;
    const lowPiv = [], highPiv = [];
    for (let i = 0; i < bars.length; i++) {
      if (bars[i][15] === 1) lowPiv.push(i);
      if (bars[i][15] === -1) highPiv.push(i);
    }
    function evalSide(indices, pivs, isLow) {
      let hits = 0;
      const errs = [], lags = [];
      for (const s of indices) {
        let best = -1, bestAbs = 99999;
        for (const pv of pivs) {
          const lag = s - pv;
          if (lag >= -3 && lag <= 10 && Math.abs(lag) < bestAbs) {
            bestAbs = Math.abs(lag);
            best = pv;
          }
        }
        if (best >= 0) {
          hits++;
          lags.push(s - best);
          const pPx = isLow ? bars[best][3] : bars[best][2];
          const err = isLow ? ((bars[s][4] - pPx) / pPx) * 100 : ((pPx - bars[s][4]) / pPx) * 100;
          errs.push(err);
        }
      }
      errs.sort((a, b) => a - b);
      lags.sort((a, b) => a - b);
      const med = (arr) => (arr.length ? arr[Math.floor(arr.length / 2)] : 0);
      return {
        n: indices.length,
        hits,
        rate: indices.length ? ((hits / indices.length) * 100).toFixed(1) : "0.0",
        err: med(errs).toFixed(2),
        lag: med(lags).toFixed(1),
      };
    }
    const l = evalSide(sigs.low, lowPiv, true);
    const h = evalSide(sigs.high, highPiv, false);
    const el = document.getElementById("sandbox-stats");
    el.innerHTML =
      `<span>當前標的 <strong>${sym.code} ${sym.name}</strong>：</span>` +
      `<span class="text-up">低點訊號 <strong>${l.hits}/${l.n}</strong>（命中率 ${l.rate}%｜誤差中位數 ${l.err}%｜延遲 ${l.lag} 日）</span>` +
      `<span class="text-dn">高點訊號 <strong>${h.hits}/${h.n}</strong>（命中率 ${h.rate}%｜誤差中位數 ${h.err}%｜延遲 ${h.lag} 日）</span>` +
      `<span>模式：${state.useSandbox || sym.market === "CSV" ? "即時沙盒參數" : "研究定案參數 (L1-L3 / H1-H3)"}</span>`;
  }

  function resizeCanvasHiDPI(canvas, cssHeight) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(280, Math.floor(canvas.parentElement.clientWidth || 800));
    canvas.style.width = `${w}px`;
    canvas.style.height = `${cssHeight}px`;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(cssHeight * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h: cssHeight };
  }

  function getVisibleSlice(sym) {
    const n = sym.bars.length;
    const end = state.endIdx < 0 || state.endIdx >= n ? n - 1 : Math.max(20, state.endIdx);
    const count = state.viewBars <= 0 ? n : Math.min(n, Math.max(40, state.viewBars));
    const start = Math.max(0, end - count + 1);
    return { start, end: Math.max(start, end) };
  }

  function drawMainAndSubCharts() {
    const panel = document.getElementById("panel-chart");
    if (panel.hidden) return;
    const sym = symbolMap.get(state.activeCode);
    if (!sym || !sym.bars.length) return;

    const sigs = getActiveSignals(sym);
    evaluateSymbolQuick(sym, sigs);
    const lowSet = new Set(sigs.low);
    const highSet = new Set(sigs.high);

    const { start, end } = getVisibleSlice(sym);
    const visibleCount = end - start + 1;
    const padL = 28, padR = 68, padT = 20, padB = 26;

    const mainCanvas = document.getElementById("main-chart-canvas");
    const subCanvas = document.getElementById("sub-chart-canvas");
    const { ctx, w, h } = resizeCanvasHiDPI(mainCanvas, 430);
    const { ctx: sctx, w: sw, h: sh } = resizeCanvasHiDPI(subCanvas, 170);

    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const cBg = getCSSVar("--surface", "#ffffff");
    const cGrid = getCSSVar("--border", "#d5dce6");
    const cText = getCSSVar("--muted", "#526277");
    const cUp = getCSSVar("--tw-up", "#c62828");
    const cDn = getCSSVar("--tw-dn", "#166534");
    const cGtL = getCSSVar("--gt-low", "#b45309");
    const cGtH = getCSSVar("--gt-high", "#1d4ed8");
    const cAccent = getCSSVar("--accent", "#0f4c81");

    // 背景
    ctx.fillStyle = cBg;
    ctx.fillRect(0, 0, w, h);

    // 計算價格範圍
    let minP = Infinity, maxP = -Infinity;
    for (let i = start; i <= end; i++) {
      const b = sym.bars[i];
      if (b[3] < minP) minP = b[3];
      if (b[2] > maxP) maxP = b[2];
    }
    if (!Number.isFinite(minP) || maxP <= minP) { minP = 0; maxP = 100; }
    const padP = (maxP - minP) * 0.08;
    minP -= padP;
    maxP += padP;

    const xOf = (i) => padL + ((i - start + 0.5) / visibleCount) * plotW;
    const yOf = (p) => padT + ((maxP - p) / (maxP - minP)) * plotH;

    // 水平格線與價格軸
    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.font = "11px " + getCSSVar("--font-num", "monospace");
    ctx.fillStyle = cText;
    ctx.textAlign = "left";
    for (let g = 0; g <= 5; g++) {
      const val = minP + ((maxP - minP) * g) / 5;
      const y = yOf(val);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillText(val >= 1000 ? val.toFixed(0) : val.toFixed(1), w - padR + 6, y + 4);
    }

    // 日期 X 軸刻度
    ctx.textAlign = "center";
    const stepX = Math.max(1, Math.floor(visibleCount / 7));
    for (let i = start; i <= end; i += stepX) {
      const x = xOf(i);
      ctx.fillText(sym.bars[i][0].slice(0, 7), x, h - 8);
    }

    // K 線繪製
    const bodyW = Math.max(1.2, Math.min(9, (plotW / visibleCount) * 0.68));
    for (let i = start; i <= end; i++) {
      const b = sym.bars[i];
      const x = xOf(i);
      const isUp = b[4] >= b[1];
      const col = isUp ? cUp : cDn;
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, yOf(b[2]));
      ctx.lineTo(x, yOf(b[3]));
      ctx.stroke();
      const yO = yOf(b[1]), yC = yOf(b[4]);
      const rectY = Math.min(yO, yC);
      const rectH = Math.max(1, Math.abs(yC - yO));
      ctx.fillRect(x - bodyW / 2, rectY, bodyW, rectH);
    }

    // 均線 MA5 / MA20 / MA60
    if (state.showMA) {
      const maDefs = [
        [6, "#e67e22"],
        [7, cAccent],
        [8, "#7f8c8d"],
      ];
      for (const [colIdx, color] of maDefs) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        let started = false;
        for (let i = start; i <= end; i++) {
          const val = sym.bars[i][colIdx];
          if (val === null) continue;
          const x = xOf(i), y = yOf(val);
          if (!started) { ctx.moveTo(x, y); started = true; }
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    // Ground Truth 真實波段高低點（菱形標記）
    if (state.showGT) {
      for (let i = start; i <= end; i++) {
        const gt = sym.bars[i][15];
        if (gt === 0) continue;
        const x = xOf(i);
        const y = gt === 1 ? yOf(sym.bars[i][3]) + 10 : yOf(sym.bars[i][2]) - 10;
        ctx.fillStyle = gt === 1 ? cGtL : cGtH;
        ctx.beginPath();
        ctx.moveTo(x, y - 5);
        ctx.lineTo(x + 5, y);
        ctx.lineTo(x, y + 5);
        ctx.lineTo(x - 5, y);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 偵測訊號箭頭（三角形）
    if (state.showLow) {
      ctx.fillStyle = cUp;
      for (let i = start; i <= end; i++) {
        if (!lowSet.has(i)) continue;
        const x = xOf(i);
        const y = yOf(sym.bars[i][3]) + 20;
        ctx.beginPath();
        ctx.moveTo(x, y - 6);
        ctx.lineTo(x - 5, y + 4);
        ctx.lineTo(x + 5, y + 4);
        ctx.closePath();
        ctx.fill();
      }
    }
    if (state.showHigh) {
      ctx.fillStyle = cDn;
      for (let i = start; i <= end; i++) {
        if (!highSet.has(i)) continue;
        const x = xOf(i);
        const y = yOf(sym.bars[i][2]) - 20;
        ctx.beginPath();
        ctx.moveTo(x, y + 6);
        ctx.lineTo(x - 5, y - 4);
        ctx.lineTo(x + 5, y - 4);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 副圖繪製
    sctx.fillStyle = cBg;
    sctx.fillRect(0, 0, sw, sh);
    const sPadT = 16, sPadB = 20;
    const sPlotH = sh - sPadT - sPadB;
    sctx.font = "11px " + getCSSVar("--font-num", "monospace");

    if (state.subpane === "breadth") {
      const syOf = (v) => sPadT + ((100 - v) / 100) * sPlotH;
      // 恐慌/過熱區間底色
      sctx.fillStyle = getCSSVar("--tw-up-soft", "#fdeaea");
      sctx.fillRect(padL, syOf(state.sandbox.bPanic), plotW, syOf(0) - syOf(state.sandbox.bPanic));
      sctx.fillStyle = getCSSVar("--tw-dn-soft", "#e7f6ec");
      sctx.fillRect(padL, syOf(100), plotW, syOf(state.sandbox.bHot) - syOf(100));

      sctx.strokeStyle = cGrid;
      sctx.fillStyle = cText;
      sctx.textAlign = "left";
      [0, 25, 50, 75, 100].forEach((lv) => {
        const y = syOf(lv);
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}%`, sw - padR + 6, y + 4);
      });

      [[0, cAccent], [1, "#e67e22"]].forEach(([bIdx, col]) => {
        sctx.strokeStyle = col;
        sctx.lineWidth = 1.6;
        sctx.beginPath();
        let started = false;
        for (let i = start; i <= end; i++) {
          const val = getBreadth(sym.bars[i][0], bIdx);
          if (val === null) continue;
          const x = xOf(i), y = syOf(val);
          if (!started) { sctx.moveTo(x, y); started = true; } else sctx.lineTo(x, y);
        }
        sctx.stroke();
      });
      sctx.fillStyle = cText;
      sctx.fillText("藍：180檔站上20MA% ｜ 橘：站上60MA%（紅底=恐慌區／綠底=過熱區）", padL + 4, 12);
    } else if (state.subpane === "osc") {
      const syOf = (v) => sPadT + ((100 - v) / 100) * sPlotH;
      sctx.strokeStyle = cGrid; sctx.fillStyle = cText; sctx.textAlign = "left";
      [20, 30, 50, 70, 80].forEach((lv) => {
        const y = syOf(lv);
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}`, sw - padR + 6, y + 4);
      });
      [[9, cAccent], [10, cUp], [11, cDn]].forEach(([idx, col]) => {
        sctx.strokeStyle = col; sctx.lineWidth = idx === 9 ? 1.7 : 1.2;
        sctx.beginPath(); let st = false;
        for (let i = start; i <= end; i++) {
          const v = sym.bars[i][idx]; if (v === null) continue;
          const x = xOf(i), y = syOf(v);
          if (!st) { sctx.moveTo(x, y); st = true; } else sctx.lineTo(x, y);
        }
        sctx.stroke();
      });
      sctx.fillStyle = cText;
      sctx.fillText("藍：RSI(14) ｜ 紅：KD K值 ｜ 綠：KD D值", padL + 4, 12);
    } else {
      let maxAbs = 10;
      for (let i = start; i <= end; i++) {
        if (sym.bars[i][12] !== null) maxAbs = Math.max(maxAbs, Math.abs(sym.bars[i][12]));
      }
      maxAbs = Math.ceil(maxAbs * 1.15);
      const syOf = (v) => sPadT + ((maxAbs - v) / (2 * maxAbs)) * sPlotH;
      sctx.strokeStyle = cGrid; sctx.fillStyle = cText; sctx.textAlign = "left";
      [-maxAbs, 0, maxAbs].forEach((lv) => {
        const y = syOf(lv);
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}%`, sw - padR + 6, y + 4);
      });
      const y0 = syOf(0);
      for (let i = start; i <= end; i++) {
        const v = sym.bars[i][12]; if (v === null) continue;
        const x = xOf(i), y = syOf(v);
        sctx.fillStyle = v >= 0 ? cUp : cDn;
        sctx.fillRect(x - bodyW / 2, Math.min(y0, y), bodyW, Math.max(1, Math.abs(y - y0)));
      }
      sctx.fillStyle = cText;
      sctx.fillText("20MA 乖離率 (%)（紅=正乖離／綠=負乖離）", padL + 4, 12);
    }

    // 十字準線
    if (state.hoverIdx >= start && state.hoverIdx <= end) {
      const hx = xOf(state.hoverIdx);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = cText;
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, h - padB); ctx.stroke();
      ctx.restore();
      sctx.save();
      sctx.setLineDash([4, 4]);
      sctx.strokeStyle = cText;
      sctx.beginPath(); sctx.moveTo(hx, sPadT); sctx.lineTo(hx, sh - sPadB); sctx.stroke();
      sctx.restore();

      const b = sym.bars[state.hoverIdx];
      const tags = [];
      if (b[15] === 1) tags.push("★真實低點");
      if (b[15] === -1) tags.push("★真實高點");
      if (lowSet.has(state.hoverIdx)) tags.push("▲偵測低訊號");
      if (highSet.has(state.hoverIdx)) tags.push("▼偵測高訊號");
      if (b[16] === 1) tags.push("除息日");
      const b20v = getBreadth(b[0], 0);
      document.getElementById("crosshair-readout").textContent =
        `${b[0]} ｜ 開 ${fmt(b[1])} 高 ${fmt(b[2])} 低 ${fmt(b[3])} 收 ${fmt(b[4])} ｜ MA20 ${fmt(b[7])} ｜ 乖離 ${fmt(b[12])}% ｜ RSI ${fmt(b[9], 1)} ｜ K ${fmt(b[10], 1)} ｜ 寬度20MA ${fmt(b20v, 1)}% ${tags.length ? "｜ " + tags.join(" ") : ""}`;
    }

    // 儲存座標反查供滑鼠互動
    mainCanvas._meta = { start, end, padL, plotW, visibleCount };
    subCanvas._meta = { start, end, padL, plotW, visibleCount };
  }

  function bindCanvasInteractions(canvas) {
    canvas.addEventListener("mousemove", (e) => {
      const m = canvas._meta;
      const sym = symbolMap.get(state.activeCode);
      if (!m || !sym) return;
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      if (state.dragging) {
        const dx = x - state.dragStartX;
        const barShift = Math.round((dx / m.plotW) * m.visibleCount);
        state.endIdx = Math.min(sym.bars.length - 1, Math.max(40, state.dragStartEnd - barShift));
        drawMainAndSubCharts();
        return;
      }
      const frac = (x - m.padL) / m.plotW;
      if (frac >= 0 && frac <= 1) {
        state.hoverIdx = Math.min(m.end, Math.max(m.start, Math.floor(m.start + frac * m.visibleCount)));
        drawMainAndSubCharts();
      }
    });
    canvas.addEventListener("mousedown", (e) => {
      const sym = symbolMap.get(state.activeCode);
      if (!sym) return;
      state.dragging = true;
      state.dragStartX = e.clientX - canvas.getBoundingClientRect().left;
      state.dragStartEnd = state.endIdx < 0 ? sym.bars.length - 1 : state.endIdx;
    });
    window.addEventListener("mouseup", () => { state.dragging = false; });
    canvas.addEventListener("mouseleave", () => {
      state.hoverIdx = -1;
      drawMainAndSubCharts();
    });
    // 滾輪縮放僅綁定於 canvas，絕不阻擋頁面其他輸入框或全域捲動
    canvas.addEventListener("wheel", (e) => {
      const sym = symbolMap.get(state.activeCode);
      if (!sym) return;
      e.preventDefault();
      const curr = state.viewBars <= 0 ? sym.bars.length : state.viewBars;
      const next = e.deltaY > 0 ? Math.min(sym.bars.length, Math.round(curr * 1.18)) : Math.max(50, Math.round(curr * 0.84));
      state.viewBars = next;
      document.querySelectorAll(".tf-btn").forEach((b) => b.classList.remove("active"));
      drawMainAndSubCharts();
    }, { passive: false });
  }

  // CSV 匯入解析（含完整防呆與友善提示）
  function parseCSVText(text, fileName) {
    const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (lines.length < 30) {
      throw new Error("CSV 有效資料列少於 30 筆，無法計算均線與波段轉折。");
    }
    const header = lines[0].split(",").map((s) => s.replace(/"/g, "").trim().toLowerCase());
    const findIdx = (keys) => header.findIndex((h) => keys.some((k) => h === k || h.includes(k)));
    const iD = findIdx(["date", "日期"]);
    const iO = findIdx(["open", "開盤"]);
    const iH = findIdx(["high", "最高"]);
    const iL = findIdx(["low", "最低"]);
    const iC = findIdx(["close", "收盤"]);
    const iV = findIdx(["volume", "成交量", "vol"]);
    if (iD < 0 || iO < 0 || iH < 0 || iL < 0 || iC < 0) {
      throw new Error("CSV 標題列缺少必要欄位（需包含 Date/日期, Open/開盤, High/最高, Low/最低, Close/收盤）。");
    }
    const raw = [];
    for (let k = 1; k < lines.length; k++) {
      const cols = lines[k].split(",").map((s) => s.replace(/"/g, "").trim());
      if (cols.length <= Math.max(iD, iO, iH, iL, iC)) continue;
      let dt = cols[iD].replace(/\//g, "-");
      const parts = dt.split("-");
      if (parts.length === 3) {
        let y = parseInt(parts[0], 10);
        if (y < 1900) y += 1911;
        dt = `${y}-${String(parts[1]).padStart(2, "0")}-${String(parts[2]).padStart(2, "0")}`;
      }
      const o = parseFloat(cols[iO].replace(/,/g, ""));
      const h = parseFloat(cols[iH].replace(/,/g, ""));
      const l = parseFloat(cols[iL].replace(/,/g, ""));
      const c = parseFloat(cols[iC].replace(/,/g, ""));
      const v = iV >= 0 ? (parseFloat(cols[iV].replace(/,/g, "")) || 0) : 0;
      if (!Number.isFinite(o) || !Number.isFinite(h) || !Number.isFinite(l) || !Number.isFinite(c) || c <= 0 || h < l) continue;
      raw.push([dt, o, h, l, c, v]);
    }
    if (raw.length < 30) {
      throw new Error("解析後有效 K 線筆數少於 30 筆，請確認數值格式與欄位順序。");
    }
    raw.sort((a, b) => a[0].localeCompare(b[0]));

    // 計算基礎指標 + ATR ZigZag
    const n = raw.length;
    const bars = [];
    let kPrev = 50, dPrev = 50, avgG = 0, avgL = 0, atr = 0;
    for (let i = 0; i < n; i++) {
      const [dt, o, h, l, c, v] = raw[i];
      const sma = (p) => {
        if (i + 1 < p) return null;
        let s = 0; for (let j = i - p + 1; j <= i; j++) s += raw[j][4];
        return s / p;
      };
      const ma5 = sma(5), ma20 = sma(20), ma60 = sma(60);
      const bias20 = ma20 ? ((c / ma20 - 1) * 100) : null;
      const tr = i === 0 ? (h - l) : Math.max(h - l, Math.abs(h - raw[i - 1][4]), Math.abs(l - raw[i - 1][4]));
      atr = i === 0 ? tr : (atr * 13 + tr) / 14;
      let rsi = 50;
      if (i > 0) {
        const ch = c - raw[i - 1][4];
        const g = Math.max(ch, 0), ls = Math.max(-ch, 0);
        if (i <= 14) { avgG += g / 14; avgL += ls / 14; }
        else { avgG = (avgG * 13 + g) / 14; avgL = (avgL * 13 + ls) / 14; }
        rsi = avgL === 0 ? (avgG > 0 ? 100 : 50) : 100 - 100 / (1 + avgG / avgL);
      }
      let l9 = Infinity, h9 = -Infinity;
      for (let j = Math.max(0, i - 8); j <= i; j++) { l9 = Math.min(l9, raw[j][3]); h9 = Math.max(h9, raw[j][2]); }
      const rsv = h9 > l9 ? ((c - l9) / (h9 - l9)) * 100 : 50;
      const kCurr = (2 / 3) * kPrev + (1 / 3) * rsv;
      const dCurr = (2 / 3) * dPrev + (1 / 3) * kCurr;
      kPrev = kCurr; dPrev = dCurr;

      let vSum = 0, vCnt = 0;
      for (let j = Math.max(0, i - 19); j <= i; j++) { vSum += raw[j][5]; vCnt++; }
      const vr = vCnt && vSum > 0 ? v / (vSum / vCnt) : 1;
      let bbB = null;
      if (ma20 !== null) {
        let sq = 0; for (let j = i - 19; j <= i; j++) sq += (raw[j][4] - ma20) ** 2;
        const sd = Math.sqrt(sq / 20);
        if (sd > 0) bbB = (c - (ma20 - 2 * sd)) / (4 * sd);
      }
      bars.push([dt, o, h, l, c, v, ma5, ma20, ma60, rsi, kCurr, dCurr, bias20, vr, bbB, 0, 0, 0]);
    }
    // 簡易 ZigZag 標註供匯入個股比對
    let trend = 0, hiI = 0, hiP = bars[0][2], loI = 0, loP = bars[0][3], lastIdx = 0;
    for (let i = 1; i < n; i++) {
      const h = bars[i][2], l = bars[i][3];
      if (trend === 0) {
        if (h > hiP) { hiP = h; hiI = i; }
        if (l < loP) { loP = l; loI = i; }
        if (h - loP >= loP * 0.12) { bars[loI][15] = 1; lastIdx = loI; trend = 1; hiI = i; hiP = h; }
        else if (hiP - l >= hiP * 0.12) { bars[hiI][15] = -1; lastIdx = hiI; trend = -1; loI = i; loP = l; }
      } else if (trend === 1) {
        if (h > hiP) { hiP = h; hiI = i; }
        if (hiP - l >= hiP * 0.12 && hiI - lastIdx >= 7) { bars[hiI][15] = -1; lastIdx = hiI; trend = -1; loI = i; loP = l; }
      } else {
        if (l < loP) { loP = l; loI = i; }
        if (h - loP >= loP * 0.12 && loI - lastIdx >= 7) { bars[loI][15] = 1; lastIdx = loI; trend = 1; hiI = i; hiP = h; }
      }
    }
    const cleanName = fileName.replace(/\.csv$/i, "").slice(0, 18);
    return { code: `CSV_${cleanName}`, name: cleanName, market: "CSV", isIndex: false, signals: {}, bars };
  }

  // 分頁 2：實戰條件卡、誤差／延遲分布直方圖與穩健性對照表
  function renderSetupsTab() {
    const grid = document.getElementById("setup-cards-grid");
    grid.innerHTML = DATA.setupDefs
      .map((s) => {
        const isLow = s.direction === "LOW";
        const o = s.out_of_sample;
        const ins = s.in_sample;
        const idx = s.full_indices;
        return `<article class="setup-card ${isLow ? "low-card" : "high-card"}">
          <div class="setup-title-row">
            <h3 style="margin:0;font-size:1rem;">${s.id}｜${s.name}</h3>
            <span class="setup-badge ${isLow ? "badge-low" : "badge-high"}">${isLow ? "波段低點" : "波段高點"}</span>
          </div>
          <p style="margin:0;font-size:0.84rem;color:var(--muted);">${s.summary}</p>
          <div class="setup-formula num">${s.formula_text}</div>
          <div class="setup-metrics-grid num">
            <div class="mini-stat"><div class="k">OOS 命中率 (IS)</div><div class="v ${isLow ? "text-up" : "text-dn"}">${o.hit_rate_pct}% <small style="color:var(--muted);font-weight:400">(${ins.hit_rate_pct}%)</small></div></div>
            <div class="mini-stat"><div class="k">OOS Lift 倍數</div><div class="v">${o.lift}x</div></div>
            <div class="mini-stat"><div class="k">價差誤差中位數</div><div class="v">${o.median_price_err_pct}%</div></div>
            <div class="mini-stat"><div class="k">延遲天數中位數</div><div class="v">${o.median_lag_days} 日</div></div>
            <div class="mini-stat"><div class="k">OOS 觸發次數</div><div class="v">${o.signals}</div></div>
            <div class="mini-stat"><div class="k">大盤全期命中率</div><div class="v">${idx.hit_rate_pct}%</div></div>
          </div>
        </article>`;
      })
      .join("");

    const robustBody = document.getElementById("robust-tbody");
    const g = DATA.summaryByGroup;
    robustBody.innerHTML = ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]
      .map((sid) => {
        const is = g.IS_STOCKS_ATR[sid];
        const a = g.OOS_STOCKS_ATR[sid];
        const pct = g.OOS_STOCKS_PCT[sid];
        const nx = g.OOS_STOCKS_ATR_NO_EXDIV[sid];
        const idx = g.FULL_INDICES_ATR[sid];
        const cls = sid.startsWith("L") ? "text-up" : "text-dn";
        return `<tr>
          <th scope="row" class="num ${cls}">${sid}</th>
          <td class="num num-col">${is.hit_rate_pct}%</td>
          <td class="num num-col"><strong>${a.hit_rate_pct}%</strong></td>
          <td class="num num-col">${pct.hit_rate_pct}%</td>
          <td class="num num-col">${nx.hit_rate_pct}%</td>
          <td class="num num-col">${a.lift}x</td>
          <td class="num num-col">${a.recall_pct}%</td>
          <td class="num num-col">${a.median_price_err_pct}%</td>
          <td class="num num-col">${a.median_lag_days} 日</td>
          <td class="num num-col">${a.false_alarm_adverse_median_pct}%</td>
          <td class="num num-col">${idx.hit_rate_pct}% (${idx.hits}/${idx.signals})</td>
        </tr>`;
      })
      .join("");
  }

  function drawHistogram(canvasId, values, bins, color, unitLabel) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || document.getElementById("panel-setups").hidden) return;
    const { ctx, w, h } = resizeCanvasHiDPI(canvas, 225);
    const cBg = getCSSVar("--surface", "#fff");
    const cGrid = getCSSVar("--border", "#d5dce6");
    const cText = getCSSVar("--muted", "#526277");
    ctx.fillStyle = cBg;
    ctx.fillRect(0, 0, w, h);

    if (!values || !values.length) {
      ctx.fillStyle = cText;
      ctx.font = "13px " + getCSSVar("--font-ui", "sans-serif");
      ctx.textAlign = "center";
      ctx.fillText("無足夠樣本", w / 2, h / 2);
      return;
    }

    const counts = bins.map(() => 0);
    for (const v of values) {
      for (let i = 0; i < bins.length; i++) {
        if (v >= bins[i].min && v < bins[i].max) { counts[i]++; break; }
      }
    }
    const maxC = Math.max(1, ...counts);
    const padL = 38, padR = 16, padT = 30, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB;
    const bw = pw / bins.length;

    ctx.strokeStyle = cGrid;
    ctx.font = "11px " + getCSSVar("--font-num", "monospace");
    ctx.fillStyle = cText;
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const y = padT + ph - (ph * g) / 3;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(`${Math.round((maxC * g) / 3)}`, padL - 6, y + 4);
    }

    ctx.textAlign = "center";
    bins.forEach((b, i) => {
      const bh = (counts[i] / maxC) * ph;
      const x = padL + i * bw + 3;
      const y = padT + ph - bh;
      ctx.fillStyle = color;
      ctx.fillRect(x, y, Math.max(2, bw - 6), bh);
      ctx.fillStyle = cText;
      ctx.fillText(b.label, padL + (i + 0.5) * bw, h - 14);
      if (counts[i] > 0) {
        ctx.fillText(`${((counts[i] / values.length) * 100).toFixed(0)}%`, padL + (i + 0.5) * bw, Math.max(12, y - 4));
      }
    });
    ctx.textAlign = "right";
    ctx.fillStyle = cText;
    ctx.fillText(`n=${values.length} (${unitLabel})`, w - padR, 13);
  }

  function drawDistributions() {
    const sid = document.getElementById("dist-setup-select").value;
    const dist = DATA.oosDistributions[sid] || { errors: [], lags: [] };
    const col = sid.startsWith("L") ? getCSSVar("--tw-up", "#c62828") : getCSSVar("--tw-dn", "#166534");
    const errBins = [
      { min: -999, max: 0, label: "<0%" },
      { min: 0, max: 2, label: "0-2%" },
      { min: 2, max: 4, label: "2-4%" },
      { min: 4, max: 6, label: "4-6%" },
      { min: 6, max: 9, label: "6-9%" },
      { min: 9, max: 14, label: "9-14%" },
      { min: 14, max: 999, label: "≥14%" },
    ];
    const lagBins = [
      { min: -3, max: -1, label: "-3~-2" },
      { min: -1, max: 1, label: "-1~0" },
      { min: 1, max: 3, label: "1~2" },
      { min: 3, max: 5, label: "3~4" },
      { min: 5, max: 7, label: "5~6" },
      { min: 7, max: 9, label: "7~8" },
      { min: 9, max: 11, label: "9~10" },
    ];
    drawHistogram("hist-error-canvas", dist.errors, errBins, col, "價差誤差");
    drawHistogram("hist-lag-canvas", dist.lags, lagBins, getCSSVar("--accent", "#0f4c81"), "延遲日");
  }

  // 分頁 3：可排序特徵探勘排行榜（依 Modern Web Guidance sortable-table 規範）
  const collator = new Intl.Collator("zh-Hant-TW", { numeric: true, sensitivity: "base" });

  function renderFeatureTable() {
    const dir = document.getElementById("feat-dir-filter").value;
    const tbody = document.getElementById("feat-tbody");
    const rows = DATA.featureDiscovery
      .filter((r) => dir === "ALL" || r.direction === dir)
      .slice()
      .sort((a, b) => Number(b.lift) - Number(a.lift));

    tbody.innerHTML = rows
      .map(
        (r) => `<tr>
          <td data-value="${r.direction}"><span class="setup-badge ${r.direction === "LOW" ? "badge-low" : "badge-high"}">${r.direction}</span></td>
          <th scope="row" class="num" data-value="${r.feature_id}">${r.feature_id}</th>
          <td data-value="${r.description}">${r.description}</td>
          <td class="num num-col" data-value="${r.signals}">${r.signals}</td>
          <td class="num num-col" data-value="${r.hit_rate_pct}">${r.hit_rate_pct}%</td>
          <td class="num num-col" data-value="${r.strict_hit_rate_pct}">${r.strict_hit_rate_pct}%</td>
          <td class="num num-col" data-value="${r.lift}"><strong>${r.lift}x</strong></td>
          <td class="num num-col" data-value="${r.median_price_err_pct}">${r.median_price_err_pct}%</td>
          <td class="num num-col" data-value="${r.median_lag_days}">${r.median_lag_days} 日</td>
          <td class="num num-col" data-value="${r.false_alarm_adverse_median_pct}">${r.false_alarm_adverse_median_pct}%</td>
        </tr>`
      )
      .join("");
  }

  function setupSortableFeatureTable() {
    const table = document.getElementById("feat-table");
    const tbody = document.getElementById("feat-tbody");
    const status = document.getElementById("feat-sort-live");

    function sortBy(button) {
      const th = button.closest("th");
      const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", dir);
      const idx = th.cellIndex;
      const type = th.dataset.type || "text";
      const factor = dir === "ascending" ? 1 : -1;
      const trs = [...tbody.rows];
      trs.sort((a, b) => {
        const va = a.cells[idx].dataset.value ?? a.cells[idx].textContent.trim();
        const vb = b.cells[idx].dataset.value ?? b.cells[idx].textContent.trim();
        return factor * (type === "number" ? Number(va) - Number(vb) : collator.compare(va, vb));
      });
      // 保留現有 DOM 節點重新排序（支援 moveBefore 與標準 appendChild 備援）
      for (const row of trs) {
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(row, null);
        else tbody.appendChild(row);
      }
      status.textContent = `已依 ${button.textContent.trim()} ${dir === "ascending" ? "遞增" : "遞減"} 排序，共 ${trs.length} 筆`;
    }

    table.addEventListener("command", (e) => {
      if (e.command === "--sort") sortBy(e.source);
    });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
        btn.addEventListener("click", () => sortBy(btn));
      }
    }
  }

  // 分頁 4：市場寬度儀表與最新訊號掃描表
  function renderScannerTab() {
    const b = DATA.latestBreadth;
    document.getElementById("breadth-gauges").innerHTML = [
      ["站上 20MA 比例", b.breadth_ma20, 100],
      ["站上 60MA 比例", b.breadth_ma60, 100],
      ["池內 RSI<30 超賣比例", b.breadth_rsi_lt30, 100],
      ["池內 RSI>70 過熱比例", b.breadth_rsi_gt70, 100],
    ]
      .map(
        ([label, val, max]) => `<div class="gauge-card">
          <div style="display:flex;justify-content:space-between;font-size:0.84rem;"><span>${label}</span><strong class="num">${fmt(val, 1)}%</strong></div>
          <progress max="${max}" value="${Number(val) || 0}">${fmt(val, 1)}%</progress>
        </div>`
      )
      .join("");

    renderScannerRows();
  }

  function renderScannerRows() {
    const dir = document.getElementById("scan-dir-filter").value;
    const kw = document.getElementById("scan-search").value.trim().toLowerCase();
    const list = DATA.latestSignals.filter(
      (r) => (dir === "ALL" || r.direction === dir) && (!kw || r.code.toLowerCase().includes(kw) || r.name.toLowerCase().includes(kw))
    );
    document.getElementById("scan-count").textContent = `符合條件：${list.length} 筆`;
    const tbody = document.getElementById("scan-tbody");
    tbody.innerHTML = list
      .map((r) => {
        const canJump = embeddedSet.has(r.code);
        const codeCell = canJump
          ? `<button type="button" class="stock-link num" data-jump="${r.code}">${r.code}</button>`
          : `<span class="num">${r.code}</span>`;
        const bClass = r.direction === "LOW" ? "badge-low" : "badge-high";
        return `<tr>
          <td class="num">${r.date}</td>
          <th scope="row">${codeCell}</th>
          <td>${r.name}</td>
          <td>${r.market}</td>
          <td><span class="setup-badge ${bClass}">${r.setup_id}</span></td>
          <td class="num num-col">${fmt(r.close)}</td>
          <td class="num num-col">${fmt(r.bias20)}%</td>
          <td class="num num-col">${fmt(r.rsi14, 1)}</td>
          <td class="num num-col">${fmt(r.kd_k, 1)}</td>
          <td class="num num-col">${fmt(r.rs_20d)}%</td>
          <td class="num num-col">${fmt(r.breadth_ma20, 1)}%</td>
        </tr>`;
      })
      .join("");
  }

  document.getElementById("scan-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-jump]");
    if (!btn) return;
    const code = btn.dataset.jump;
    if (symbolMap.has(code)) {
      state.activeCode = code;
      state.endIdx = -1;
      document.getElementById("symbol-filter").value = "";
      populateSymbolSelect("");
      document.getElementById("symbol-select").value = code;
      activateTab(document.getElementById("tab-chart"));
    }
  });

  function drawAllVisibleCharts() {
    drawMainAndSubCharts();
    drawDistributions();
  }

  // 事件綁定
  document.getElementById("symbol-filter").addEventListener("input", (e) => {
    populateSymbolSelect(e.target.value);
    state.endIdx = -1;
    drawMainAndSubCharts();
  });
  document.getElementById("symbol-select").addEventListener("change", (e) => {
    showAlert("");
    state.activeCode = e.target.value;
    state.endIdx = -1;
    drawMainAndSubCharts();
  });
  document.getElementById("subpane-select").addEventListener("change", (e) => {
    state.subpane = e.target.value;
    drawMainAndSubCharts();
  });
  document.querySelectorAll(".tf-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tf-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.viewBars = Number(btn.dataset.bars);
      state.endIdx = -1;
      drawMainAndSubCharts();
    });
  });

  [["chk-ma", "showMA"], ["chk-gt", "showGT"], ["chk-low", "showLow"], ["chk-high", "showHigh"], ["chk-sandbox", "useSandbox"]].forEach(([id, key]) => {
    document.getElementById(id).addEventListener("change", (e) => {
      state[key] = e.target.checked;
      drawMainAndSubCharts();
    });
  });

  [
    ["sld-b-panic", "val-b-panic", "bPanic"],
    ["sld-b-hot", "val-b-hot", "bHot"],
    ["sld-rsi-os", "val-rsi-os", "rsiOs"],
    ["sld-rsi-ob", "val-rsi-ob", "rsiOb"],
    ["sld-cooldown", "val-cooldown", "cooldown"],
  ].forEach(([sid, vid, key]) => {
    document.getElementById(sid).addEventListener("input", (e) => {
      const v = Number(e.target.value);
      state.sandbox[key] = v;
      document.getElementById(vid).textContent = String(v);
      state.useSandbox = true;
      document.getElementById("chk-sandbox").checked = true;
      drawMainAndSubCharts();
    });
  });

  document.getElementById("sandbox-reset-btn").addEventListener("click", () => {
    state.sandbox = { bPanic: 25, bHot: 75, rsiOs: 34, rsiOb: 68, cooldown: 10 };
    document.getElementById("sld-b-panic").value = 25; document.getElementById("val-b-panic").textContent = "25";
    document.getElementById("sld-b-hot").value = 75; document.getElementById("val-b-hot").textContent = "75";
    document.getElementById("sld-rsi-os").value = 34; document.getElementById("val-rsi-os").textContent = "34";
    document.getElementById("sld-rsi-ob").value = 68; document.getElementById("val-rsi-ob").textContent = "68";
    document.getElementById("sld-cooldown").value = 10; document.getElementById("val-cooldown").textContent = "10";
    state.useSandbox = false;
    document.getElementById("chk-sandbox").checked = false;
    drawMainAndSubCharts();
  });

  document.getElementById("csv-upload").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseCSVText(String(reader.result || ""), file.name);
        symbolMap.set(parsed.code, parsed);
        state.activeCode = parsed.code;
        state.endIdx = -1;
        state.viewBars = 0;
        populateSymbolSelect("");
        document.getElementById("symbol-select").value = parsed.code;
        showAlert("");
        drawMainAndSubCharts();
      } catch (err) {
        showAlert(`CSV 匯入失敗：${err.message || err}`);
      } finally {
        e.target.value = "";
      }
    };
    reader.onerror = () => showAlert("無法讀取選取的檔案，請確認檔案格式。");
    reader.readAsText(file, "utf-8");
  });

  document.getElementById("dist-setup-select").addEventListener("change", drawDistributions);
  document.getElementById("feat-dir-filter").addEventListener("change", renderFeatureTable);
  document.getElementById("scan-dir-filter").addEventListener("change", renderScannerRows);
  document.getElementById("scan-search").addEventListener("input", renderScannerRows);

  bindCanvasInteractions(document.getElementById("main-chart-canvas"));
  bindCanvasInteractions(document.getElementById("sub-chart-canvas"));

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(drawAllVisibleCharts, 120);
  });

  // 啟動渲染
  renderHeaderAndKPIs();
  populateSymbolSelect("");
  renderSetupsTab();
  renderFeatureTable();
  setupSortableFeatureTable();
  renderScannerTab();
  drawMainAndSubCharts();
})();
</script>
</body>
</html>
"""
