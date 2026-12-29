"""將量化研究結果與全部上市櫃個股近 5 年日線編譯為「極速秒開主頁 + 按需載入靜態分檔」之 GitHub Pages 互動儀表板。"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import (
    FULL_MARKET_CHART_START,
    OUTPUT_DIR,
    SIGNAL_COOLDOWN_BARS,
    SITE_DIR,
    STUDY_START_DATE,
)
from .evaluator import apply_cooldown
from .features import compute_symbol_features
from .labeling import label_swings
from .miner import eval_setup_mask

LOGGER = logging.getLogger(__name__)
SETUP_IDS = ["L1", "L2", "L3", "H1", "H2", "H3"]

_WORKER_BREADTH: Optional[pd.DataFrame] = None
_WORKER_PARAMS: Optional[Dict[str, Dict[str, float]]] = None
_WORKER_STOCKS_DIR: Optional[Path] = None


def _worker_init(breadth_df: pd.DataFrame, params_by_setup: Dict[str, Dict[str, float]], stocks_dir_str: str) -> None:
    global _WORKER_BREADTH, _WORKER_PARAMS, _WORKER_STOCKS_DIR
    _WORKER_BREADTH = breadth_df
    _WORKER_PARAMS = params_by_setup
    _WORKER_STOCKS_DIR = Path(stocks_dir_str)


def _process_one_non_core_stock(
    task: Tuple[str, str, str, pd.DataFrame],
) -> Optional[Tuple[str, str, str, List[Dict[str, object]], Optional[Dict[str, object]]]]:
    code, name, market, raw_df = task
    assert _WORKER_BREADTH is not None and _WORKER_PARAMS is not None and _WORKER_STOCKS_DIR is not None
    labeled, _ = label_swings(raw_df, is_index=False)
    feat_df = compute_symbol_features(labeled, _WORKER_BREADTH, is_index=False)
    smasks = {sid: eval_setup_mask(feat_df, sid, _WORKER_PARAMS[sid]) for sid in SETUP_IDS}
    sym_obj = _serialize_symbol_payload(code, name, market, feat_df, smasks, FULL_MARKET_CHART_START)
    if not sym_obj:
        return None
    out_json = json.dumps(_sanitize_obj(sym_obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (_WORKER_STOCKS_DIR / f"{code}.json").write_text(out_json, encoding="utf-8")
    recent = _extract_recent_signals_for_symbol(code, name, market, feat_df, smasks, lookback_days=10)
    return (code, name, market, recent, sym_obj if code == "2330" else None)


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


def _serialize_symbol_payload(
    code: str,
    name: str,
    market: str,
    df: pd.DataFrame,
    sig_masks: Dict[str, np.ndarray],
    chart_start: str,
) -> Optional[Dict[str, object]]:
    """將單一標的（指數 10 年或個股 5 年）轉為精簡前端 JSON 物件。"""
    mask_slice = (df["date"] >= chart_start).to_numpy()
    sub = df.loc[mask_slice].reset_index(drop=True)
    if sub.empty:
        return None

    cooled_sig: Dict[str, List[int]] = {}
    for sid in SETUP_IDS:
        full_cooled = apply_cooldown(sig_masks[sid], cooldown=SIGNAL_COOLDOWN_BARS)
        sub_cooled = full_cooled[mask_slice]
        cooled_sig[sid] = [int(i) for i in np.where(sub_cooled)[0]]

    # 精簡列陣列（18 欄，市場寬度抽離至共用 breadthMap）：
    # [0:date, 1:o, 2:h, 3:l, 4:c, 5:v, 6:ma5, 7:ma20, 8:ma60, 9:rsi14, 10:kd_k, 11:kd_d, 12:bias20, 13:vol_r, 14:bb_b, 15:gt_atr, 16:ex_div, 17:rs20]
    dates = sub["date"].astype(str).tolist()
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    vols = sub["volume"].to_numpy(dtype=float)
    ma5 = sub["ma5"].to_numpy(dtype=float)
    ma20 = sub["ma20"].to_numpy(dtype=float)
    ma60 = sub["ma60"].to_numpy(dtype=float)
    rsi14 = sub["rsi14"].to_numpy(dtype=float)
    kd_k = sub["kd_k"].to_numpy(dtype=float)
    kd_d = sub["kd_d"].to_numpy(dtype=float)
    bias20 = sub["bias20"].to_numpy(dtype=float)
    vol_r = sub["vol_ratio20"].to_numpy(dtype=float)
    bb_b = sub["bb_pct_b"].to_numpy(dtype=float)
    gt_atr = sub["gt_atr_type"].to_numpy(dtype=int)
    ex_div = sub["is_ex_div"].to_numpy(dtype=int)
    rs20 = sub["rs_20d"].to_numpy(dtype=float)

    bars: List[list] = []
    for i in range(len(sub)):
        bars.append(
            [
                dates[i],
                _clean_num(opens[i], 2),
                _clean_num(highs[i], 2),
                _clean_num(lows[i], 2),
                _clean_num(closes[i], 2),
                _clean_num(vols[i], 0) or 0,
                _clean_num(ma5[i], 2),
                _clean_num(ma20[i], 2),
                _clean_num(ma60[i], 2),
                _clean_num(rsi14[i], 1),
                _clean_num(kd_k[i], 1),
                _clean_num(kd_d[i], 1),
                _clean_num(bias20[i], 2),
                _clean_num(vol_r[i], 2),
                _clean_num(bb_b[i], 2),
                int(gt_atr[i]),
                int(ex_div[i]),
                _clean_num(rs20[i], 2),
            ]
        )

    return {
        "code": code,
        "name": name,
        "market": market,
        "isIndex": market == "INDEX",
        "signals": cooled_sig,
        "bars": bars,
    }


def _extract_recent_signals_for_symbol(
    code: str,
    name: str,
    market: str,
    df: pd.DataFrame,
    sig_masks: Dict[str, np.ndarray],
    lookback_days: int = 10,
) -> List[Dict[str, object]]:
    n = len(df)
    if n == 0:
        return []
    start_i = max(0, n - lookback_days)
    out: List[Dict[str, object]] = []
    for sid in SETUP_IDS:
        cooled = apply_cooldown(sig_masks[sid], cooldown=SIGNAL_COOLDOWN_BARS)
        direction = "LOW" if sid.startswith("L") else "HIGH"
        for i in range(start_i, n):
            if cooled[i]:
                r = df.iloc[i]
                out.append(
                    {
                        "date": str(r["date"]),
                        "code": code,
                        "name": name,
                        "market": market,
                        "setup_id": sid,
                        "direction": direction,
                        "close": round(float(r["close"]), 2),
                        "bias20": round(float(r["bias20"]), 2) if np.isfinite(r["bias20"]) else 0.0,
                        "rsi14": round(float(r["rsi14"]), 1) if np.isfinite(r["rsi14"]) else 50.0,
                        "kd_k": round(float(r["kd_k"]), 1) if np.isfinite(r["kd_k"]) else 50.0,
                        "breadth_ma20": round(float(r["breadth_ma20"]), 1) if np.isfinite(r["breadth_ma20"]) else 50.0,
                        "rs_20d": round(float(r["rs_20d"]), 2) if np.isfinite(r["rs_20d"]) else 0.0,
                        "bars_ago": int(n - 1 - i),
                    }
                )
    return out


def build_full_market_site(
    universe_df: pd.DataFrame,
    index_panel: Dict[str, pd.DataFrame],
    core_stock_panel: Dict[str, pd.DataFrame],
    breadth_df: pd.DataFrame,
    eval_result: Dict[str, object],
    feature_df: pd.DataFrame,
    latest_breadth: Dict[str, object],
    all_stocks_df: Optional[pd.DataFrame] = None,
    full_stock_dfs: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[str, List[Dict[str, object]], int]:
    """建置靜態網站 site/（極速秒開 index.html + 全部上市櫃約 1,980 檔近 5 年 JSON 分檔）。"""
    stocks_dir = SITE_DIR / "data" / "s"
    if stocks_dir.exists():
        shutil.rmtree(stocks_dir)
    stocks_dir.mkdir(parents=True, exist_ok=True)

    params_by_setup = {sd["id"]: sd["params"] for sd in eval_result["setup_defs"]}
    raw_masks = eval_result["raw_masks"]

    embedded_symbols: List[Dict[str, object]] = []
    stock_catalog: List[list] = [
        ["^TWII", "台灣加權指數", "INDEX"],
        ["OTC", "櫃買指數 (TPEx)", "INDEX"],
    ]
    all_latest_signals: List[Dict[str, object]] = []

    for code, name in [("^TWII", "台灣加權指數"), ("OTC", "櫃買指數 (TPEx)")]:
        idf = index_panel[code]
        imasks = {sid: raw_masks[sid][code] for sid in SETUP_IDS}
        sym_obj = _serialize_symbol_payload(code, name, "INDEX", idf, imasks, STUDY_START_DATE)
        if sym_obj:
            embedded_symbols.append(sym_obj)
        all_latest_signals.extend(_extract_recent_signals_for_symbol(code, name, "INDEX", idf, imasks, lookback_days=10))

    if all_stocks_df is not None and full_stock_dfs is not None and len(all_stocks_df) > 0:
        target_meta = all_stocks_df.to_dict(orient="records")
        source_dfs = full_stock_dfs
    else:
        target_meta = universe_df.to_dict(orient="records")
        source_dfs = {}

    written_stocks = 0
    seen_codes = {"^TWII", "OTC"}
    parallel_tasks: List[Tuple[str, str, str, pd.DataFrame]] = []

    # 先快速寫出已算好的 180 檔核心池，並收集其餘個股送多核心平行處理
    for item in target_meta:
        code = str(item["code"])
        if code in seen_codes:
            continue
        seen_codes.add(code)
        name = str(item["name"])
        market = str(item["market"])

        if code in core_stock_panel:
            feat_df = core_stock_panel[code]
            smasks = {sid: raw_masks[sid][code] for sid in SETUP_IDS}
            sym_obj = _serialize_symbol_payload(code, name, market, feat_df, smasks, FULL_MARKET_CHART_START)
            if not sym_obj:
                continue
            out_json = json.dumps(_sanitize_obj(sym_obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            (stocks_dir / f"{code}.json").write_text(out_json, encoding="utf-8")
            written_stocks += 1
            stock_catalog.append([code, name, market])
            if code == "2330":
                embedded_symbols.append(sym_obj)
            all_latest_signals.extend(_extract_recent_signals_for_symbol(code, name, market, feat_df, smasks, lookback_days=10))
        elif code in source_dfs:
            parallel_tasks.append((code, name, market, source_dfs[code]))

    if parallel_tasks:
        workers = max(2, min(4, os.cpu_count() or 2))
        LOGGER.info("啟動 %d 核心平行運算其餘 %d 檔上市櫃個股特徵與分檔輸出...", workers, len(parallel_tasks))
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_worker_init,
            initargs=(breadth_df, params_by_setup, str(stocks_dir)),
        ) as ex:
            futures = [ex.submit(_process_one_non_core_stock, t) for t in parallel_tasks]
            done = 0
            for fut in as_completed(futures):
                done += 1
                res = fut.result()
                if res is not None:
                    c, nm, mkt, recent, maybe_2330 = res
                    written_stocks += 1
                    stock_catalog.append([c, nm, mkt])
                    all_latest_signals.extend(recent)
                    if maybe_2330 is not None:
                        embedded_symbols.append(maybe_2330)
                if done % 300 == 0 or done == len(parallel_tasks):
                    LOGGER.info("全市場平行分檔進度：%d / %d（累計已寫出 %d 檔）", done, len(parallel_tasks), written_stocks)

    # 依代碼排序目錄（保留雙指數於最前）
    stock_catalog = stock_catalog[:2] + sorted(stock_catalog[2:], key=lambda x: x[0])

    all_latest_signals.sort(key=lambda x: (x["date"], x["market"] == "INDEX", x["direction"]), reverse=True)
    pd.DataFrame(all_latest_signals).to_csv(OUTPUT_DIR / "latest_signals.csv", index=False, encoding="utf-8-sig")

    # 抽離共用大盤市場寬度字典（完整 10 年）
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
            "queryableCount": written_stocks,
            "chartStart": FULL_MARKET_CHART_START,
            "embeddedCodes": [s["code"] for s in embedded_symbols],
        },
        "breadthMap": breadth_map,
        "latestBreadth": latest_breadth,
        "setupDefs": eval_result["setup_defs"],
        "summaryByGroup": eval_result["summary_by_group"],
        "oosDistributions": dists,
        "featureDiscovery": feature_df.to_dict(orient="records"),
        "latestSignals": all_latest_signals[:1200],
        "latestSignalsTotal": len(all_latest_signals),
        "stockCatalog": stock_catalog,
        "symbols": embedded_symbols,
    }

    safe_json = json.dumps(_sanitize_obj(data_obj), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    safe_json = safe_json.replace("</script>", "<\\/script>")

    html = _HTML_TEMPLATE.replace("__DASHBOARD_DATA_JSON__", safe_json)
    site_index = SITE_DIR / "index.html"
    site_index.write_text(html, encoding="utf-8")
    (SITE_DIR / ".nojekyll").write_text("", encoding="utf-8")

    # 同步寫一份至 output/tw_swing_dashboard.html 保持相容性
    out_html = OUTPUT_DIR / "tw_swing_dashboard.html"
    out_html.write_text(html, encoding="utf-8")

    LOGGER.info(
        "已建置全市場靜態站點：%s (首頁 %.2f MB，可查詢個股 %d 檔＋雙指數，最新訊號 %d 筆)",
        site_index, site_index.stat().st_size / (1024 * 1024), written_stocks, len(all_latest_signals),
    )
    return str(site_index), all_latest_signals, written_stocks


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="color-scheme" content="light dark">
<script>
(() => {
  try {
    const saved = localStorage.getItem("color-scheme");
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (saved === "light" || saved === "dark") {
      if (meta) meta.content = saved;
      document.documentElement.setAttribute("data-theme", saved);
    } else if (meta) {
      meta.content = "light dark";
    }
  } catch (_) {}
})();
</script>
<meta name="description" content="台灣加權指數、櫃買指數與全部上市櫃普通股之波段相對高低點量化研究與互動式驗證儀表板">
<title>台股波段高低點量化研究｜全上市櫃實證儀表板</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 32 32%22><rect width=%2232%22 height=%2232%22 rx=%227%22 fill=%22%230b57a4%22/><path d=%22M6 21l6-7 5 4 9-10%22 stroke=%22%23fff%22 stroke-width=%222.8%22 stroke-linecap=%22round%22 stroke-linejoin=%22round%22 fill=%22none%22/></svg>">
<style>
  :root {
    color-scheme: light dark;
    --bg: #f6f7f9;
    --surface: #ffffff;
    --surface-2: #eef2f6;
    --surface-subtle: #f8fafc;
    --surface-hover: #e6ecf4;
    --border: #d5dce6;
    --border-strong: #8a9bb2;
    --text: #0f172a;
    --text-secondary: #334155;
    --muted: #475569;
    --accent: #0b57a4;
    --accent-hover: #084482;
    --accent-fg: #ffffff;
    --accent-soft: #e8f1fb;
    --accent-border: #93c5fd;
    --tw-up: #be123c;
    --tw-up-soft: #fff1f2;
    --tw-up-border: #fda4af;
    --tw-dn: #047857;
    --tw-dn-soft: #ecfdf5;
    --tw-dn-border: #6ee7b7;
    --gt-low: #b45309;
    --gt-high: #1d4ed8;
    --chart-grid: #e2e8f0;
    --chart-axis: #475569;
    --chart-crosshair: #64748b;
    --ma5: #d97706;
    --ma20: #0b57a4;
    --ma60: #64748b;
    --radius-sm: 6px;
    --radius: 10px;
    --font-ui: "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --font-num: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --transition: 150ms cubic-bezier(0.2, 0.8, 0.2, 1);
  }

  :root:has(> head > meta[name="color-scheme"][content="dark"]) {
    color-scheme: dark;
  }
  :root:has(> head > meta[name="color-scheme"][content="light"]) {
    color-scheme: light;
  }

  :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #0b111a;
    --surface: #111824;
    --surface-2: #172131;
    --surface-subtle: #141d2b;
    --surface-hover: #1f2c40;
    --border: #253347;
    --border-strong: #536884;
    --text: #f1f5f9;
    --text-secondary: #cbd5e1;
    --muted: #94a3b8;
    --accent: #60a5fa;
    --accent-hover: #93c5fd;
    --accent-fg: #081220;
    --accent-soft: #152842;
    --accent-border: #2b4c77;
    --tw-up: #fb7185;
    --tw-up-soft: #2b141e;
    --tw-up-border: #881337;
    --tw-dn: #34d399;
    --tw-dn-soft: #0d2a22;
    --tw-dn-border: #065f46;
    --gt-low: #fbbf24;
    --gt-high: #60a5fa;
    --chart-grid: #1e2a3b;
    --chart-axis: #94a3b8;
    --chart-crosshair: #94a3b8;
    --ma5: #f59e0b;
    --ma20: #60a5fa;
    --ma60: #94a3b8;
  }

  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg: #0b111a;
      --surface: #111824;
      --surface-2: #172131;
      --surface-subtle: #141d2b;
      --surface-hover: #1f2c40;
      --border: #253347;
      --border-strong: #536884;
      --text: #f1f5f9;
      --text-secondary: #cbd5e1;
      --muted: #94a3b8;
      --accent: #60a5fa;
      --accent-hover: #93c5fd;
      --accent-fg: #081220;
      --accent-soft: #152842;
      --accent-border: #2b4c77;
      --tw-up: #fb7185;
      --tw-up-soft: #2b141e;
      --tw-up-border: #881337;
      --tw-dn: #34d399;
      --tw-dn-soft: #0d2a22;
      --tw-dn-border: #065f46;
      --gt-low: #fbbf24;
      --gt-high: #60a5fa;
      --chart-grid: #1e2a3b;
      --chart-axis: #94a3b8;
      --chart-crosshair: #94a3b8;
      --ma5: #f59e0b;
      --ma20: #60a5fa;
      --ma60: #94a3b8;
    }
  }

  *, *::before, *::after { box-sizing: border-box; }

  html {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-ui);
    font-size: 100%;
    line-height: 1.5;
    accent-color: var(--accent);
    caret-color: var(--accent);
    scrollbar-color: var(--border-strong) transparent;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
  }

  body {
    margin: 0;
    min-height: 100dvh;
    display: flex;
    flex-direction: column;
    font-size: 0.875rem;
    background: var(--bg);
    color: var(--text);
  }

  ::selection {
    background: var(--accent);
    color: var(--accent-fg);
  }

  .num {
    font-family: var(--font-num);
    font-variant-numeric: tabular-nums;
  }

  .sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip-path: inset(50%);
    white-space: nowrap;
    border: 0;
  }

  .text-up { color: var(--tw-up); }
  .text-dn { color: var(--tw-dn); }
  .text-accent { color: var(--accent); }

  /* Focus states */
  :is(button, a, select, input, summary, [tabindex]):focus-visible {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }

  /* Header */
  header.site-header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 30;
  }

  .header-inner {
    max-width: 1440px;
    margin: 0 auto;
    padding: 0.7rem 1.25rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem 1.25rem;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    min-width: 0;
  }

  .brand-mark {
    flex: none;
    width: 30px;
    height: 30px;
    border-radius: 7px;
    background: var(--accent);
    color: var(--accent-fg);
    display: inline-flex;
    align-items: center;
    justify-content: center;
  }

  .brand-copy { min-width: 0; }

  .brand h1 {
    margin: 0;
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1.3;
    color: var(--text);
    text-wrap: balance;
  }

  .brand-sub {
    color: var(--muted);
    font-size: 0.775rem;
    line-height: 1.35;
    margin-top: 0.1rem;
    overflow-wrap: break-word;
  }

  .header-actions {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
  }

  .dev-badge {
    display: inline-flex;
    align-items: center;
    font-size: 0.775rem;
    font-weight: 600;
    padding: 0.3rem 0.65rem;
    border-radius: var(--radius-sm);
    background: var(--surface-2);
    border: 1px solid var(--border);
    color: var(--text-secondary);
  }

  /* Buttons & Inputs */
  button.btn, label.btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.38rem;
    font-family: inherit;
    font-size: 0.8125rem;
    font-weight: 600;
    line-height: 1.2;
    min-block-size: 2rem;
    padding: 0.35rem 0.72rem;
    border-radius: var(--radius-sm);
    border: 1px solid var(--border-strong);
    background: var(--surface);
    color: var(--text);
    cursor: pointer;
    user-select: none;
    transition: background-color var(--transition), border-color var(--transition), color var(--transition);
  }

  button.btn:hover, label.btn:hover {
    background: var(--surface-2);
    border-color: var(--accent);
  }

  button.btn:active, label.btn:active {
    background: var(--surface-hover);
  }

  button.btn.btn-subtle, label.btn.btn-subtle {
    background: var(--surface-2);
    border-color: var(--border);
  }

  button.btn.btn-subtle:hover, label.btn.btn-subtle:hover {
    background: var(--surface-hover);
    border-color: var(--border-strong);
  }

  /* Theme icon visibility (CSS-driven so it matches OS before/without JS) */
  .theme-icon-sun { display: none; }
  .theme-icon-moon { display: inline-flex; }
  :root[data-theme="dark"] .theme-icon-sun { display: inline-flex; }
  :root[data-theme="dark"] .theme-icon-moon { display: none; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) .theme-icon-sun { display: inline-flex; }
    :root:not([data-theme="light"]) .theme-icon-moon { display: none; }
  }

  /* Main Container */
  main.container {
    max-width: 1440px;
    width: 100%;
    margin: 0 auto;
    padding: 1rem 1.25rem 2.25rem;
    flex: 1;
  }

  /* Unified Hairline Metric Strip (replaces 5 floating cards) */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 1rem;
    overflow: hidden;
  }

  .kpi-cell {
    padding: 0.78rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.18rem;
    border-inline-end: 1px solid var(--border);
    min-width: 0;
  }

  .kpi-cell:last-child { border-inline-end: 0; }

  .kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--muted);
    letter-spacing: 0.01em;
  }

  .kpi-val {
    font-size: 1.22rem;
    font-weight: 700;
    line-height: 1.25;
    letter-spacing: -0.02em;
    color: var(--text);
  }

  .kpi-sub {
    font-size: 0.74rem;
    color: var(--muted);
    line-height: 1.35;
  }

  /* Workspace Shell + Tabs */
  .workspace-shell {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }

  .tablist-wrap {
    border-bottom: 1px solid var(--border);
    background: var(--surface-subtle);
    border-radius: var(--radius) var(--radius) 0 0;
    padding: 0 0.75rem;
  }

  [role="tablist"] {
    display: flex;
    overflow-x: auto;
    overflow-y: hidden;
    gap: 0.25rem;
    scrollbar-width: thin;
  }

  [role="tab"] {
    position: relative;
    flex: none;
    background: transparent;
    border: 0;
    font-family: inherit;
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--muted);
    padding: 0.78rem 0.95rem;
    cursor: pointer;
    white-space: nowrap;
    transition: color var(--transition);
  }

  [role="tab"]:hover { color: var(--text); }

  [role="tab"][aria-selected="true"] {
    color: var(--accent);
  }

  [role="tab"][aria-selected="true"]::after {
    content: "";
    position: absolute;
    inset: auto 0.4rem 0;
    border-block-end: 2.5px solid var(--accent);
    border-radius: 2px 2px 0 0;
  }

  .panel-body {
    padding: 1rem 1.1rem 1.15rem;
  }

  /* Alerts & Info Banners */
  .alert-banner, .info-banner {
    display: flex;
    align-items: flex-start;
    gap: 0.55rem;
    padding: 0.65rem 0.85rem;
    border-radius: var(--radius-sm);
    margin-bottom: 0.85rem;
    font-size: 0.84rem;
    line-height: 1.5;
    text-wrap: pretty;
  }

  .alert-banner[hidden] { display: none; }

  .alert-banner {
    background: var(--tw-up-soft);
    border: 1px solid var(--tw-up-border);
    color: var(--text);
  }

  .info-banner {
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    color: var(--text);
  }

  /* Controls & Forms */
  .controls-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.65rem 0.9rem;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.8rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 0.7rem;
  }

  .control-cluster {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
  }

  .control-group {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
  }

  .control-group label {
    font-size: 0.8rem;
    color: var(--muted);
    font-weight: 600;
  }

  .search-wrap {
    position: relative;
    display: inline-flex;
    align-items: center;
  }

  .search-wrap svg {
    position: absolute;
    inset-inline-start: 0.6rem;
    color: var(--muted);
    pointer-events: none;
  }

  .search-wrap input[type="search"] {
    padding-inline-start: 2rem;
    width: 248px;
  }

  select, input[type="text"], input[type="search"], input[type="number"] {
    font-family: inherit;
    font-size: 0.84rem;
    min-block-size: 2rem;
    padding: 0.3rem 0.6rem;
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    background: var(--surface);
    color: var(--text);
    transition: border-color var(--transition), background-color var(--transition);
  }

  select:hover, input[type="search"]:hover {
    border-color: var(--accent);
  }

  .match-pill {
    font-size: 0.75rem;
    color: var(--muted);
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 0.16rem 0.55rem;
  }

  /* Segmented Timeframe Group */
  .segmented {
    display: inline-flex;
    align-items: center;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 2px;
    gap: 2px;
  }

  .segmented button.tf-btn {
    border: 0;
    background: transparent;
    color: var(--text-secondary);
    font-size: 0.78rem;
    font-weight: 600;
    min-block-size: 1.72rem;
    padding: 0.22rem 0.62rem;
    border-radius: 4px;
  }

  .segmented button.tf-btn:hover {
    color: var(--text);
    background: var(--surface-hover);
    border-color: transparent;
  }

  .segmented button.tf-btn.active {
    background: var(--accent);
    color: var(--accent-fg);
    border-color: transparent;
  }

  /* Chart Layer Bar */
  .layer-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.55rem 1rem;
    margin-bottom: 0.55rem;
  }

  .layer-toggles {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 0.9rem;
    font-size: 0.8125rem;
    color: var(--text-secondary);
    align-items: center;
  }

  .layer-toggles label {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    cursor: pointer;
    user-select: none;
    padding: 0.15rem 0.2rem;
    border-radius: 4px;
  }

  .layer-toggles label:hover { color: var(--text); }

  .legend-svg { flex: none; display: inline-block; vertical-align: middle; }

  /* Telemetry Readout Bar */
  .readout-bar {
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-bottom: 0;
    border-radius: var(--radius-sm) var(--radius-sm) 0 0;
    padding: 0.48rem 0.78rem;
    font-size: 0.79rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem 0.95rem;
    min-block-size: 2.25rem;
    align-items: center;
    color: var(--text-secondary);
  }

  .ro-item { display: inline-flex; align-items: baseline; gap: 0.3rem; }
  .ro-k { color: var(--muted); font-size: 0.74rem; }
  .ro-v { color: var(--text); font-weight: 600; }
  .ro-tag {
    display: inline-flex;
    align-items: center;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.08rem 0.42rem;
    border-radius: 4px;
  }
  .ro-tag-low { background: var(--tw-up-soft); color: var(--tw-up); border: 1px solid var(--tw-up-border); }
  .ro-tag-high { background: var(--tw-dn-soft); color: var(--tw-dn); border: 1px solid var(--tw-dn-border); }
  .ro-tag-gt { background: var(--accent-soft); color: var(--accent); border: 1px solid var(--accent-border); }
  .ro-tag-muted { background: var(--surface-2); color: var(--text-secondary); border: 1px solid var(--border); }

  /* Unified Chart Frame */
  .chart-frame {
    border: 1px solid var(--border);
    border-radius: 0 0 var(--radius-sm) var(--radius-sm);
    overflow: hidden;
    background: var(--surface);
  }

  .canvas-box {
    position: relative;
    width: 100%;
    background: var(--surface);
    touch-action: none;
  }

  .canvas-box + .canvas-box {
    border-top: 1px solid var(--border);
  }

  canvas { display: block; width: 100%; }

  /* Integrated Sandbox Drawer (hairline-separated, no nested box) */
  .sandbox-panel {
    margin-top: 1rem;
    padding-top: 0.95rem;
    border-top: 1px solid var(--border);
  }

  .sandbox-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
  }

  .sandbox-head h3 {
    margin: 0;
    font-size: 0.9rem;
    font-weight: 700;
    color: var(--text);
  }

  .sandbox-head-sub {
    font-size: 0.78rem;
    color: var(--muted);
    font-weight: 400;
    margin-inline-start: 0.4rem;
  }

  .sliders-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 0.75rem 1.25rem;
  }

  .slider-item {
    display: flex;
    flex-direction: column;
    gap: 0.3rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
  }

  .slider-item label {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
  }

  .slider-val {
    font-weight: 700;
    color: var(--text);
  }

  .slider-item input[type="range"] { width: 100%; margin: 0; }

  .sandbox-stats {
    margin-top: 0.8rem;
    padding: 0.62rem 0.85rem;
    background: var(--surface-subtle);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 1.35rem;
    font-size: 0.8125rem;
    color: var(--text-secondary);
    align-items: center;
  }

  /* Section Headings in Tab 2 */
  .section-title {
    margin: 1.35rem 0 0.65rem;
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
    text-wrap: balance;
  }

  .section-title:first-of-type { margin-top: 0.3rem; }

  /* Setup Cards (clean hairline border, NO one-sided thick accent bars, NO nested boxes) */
  .cards-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.25rem;
  }

  .setup-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .setup-card-head {
    padding: 0.78rem 0.95rem 0.68rem;
    background: var(--surface-subtle);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
  }

  .setup-card-head h3 {
    margin: 0;
    font-size: 0.93rem;
    font-weight: 700;
    color: var(--text);
    text-wrap: balance;
  }

  .setup-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.16rem 0.52rem;
    border-radius: 4px;
    white-space: nowrap;
  }

  .badge-low {
    background: var(--tw-up-soft);
    color: var(--tw-up);
    border: 1px solid var(--tw-up-border);
  }

  .badge-high {
    background: var(--tw-dn-soft);
    color: var(--tw-dn);
    border: 1px solid var(--tw-dn-border);
  }

  .setup-card-body {
    padding: 0.78rem 0.95rem;
    display: flex;
    flex-direction: column;
    gap: 0.6rem;
    flex: 1;
  }

  .setup-summary {
    margin: 0;
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.5;
    text-wrap: pretty;
  }

  .setup-formula {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0.45rem 0.65rem;
    font-size: 0.775rem;
    color: var(--text);
    line-height: 1.45;
    overflow-wrap: anywhere;
  }

  /* Hairline-ruled 3x2 metric matrix inside setup card */
  .setup-metrics-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-top: 1px solid var(--border);
    margin-top: auto;
  }

  .mini-stat {
    padding: 0.52rem 0.6rem;
    border-inline-end: 1px solid var(--border);
    border-bottom: 1px solid var(--border);
  }

  .mini-stat:nth-child(3n) { border-inline-end: 0; }
  .mini-stat:nth-last-child(-n+3) { border-bottom: 0; }

  .mini-stat .k {
    font-size: 0.71rem;
    color: var(--muted);
    line-height: 1.25;
  }

  .mini-stat .v {
    font-size: 0.92rem;
    font-weight: 700;
    color: var(--text);
    margin-top: 0.14rem;
  }

  /* Distribution Charts */
  .charts-2col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
    gap: 0.9rem;
    margin-bottom: 1.25rem;
  }

  .chart-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.8rem 0.9rem;
  }

  .chart-card h3 {
    margin: 0 0 0.55rem;
    font-size: 0.86rem;
    font-weight: 700;
    color: var(--text);
    text-wrap: balance;
  }

  /* Tables */
  .table-wrapper {
    overflow: auto;
    max-inline-size: 100%;
    max-block-size: min(560px, 74vh);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    container-type: inline-size;
    background: var(--surface);
  }

  table.data-table {
    width: 100%;
    min-inline-size: 680px;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 0.82rem;
  }

  table.data-table caption {
    text-align: start;
    padding: 0.62rem 0.8rem;
    font-weight: 700;
    font-size: 0.83rem;
    background: var(--surface-subtle);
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
    padding: 0.52rem 0.72rem;
    border-bottom: 1px solid var(--border);
    text-align: start;
    white-space: nowrap;
  }

  table.data-table thead th {
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-secondary);
    text-wrap: balance;
  }

  table.data-table th.num-col, table.data-table td.num-col {
    text-align: end;
  }

  table.data-table thead th:has(> button) { padding: 0; }

  table.data-table thead th > button {
    width: 100%;
    min-block-size: 2.15rem;
    padding: 0.48rem 0.72rem;
    background: transparent;
    border: 0;
    font-family: inherit;
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-secondary);
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 0.25rem;
    text-align: start;
    transition: background-color var(--transition), color var(--transition);
  }

  table.data-table thead th.num-col > button { justify-content: flex-end; }
  table.data-table thead th > button:hover { background: var(--surface-hover); color: var(--text); }
  table.data-table thead th[aria-sort] > button { color: var(--accent); }
  table.data-table thead th[aria-sort="ascending"] > button::after { content: " ▲"; color: var(--accent); font-size: 0.68rem; }
  table.data-table thead th[aria-sort="descending"] > button::after { content: " ▼"; color: var(--accent); font-size: 0.68rem; }

  table.data-table tbody tr {
    transition: background-color 100ms ease;
  }

  table.data-table tbody tr:nth-child(even) {
    background: var(--surface-subtle);
  }

  table.data-table tbody tr:hover {
    background: var(--accent-soft);
  }

  table.data-table tbody th {
    position: sticky;
    inset-inline-start: 0;
    background: inherit;
    z-index: 1;
    font-weight: 600;
  }

  table.data-table tbody tr:nth-child(odd) th { background: var(--surface); }
  table.data-table tbody tr:nth-child(even) th { background: var(--surface-subtle); }
  table.data-table tbody tr:hover th { background: var(--accent-soft); }

  .stock-link {
    display: inline-flex;
    align-items: center;
    background: var(--accent-soft);
    border: 1px solid var(--accent-border);
    border-radius: 4px;
    padding: 0.12rem 0.48rem;
    color: var(--accent);
    font-family: var(--font-num);
    font-size: 0.8rem;
    font-weight: 700;
    cursor: pointer;
    text-decoration: none;
    transition: background-color var(--transition), color var(--transition), border-color var(--transition);
  }

  .stock-link:hover {
    background: var(--accent);
    color: var(--accent-fg);
    border-color: var(--accent);
  }

  /* Breadth Gauges Strip (Tab 4) */
  .breadth-gauges {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    background: var(--surface-subtle);
    margin-bottom: 0.9rem;
    overflow: hidden;
  }

  .gauge-card {
    padding: 0.72rem 0.9rem;
    border-inline-end: 1px solid var(--border);
  }

  .gauge-card:last-child { border-inline-end: 0; }

  .gauge-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
    font-size: 0.78rem;
    color: var(--text-secondary);
  }

  .gauge-head strong {
    font-size: 0.94rem;
    color: var(--text);
  }

  .gauge-track {
    width: 100%;
    height: 6px;
    background: var(--border);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.45rem;
  }

  .gauge-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--accent);
  }

  .gauge-fill.up { background: var(--tw-up); }
  .gauge-fill.dn { background: var(--tw-dn); }

  /* Footer */
  footer.site-footer {
    border-top: 1px solid var(--border);
    background: var(--surface);
    padding: 0.85rem 1.25rem;
    font-size: 0.78rem;
    color: var(--muted);
    text-align: center;
    line-height: 1.55;
  }

  footer.site-footer strong { color: var(--text-secondary); }

  /* Forced Colors Mode (Windows High Contrast) */
  @media (forced-colors: active) {
    .kpi-strip, .workspace-shell, .setup-card, .chart-card, .chart-frame,
    .table-wrapper, .segmented, .stock-link, .setup-badge, .ro-tag {
      border-color: CanvasText;
    }
    [role="tab"][aria-selected="true"]::after {
      border-block-end-color: Highlight;
    }
    .segmented button.tf-btn.active {
      background: Highlight;
      color: HighlightText;
    }
  }

  /* Responsive Breakpoints */
  @media (max-width: 1120px) {
    .kpi-strip { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .kpi-cell { border-bottom: 1px solid var(--border); }
    .kpi-cell:nth-child(3n) { border-inline-end: 0; }
    .kpi-cell:nth-last-child(-n+2) { border-bottom: 0; }
    .breadth-gauges { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .gauge-card:nth-child(2n) { border-inline-end: 0; }
    .gauge-card:nth-child(-n+2) { border-bottom: 1px solid var(--border); }
  }

  @media (max-width: 680px) {
    .header-inner { padding: 0.65rem 0.85rem; }
    main.container { padding: 0.75rem 0.65rem 1.5rem; }
    .panel-body { padding: 0.75rem; }
    .kpi-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-cell:nth-child(3n) { border-inline-end: 1px solid var(--border); }
    .kpi-cell:nth-child(2n) { border-inline-end: 0; }
    .kpi-cell:last-child { grid-column: 1 / -1; border-inline-end: 0; border-bottom: 0; }
    .search-wrap input[type="search"] { width: 100%; min-width: 180px; }
    .cards-grid { grid-template-columns: 1fr; }
    .setup-metrics-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .mini-stat:nth-child(3n) { border-inline-end: 1px solid var(--border); }
    .mini-stat:nth-child(2n) { border-inline-end: 0; }
    .mini-stat:nth-last-child(-n+3) { border-bottom: 1px solid var(--border); }
    .mini-stat:nth-last-child(-n+2) { border-bottom: 0; }
    .breadth-gauges { grid-template-columns: 1fr; }
    .gauge-card { border-inline-end: 0; border-bottom: 1px solid var(--border); }
    .gauge-card:last-child { border-bottom: 0; }
  }
</style>
</head>
<body>
<header class="site-header">
  <div class="header-inner">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="3 17 9 11 13 15 21 7"></polyline>
          <polyline points="16 7 21 7 21 12"></polyline>
        </svg>
      </div>
      <div class="brand-copy">
        <h1>台股波段高低點量化研究與實證儀表板</h1>
        <div class="brand-sub" id="meta-subtitle">載入研究摘要中...</div>
      </div>
    </div>
    <div class="header-actions">
      <span class="dev-badge">開發者：Thomas</span>
      <button type="button" class="btn btn-subtle" id="theme-toggle-btn" aria-label="切換深淺色主題">
        <span class="theme-icon-sun" aria-hidden="true">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="4"></circle>
            <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"></path>
          </svg>
        </span>
        <span class="theme-icon-moon" aria-hidden="true">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"></path>
          </svg>
        </span>
        <span id="theme-toggle-label">切換主題</span>
      </button>
    </div>
  </div>
</header>

<main class="container">
  <section class="kpi-strip" aria-label="核心實證指標摘要" id="kpi-strip"></section>

  <div class="workspace-shell">
    <div class="tablist-wrap">
      <div role="tablist" aria-label="分析功能分頁" id="main-tablist">
        <button type="button" role="tab" id="tab-chart" aria-selected="true">K 線與大盤寬度實證</button>
        <button type="button" role="tab" id="tab-setups" aria-selected="false">實戰條件卡與精準度驗證</button>
        <button type="button" role="tab" id="tab-features" aria-selected="false">反向特徵探勘排行榜</button>
        <button type="button" role="tab" id="tab-scanner" aria-selected="false">全市場最新訊號掃描</button>
      </div>
    </div>

    <!-- Tab 1: Chart -->
    <section role="tabpanel" id="panel-chart" aria-labelledby="tab-chart">
      <div class="panel-body">
        <div id="alert-box" class="alert-banner" role="alert" hidden></div>

        <div class="controls-grid">
          <div class="control-cluster">
            <div class="control-group">
              <label for="symbol-filter" class="sr-only">全市場搜尋</label>
              <span class="search-wrap">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                  <circle cx="11" cy="11" r="8"></circle>
                  <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
                </svg>
                <input type="search" id="symbol-filter" placeholder="搜尋代碼或股名（如 2330）" aria-label="搜尋全部上市櫃個股代碼或名稱">
              </span>
              <label for="symbol-select" class="sr-only">標的選單</label>
              <select id="symbol-select" style="min-width:195px" aria-label="選擇分析標的"></select>
              <span id="catalog-match-count" class="match-pill num"></span>
            </div>
          </div>

          <div class="control-cluster">
            <div class="segmented" role="group" aria-label="時間區間快捷鍵">
              <button type="button" class="btn tf-btn" data-bars="130">6月</button>
              <button type="button" class="btn tf-btn" data-bars="250">1年</button>
              <button type="button" class="btn tf-btn active" data-bars="740">3年</button>
              <button type="button" class="btn tf-btn" data-bars="1250">5年</button>
              <button type="button" class="btn tf-btn" data-bars="0">全部</button>
            </div>

            <label for="csv-upload" class="btn btn-subtle" title="匯入任意台股日線 CSV（需含 Date, Open, High, Low, Close）">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                <polyline points="17 8 12 3 7 8"></polyline>
                <line x1="12" y1="3" x2="12" y2="15"></line>
              </svg>
              <span>匯入 CSV</span>
            </label>
            <input type="file" id="csv-upload" class="sr-only" accept=".csv,text/csv">
          </div>
        </div>

        <div class="layer-bar">
          <div class="layer-toggles">
            <label>
              <input type="checkbox" id="chk-ma" checked>
              <svg class="legend-svg" width="16" height="10" viewBox="0 0 16 10" aria-hidden="true">
                <line x1="0" y1="2" x2="16" y2="2" stroke="var(--ma5)" stroke-width="2"/>
                <line x1="0" y1="5" x2="16" y2="5" stroke="var(--ma20)" stroke-width="2"/>
                <line x1="0" y1="8" x2="16" y2="8" stroke="var(--ma60)" stroke-width="2"/>
              </svg>
              <span>均線 (5/20/60)</span>
            </label>
            <label>
              <input type="checkbox" id="chk-gt" checked>
              <svg class="legend-svg" width="22" height="11" viewBox="0 0 22 11" aria-hidden="true">
                <polygon points="5.5,1 10,5.5 5.5,10 1,5.5" fill="var(--gt-low)"/>
                <polygon points="16.5,1 21,5.5 16.5,10 12,5.5" fill="var(--gt-high)"/>
              </svg>
              <span>事後真實高低點</span>
            </label>
            <label>
              <input type="checkbox" id="chk-low" checked>
              <svg class="legend-svg" width="11" height="11" viewBox="0 0 11 11" aria-hidden="true">
                <polygon points="5.5,1 10.5,10 0.5,10" fill="var(--tw-up)"/>
              </svg>
              <span>低點訊號 (L1–L3)</span>
            </label>
            <label>
              <input type="checkbox" id="chk-high" checked>
              <svg class="legend-svg" width="11" height="11" viewBox="0 0 11 11" aria-hidden="true">
                <polygon points="5.5,10 10.5,1 0.5,1" fill="var(--tw-dn)"/>
              </svg>
              <span>高點訊號 (H1–H3)</span>
            </label>
            <label>
              <input type="checkbox" id="chk-sandbox">
              <span>套用沙盒參數重算</span>
            </label>
          </div>

          <div class="control-group">
            <label for="subpane-select">副圖指標：</label>
            <select id="subpane-select">
              <option value="breadth">180 檔大盤市場寬度 (%)</option>
              <option value="osc">RSI(14) 與 KD(9,3)</option>
              <option value="bias">20MA 乖離率 (%)</option>
            </select>
          </div>
        </div>

        <div class="readout-bar num" id="crosshair-readout">將滑鼠移至圖表上可檢視當日未還原現貨價、均線、市場寬度與觸發條件；滾輪縮放、按住拖曳平移。</div>

        <div class="chart-frame">
          <div class="canvas-box">
            <canvas id="main-chart-canvas" height="445" aria-label="未還原現貨 K 線與波段高低點對照圖"></canvas>
          </div>
          <div class="canvas-box">
            <canvas id="sub-chart-canvas" height="175" aria-label="大盤市場寬度與動能副圖"></canvas>
          </div>
        </div>

        <div class="sandbox-panel">
          <div class="sandbox-head">
            <h3>即時參數微調沙盒<span class="sandbox-head-sub">動態驗證當前標的之命中率、價差誤差 % 與確認延遲天數</span></h3>
            <button type="button" class="btn btn-subtle" id="sandbox-reset-btn">重設預設門檻</button>
          </div>
          <div class="sliders-grid">
            <div class="slider-item">
              <label for="sld-b-panic"><span>大盤恐慌寬度 (20MA % ≤)</span><span class="slider-val num"><span id="val-b-panic">25</span>%</span></label>
              <input type="range" id="sld-b-panic" min="10" max="45" step="1" value="25">
            </div>
            <div class="slider-item">
              <label for="sld-b-hot"><span>大盤過熱寬度 (20MA % ≥)</span><span class="slider-val num"><span id="val-b-hot">75</span>%</span></label>
              <input type="range" id="sld-b-hot" min="55" max="90" step="1" value="75">
            </div>
            <div class="slider-item">
              <label for="sld-rsi-os"><span>超賣 RSI(14) 門檻 (≤)</span><span class="slider-val num" id="val-rsi-os">34</span></label>
              <input type="range" id="sld-rsi-os" min="20" max="45" step="1" value="34">
            </div>
            <div class="slider-item">
              <label for="sld-rsi-ob"><span>超買 RSI(14) 門檻 (≥)</span><span class="slider-val num" id="val-rsi-ob">68</span></label>
              <input type="range" id="sld-rsi-ob" min="55" max="82" step="1" value="68">
            </div>
            <div class="slider-item">
              <label for="sld-cooldown"><span>同方向訊號冷卻期</span><span class="slider-val num"><span id="val-cooldown">10</span> 日</span></label>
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
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--accent)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex:none;margin-top:2px" aria-hidden="true">
            <circle cx="12" cy="12" r="10"></circle>
            <line x1="12" y1="16" x2="12" y2="12"></line>
            <line x1="12" y1="8" x2="12.01" y2="8"></line>
          </svg>
          <div>
            所有門檻均<strong>嚴格僅於 180 檔核心流動性池 In-Sample（2017–2022）探勘校正</strong>，以下列示未曾回看之 <strong>Out-of-Sample（2023–2026）純轉折精準度</strong>，並將凍結後的定案規則同步套用至全市場上市櫃個股。
          </div>
        </div>

        <h2 class="section-title">精簡實戰條件組合（3 組波段低點 ＋ 3 組波段高點）</h2>
        <div class="cards-grid" id="setup-cards-grid"></div>

        <h2 class="section-title">Out-of-Sample 價差誤差與確認延遲分布</h2>
        <div class="controls-grid" style="margin-bottom:0.75rem;padding-bottom:0.65rem;">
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
            <h3>命中訊號「價差誤差 (%)」分布（愈靠近 0 愈貼近真實極值）</h3>
            <canvas id="hist-error-canvas" height="230" aria-label="價差誤差百分比分布直方圖"></canvas>
          </div>
          <div class="chart-card">
            <h3>命中訊號「確認延遲天數」分布（負值=左側預警／正值=右側確認）</h3>
            <canvas id="hist-lag-canvas" height="230" aria-label="確認延遲天數分布直方圖"></canvas>
          </div>
        </div>

        <h2 class="section-title">穩健性對照表（ATR vs 固定百分比／全樣本 vs 排除除息 ±3 日／個股 vs 大盤）</h2>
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
                <th scope="col" class="num-col">誤報 15 日逆向</th>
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
          <span id="feat-status" class="match-pill num">點擊欄位標題即可排序</span>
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
            <label for="scan-mkt-filter">市場：</label>
            <select id="scan-mkt-filter">
              <option value="ALL">全部市場</option>
              <option value="TWSE">上市 (TWSE)</option>
              <option value="TPEx">上櫃 (TPEx)</option>
              <option value="INDEX">大盤指數</option>
            </select>
            <label for="scan-dir-filter">條件：</label>
            <select id="scan-dir-filter">
              <option value="ALL">全部方向</option>
              <option value="LOW">低點訊號 (L1–L3)</option>
              <option value="HIGH">高點訊號 (H1–H3)</option>
              <option value="L1">僅 L1 恐慌共振低</option>
              <option value="L2">僅 L2 底背離洗盤低</option>
              <option value="L3">僅 L3 強勢量縮低</option>
              <option value="H1">僅 H1 寬度過熱高</option>
              <option value="H2">僅 H2 頂背離滯漲高</option>
              <option value="H3">僅 H3 極端乖離高</option>
            </select>
            <label for="scan-search" class="sr-only">搜尋代碼或名稱</label>
            <span class="search-wrap">
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <circle cx="11" cy="11" r="8"></circle>
                <line x1="21" y1="21" x2="16.65" y2="16.65"></line>
              </svg>
              <input type="search" id="scan-search" placeholder="篩選代碼或名稱...">
            </span>
          </div>
          <span id="scan-count" class="match-pill num"></span>
        </div>
        <div class="table-wrapper" tabindex="0" role="region" aria-labelledby="scan-table-caption">
          <table class="data-table" id="scan-table">
            <caption id="scan-table-caption">近 10 個交易日內全市場上市櫃普通股與大盤雙指數觸發清單（點擊代碼即刻載入 K 線）</caption>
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
  </div>
</main>

<footer class="site-footer">
  台股波段高低點量化研究與實證儀表板（全上市櫃查詢版）｜ 資料口徑：未還原現貨 OHLCV（大盤 10 年／全上市櫃個股近 5 年）｜ 僅供量化研究與歷史統計驗證，不構成任何投資建議 ｜ <strong>開發者：Thomas</strong>
</footer>

<script id="dashboard-data" type="application/json">__DASHBOARD_DATA_JSON__</script>
<script>
(() => {
  "use strict";

  const DATA = JSON.parse(document.getElementById("dashboard-data").textContent);
  const BREADTH_MAP = DATA.breadthMap || {};
  const catalog = (DATA.stockCatalog || []).map(([code, name, market]) => ({ code, name, market }));
  const catalogMap = new Map(catalog.map((c) => [c.code, c]));
  const symbolMap = new Map();
  (DATA.symbols || []).forEach((s) => symbolMap.set(s.code, s));

  // K 棒索引：[0:date, 1:o, 2:h, 3:l, 4:c, 5:v, 6:ma5, 7:ma20, 8:ma60, 9:rsi14, 10:kd_k, 11:kd_d, 12:bias20, 13:vol_r, 14:bb_b, 15:gt_atr, 16:ex_div, 17:rs20]
  function getBreadth(dateStr, idx) {
    const arr = BREADTH_MAP[dateStr];
    return arr ? arr[idx] : null;
  }

  const state = {
    activeCode: symbolMap.has("^TWII") ? "^TWII" : (DATA.symbols[0]?.code || ""),
    viewBars: 740,
    endIdx: -1,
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
    loadingCode: null,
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

  // Modern two-state color scheme toggle (respects system preference, removes override when reverting to system)
  const colorSchemeMeta = document.querySelector('meta[name="color-scheme"]');
  const darkMQ = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;

  function getSystemScheme() {
    return darkMQ && darkMQ.matches ? "dark" : "light";
  }

  function getEffectiveScheme() {
    const attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark" || attr === "light") return attr;
    return getSystemScheme();
  }

  function syncThemeUI() {
    const eff = getEffectiveScheme();
    const labelEl = document.getElementById("theme-toggle-label");
    const btnEl = document.getElementById("theme-toggle-btn");
    if (labelEl) labelEl.textContent = eff === "dark" ? "淺色模式" : "深色模式";
    if (btnEl) btnEl.setAttribute("aria-label", eff === "dark" ? "切換至淺色主題" : "切換至深色主題");
  }

  function applyColorScheme(stored) {
    if (stored === "light" || stored === "dark") {
      document.documentElement.setAttribute("data-theme", stored);
      if (colorSchemeMeta) colorSchemeMeta.content = stored;
    } else {
      document.documentElement.removeAttribute("data-theme");
      if (colorSchemeMeta) colorSchemeMeta.content = "light dark";
    }
    syncThemeUI();
    drawAllVisibleCharts();
  }

  document.getElementById("theme-toggle-btn").addEventListener("click", () => {
    const target = getEffectiveScheme() === "dark" ? "light" : "dark";
    const sys = getSystemScheme();
    try {
      if (target === sys) localStorage.removeItem("color-scheme");
      else localStorage.setItem("color-scheme", target);
    } catch (_) {}
    applyColorScheme(target === sys ? null : target);
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") applyColorScheme(e.newValue);
  });

  if (darkMQ && typeof darkMQ.addEventListener === "function") {
    darkMQ.addEventListener("change", () => {
      syncThemeUI();
      drawAllVisibleCharts();
    });
  }

  function renderHeaderAndKPIs() {
    const m = DATA.meta;
    const b = DATA.latestBreadth;
    const qCnt = m.queryableCount || m.stockCount;
    document.getElementById("meta-subtitle").textContent =
      `加權＋櫃買＋${qCnt.toLocaleString()} 檔上市櫃普通股（寬度基準：前 ${m.stockCount} 檔）｜ 最新資料 ${m.latestDate}`;

    const oosLow = DATA.summaryByGroup.OOS_STOCKS_ATR.L_ALL;
    const oosHigh = DATA.summaryByGroup.OOS_STOCKS_ATR.H_ALL;
    const idxLow = DATA.summaryByGroup.FULL_INDICES_ATR.L_ALL;
    const idxHigh = DATA.summaryByGroup.FULL_INDICES_ATR.H_ALL;
    const totalRecent = DATA.latestSignalsTotal || DATA.latestSignals.length;

    const cells = [
      { label: "OOS 低點聯集命中率", val: `${oosLow.hit_rate_pct}%`, sub: `Lift ${oosLow.lift}x · 誤差 ${oosLow.median_price_err_pct}% · 延遲 ${oosLow.median_lag_days} 日`, cls: "text-up" },
      { label: "OOS 高點聯集命中率", val: `${oosHigh.hit_rate_pct}%`, sub: `Lift ${oosHigh.lift}x · 誤差 ${oosHigh.median_price_err_pct}% · 延遲 ${oosHigh.median_lag_days} 日`, cls: "text-dn" },
      { label: "大盤雙指數全期命中率", val: `低 ${idxLow.hit_rate_pct}% / 高 ${idxHigh.hit_rate_pct}%`, sub: `加權＋櫃買（低 ${idxLow.hits}/${idxLow.signals} · 高 ${idxHigh.hits}/${idxHigh.signals}）`, cls: "text-accent" },
      { label: "最新大盤市場寬度 (20MA)", val: `${fmt(b.breadth_ma20, 1)}%`, sub: `60MA 站上 ${fmt(b.breadth_ma60, 1)}% · 加權 ${fmt(b.taiex_close, 0)}`, cls: Number(b.breadth_ma20) <= 28 ? "text-up" : Number(b.breadth_ma20) >= 72 ? "text-dn" : "" },
      { label: "全市場可查詢標的", val: `${qCnt.toLocaleString()} 檔`, sub: `近 10 日全市場觸發 ${totalRecent.toLocaleString()} 筆訊號`, cls: "" },
    ];
    document.getElementById("kpi-strip").innerHTML = cells
      .map((c) => `<div class="kpi-cell"><div class="kpi-label">${c.label}</div><div class="kpi-val num ${c.cls}">${c.val}</div><div class="kpi-sub num">${c.sub}</div></div>`)
      .join("");
  }

  // 分頁切換
  const tabs = [...document.querySelectorAll('#main-tablist [role="tab"]')];
  const panels = [...document.querySelectorAll('main [role="tabpanel"]')];

  function activateTab(tabEl) {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tabEl)));
    panels.forEach((p) => { p.hidden = p.getAttribute("aria-labelledby") !== tabEl.id; });
    tabEl.scrollIntoView({ block: "nearest", inline: "nearest" });
    drawAllVisibleCharts();
  }

  tabs.forEach((t) => {
    t.addEventListener("click", () => activateTab(t));
    t.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(t);
      if (e.key === "ArrowRight") { e.preventDefault(); const n = tabs[(idx + 1) % tabs.length]; n.focus(); activateTab(n); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); const p = tabs[(idx - 1 + tabs.length) % tabs.length]; p.focus(); activateTab(p); }
    });
  });

  // 全市場目錄搜尋與按需載入 (Lazy Fetch data/s/{code}.json)
  function formatOptionLabel(s) {
    const tag = s.market === "INDEX" ? "[指數]" : s.market === "TPEx" ? "[櫃]" : s.market === "CSV" ? "[匯入]" : "[市]";
    return `${s.code} ${s.name} ${tag}`;
  }

  function populateSymbolSelect(filterText = "") {
    const sel = document.getElementById("symbol-select");
    const countEl = document.getElementById("catalog-match-count");
    const kw = filterText.trim().toLowerCase();
    const matched = catalog.filter((s) => !kw || s.code.toLowerCase().includes(kw) || s.name.toLowerCase().includes(kw));
    if (kw) {
      matched.sort((a, b) => {
        const ae = a.code.toLowerCase() === kw ? 0 : a.code.toLowerCase().startsWith(kw) ? 1 : 2;
        const be = b.code.toLowerCase() === kw ? 0 : b.code.toLowerCase().startsWith(kw) ? 1 : 2;
        return ae - be;
      });
    }
    const maxShow = 150;
    const shown = matched.slice(0, maxShow);
    if (!kw && state.activeCode && !shown.some((x) => x.code === state.activeCode)) {
      const cur = catalogMap.get(state.activeCode);
      if (cur) shown.unshift(cur);
    }
    sel.innerHTML = shown.map((s) => `<option value="${s.code}">${formatOptionLabel(s)}</option>`).join("");
    countEl.textContent = kw
      ? `符合 ${matched.length} 檔${matched.length > maxShow ? `（顯示前 ${maxShow}）` : ""}`
      : `共 ${catalog.length.toLocaleString()} 檔可查`;

    if (shown.some((s) => s.code === state.activeCode)) {
      sel.value = state.activeCode;
    } else if (shown.length > 0) {
      sel.value = shown[0].code;
    }
    return shown;
  }

  function syncSymbolSelect(code) {
    const sel = document.getElementById("symbol-select");
    if (![...sel.options].some((o) => o.value === code)) {
      const meta = catalogMap.get(code);
      if (meta) {
        const opt = document.createElement("option");
        opt.value = meta.code;
        opt.textContent = formatOptionLabel(meta);
        sel.insertBefore(opt, sel.firstChild);
      }
    }
    sel.value = code;
  }

  async function selectSymbol(code) {
    if (!code) return;
    showAlert("");
    if (symbolMap.has(code)) {
      state.activeCode = code;
      state.endIdx = -1;
      state.hoverIdx = -1;
      syncSymbolSelect(code);
      drawMainAndSubCharts();
      return;
    }
    const meta = catalogMap.get(code);
    state.loadingCode = code;
    document.getElementById("crosshair-readout").textContent =
      `正在載入 ${code} ${meta ? meta.name : ""} 近 5 年日線與波段轉折資料...`;
    try {
      const resp = await fetch(`data/s/${encodeURIComponent(code)}.json`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const symData = await resp.json();
      if (!symData || !Array.isArray(symData.bars) || !symData.bars.length) {
        throw new Error("回傳資料格式異常");
      }
      symbolMap.set(code, symData);
      if (state.loadingCode === code) {
        state.activeCode = code;
        state.endIdx = -1;
        state.hoverIdx = -1;
        syncSymbolSelect(code);
        drawMainAndSubCharts();
      }
    } catch (err) {
      const isFileProto = location.protocol === "file:";
      showAlert(
        isFileProto
          ? `無法載入 ${code}：目前為本機離線檔案模式（file://），瀏覽器限制跨檔案讀取。請開啟線上網址（GitHub Pages）查詢全部上市櫃個股，或直接切換內嵌標的（^TWII、OTC、2330）／匯入 CSV。`
          : `載入 ${code} 資料失敗：${err.message || err}`
      );
      syncSymbolSelect(state.activeCode);
      drawMainAndSubCharts();
    } finally {
      if (state.loadingCode === code) state.loadingCode = null;
    }
  }

  function applyCooldownJS(rawIndices, cooldown) {
    const out = [];
    let last = -cooldown - 10;
    for (const i of rawIndices) {
      if (i - last > cooldown) { out.push(i); last = i; }
    }
    return out;
  }

  function computeSandboxSignals(sym) {
    const bars = sym.bars;
    const p = state.sandbox;
    const biasScale = sym.isIndex ? 0.45 : 1.0;
    const rawLow = [], rawHigh = [];
    for (let i = 5; i < bars.length; i++) {
      const b = bars[i], bp = bars[i - 1];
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
      if ((panicHit || osHit) && (bullBar || (kdGold && k < 32)) && b[16] === 0) rawLow.push(i);

      const hotHit = sym.market === "CSV" ? maxBias >= 8 : (maxB20 >= p.bHot && (maxRsi >= p.rsiOb - 4 || maxBias >= 5 * biasScale));
      const obHit = (maxRsi >= p.rsiOb && (bb === null || bb >= 0.75)) || (vr !== null && vr >= 1.6 && maxBias >= 10 * biasScale);
      if ((hotHit || obHit) && (bearBar || (kdDead && k > 68))) rawHigh.push(i);
    }
    return { low: applyCooldownJS(rawLow, p.cooldown), high: applyCooldownJS(rawHigh, p.cooldown) };
  }

  function getActiveSignals(sym) {
    if (state.useSandbox || sym.market === "CSV") return computeSandboxSignals(sym);
    const lowSet = new Set(), highSet = new Set();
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
          if (lag >= -3 && lag <= 10 && Math.abs(lag) < bestAbs) { bestAbs = Math.abs(lag); best = pv; }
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
      return { n: indices.length, hits, rate: indices.length ? ((hits / indices.length) * 100).toFixed(1) : "0.0", err: med(errs).toFixed(2), lag: med(lags).toFixed(1) };
    }
    const l = evalSide(sigs.low, lowPiv, true);
    const h = evalSide(sigs.high, highPiv, false);
    const spanTxt = `${bars[0][0]} ～ ${bars[bars.length - 1][0]}（${bars.length} 交易日）`;
    document.getElementById("sandbox-stats").innerHTML =
      `<span>當前標的 <strong>${sym.code} ${sym.name}</strong>（${spanTxt}）</span>` +
      `<span class="text-up">低點訊號 <strong>${l.hits}/${l.n}</strong>（命中率 ${l.rate}%｜誤差中位數 ${l.err}%｜延遲 ${l.lag} 日）</span>` +
      `<span class="text-dn">高點訊號 <strong>${h.hits}/${h.n}</strong>（命中率 ${h.rate}%｜誤差中位數 ${h.err}%｜延遲 ${h.lag} 日）</span>` +
      `<span>模式：<strong>${state.useSandbox || sym.market === "CSV" ? "即時沙盒參數" : "研究定案參數 (L1-L3 / H1-H3)"}</strong></span>`;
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

  function renderTelemetryReadout(sym, idx, lowSet, highSet) {
    const b = sym.bars[idx];
    const prevClose = idx > 0 ? sym.bars[idx - 1][4] : null;
    const chgPct = prevClose && prevClose > 0 ? ((b[4] - prevClose) / prevClose) * 100 : null;
    const chgCls = chgPct === null ? "" : chgPct > 0 ? "text-up" : chgPct < 0 ? "text-dn" : "";
    const chgStr = chgPct === null ? "" : ` (${chgPct >= 0 ? "+" : ""}${chgPct.toFixed(2)}%)`;
    const b20v = getBreadth(b[0], 0);
    const tags = [];
    if (b[15] === 1) tags.push('<span class="ro-tag ro-tag-gt">真實低點</span>');
    if (b[15] === -1) tags.push('<span class="ro-tag ro-tag-gt">真實高點</span>');
    if (lowSet.has(idx)) tags.push('<span class="ro-tag ro-tag-low">▲ 低點訊號</span>');
    if (highSet.has(idx)) tags.push('<span class="ro-tag ro-tag-high">▼ 高點訊號</span>');
    if (b[16] === 1) tags.push('<span class="ro-tag ro-tag-muted">除息日</span>');

    document.getElementById("crosshair-readout").innerHTML =
      `<span class="ro-item"><strong class="ro-v">${sym.code} ${sym.name}</strong></span>` +
      `<span class="ro-item"><span class="ro-k">日期</span><span class="ro-v">${b[0]}</span></span>` +
      `<span class="ro-item"><span class="ro-k">開</span><span class="ro-v">${fmt(b[1])}</span><span class="ro-k">高</span><span class="ro-v">${fmt(b[2])}</span><span class="ro-k">低</span><span class="ro-v">${fmt(b[3])}</span><span class="ro-k">收</span><span class="ro-v ${chgCls}">${fmt(b[4])}${chgStr}</span></span>` +
      `<span class="ro-item"><span class="ro-k">20MA</span><span class="ro-v">${fmt(b[7])}</span><span class="ro-k">乖離</span><span class="ro-v ${b[12] >= 0 ? "text-up" : "text-dn"}">${fmt(b[12])}%</span></span>` +
      `<span class="ro-item"><span class="ro-k">RSI</span><span class="ro-v">${fmt(b[9], 1)}</span><span class="ro-k">K</span><span class="ro-v">${fmt(b[10], 1)}</span></span>` +
      `<span class="ro-item"><span class="ro-k">20MA寬度</span><span class="ro-v">${fmt(b20v, 1)}%</span></span>` +
      (tags.length ? `<span class="ro-item">${tags.join(" ")}</span>` : "");
  }

  function drawAxisPill(ctx, x, y, width, text, bgColor, fgColor) {
    const h = 18;
    const top = Math.max(2, Math.min(ctx.canvas.clientHeight - h - 2, y - h / 2));
    ctx.fillStyle = bgColor;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(x, top, width, h, 3) : ctx.rect(x, top, width, h);
    ctx.fill();
    ctx.fillStyle = fgColor;
    ctx.textAlign = "left";
    ctx.fillText(text, x + 5, top + 12.5);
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
    const padL = 34, padR = 72, padT = 18, padB = 26;

    const mainCanvas = document.getElementById("main-chart-canvas");
    const subCanvas = document.getElementById("sub-chart-canvas");
    const { ctx, w, h } = resizeCanvasHiDPI(mainCanvas, 445);
    const { ctx: sctx, w: sw, h: sh } = resizeCanvasHiDPI(subCanvas, 175);

    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    const cBg = getCSSVar("--surface", "#ffffff");
    const cGrid = getCSSVar("--chart-grid", "#e2e8f0");
    const cAxis = getCSSVar("--chart-axis", "#475569");
    const cCross = getCSSVar("--chart-crosshair", "#64748b");
    const cUp = getCSSVar("--tw-up", "#be123c");
    const cDn = getCSSVar("--tw-dn", "#047857");
    const cGtL = getCSSVar("--gt-low", "#b45309");
    const cGtH = getCSSVar("--gt-high", "#1d4ed8");
    const cAccent = getCSSVar("--accent", "#0b57a4");
    const cAccentFg = getCSSVar("--accent-fg", "#ffffff");
    const cMa5 = getCSSVar("--ma5", "#d97706");
    const cMa20 = getCSSVar("--ma20", "#0b57a4");
    const cMa60 = getCSSVar("--ma60", "#64748b");
    const cText = getCSSVar("--text", "#0f172a");
    const fontNum = getCSSVar("--font-num", "monospace");

    ctx.fillStyle = cBg;
    ctx.fillRect(0, 0, w, h);

    let minP = Infinity, maxP = -Infinity;
    for (let i = start; i <= end; i++) {
      const b = sym.bars[i];
      if (b[3] < minP) minP = b[3];
      if (b[2] > maxP) maxP = b[2];
    }
    if (!Number.isFinite(minP) || maxP <= minP) { minP = 0; maxP = 100; }
    const padP = (maxP - minP) * 0.09;
    minP -= padP; maxP += padP;

    const xOf = (i) => padL + ((i - start + 0.5) / visibleCount) * plotW;
    const yOf = (p) => padT + ((maxP - p) / (maxP - minP)) * plotH;

    // Horizontal dashed price gridlines
    ctx.save();
    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.font = "11px " + fontNum;
    ctx.fillStyle = cAxis;
    ctx.textAlign = "left";
    for (let g = 0; g <= 5; g++) {
      const val = minP + ((maxP - minP) * g) / 5;
      const y = Math.round(yOf(val)) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(val >= 1000 ? val.toFixed(0) : val.toFixed(1), w - padR + 7, y + 4);
    }
    ctx.restore();

    // Right price axis separator
    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(w - padR + 0.5, 0); ctx.lineTo(w - padR + 0.5, h - padB); ctx.stroke();

    // X-axis dates
    ctx.font = "11px " + fontNum;
    ctx.fillStyle = cAxis;
    ctx.textAlign = "center";
    const stepX = Math.max(1, Math.floor(visibleCount / 7));
    for (let i = start; i <= end; i += stepX) {
      ctx.fillText(sym.bars[i][0].slice(0, 7), xOf(i), h - 8);
    }

    // Candlesticks
    const bodyW = Math.max(1.4, Math.min(9.5, (plotW / visibleCount) * 0.68));
    for (let i = start; i <= end; i++) {
      const b = sym.bars[i];
      const x = xOf(i);
      const col = b[4] >= b[1] ? cUp : cDn;
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, yOf(b[2])); ctx.lineTo(x, yOf(b[3])); ctx.stroke();
      const yO = yOf(b[1]), yC = yOf(b[4]);
      ctx.fillRect(x - bodyW / 2, Math.min(yO, yC), bodyW, Math.max(1.2, Math.abs(yC - yO)));
    }

    // Moving averages
    if (state.showMA) {
      for (const [colIdx, color, lw] of [[6, cMa5, 1.25], [7, cMa20, 1.5], [8, cMa60, 1.25]]) {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.beginPath();
        let started = false;
        for (let i = start; i <= end; i++) {
          const val = sym.bars[i][colIdx]; if (val === null) continue;
          const x = xOf(i), y = yOf(val);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    // Ground Truth diamonds with surface halo stroke for crisp contrast in both light & dark themes
    if (state.showGT) {
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = cBg;
      for (let i = start; i <= end; i++) {
        const gt = sym.bars[i][15]; if (gt === 0) continue;
        const x = xOf(i);
        const y = gt === 1 ? yOf(sym.bars[i][3]) + 10 : yOf(sym.bars[i][2]) - 10;
        ctx.fillStyle = gt === 1 ? cGtL : cGtH;
        ctx.beginPath();
        ctx.moveTo(x, y - 5.5); ctx.lineTo(x + 5.5, y); ctx.lineTo(x, y + 5.5); ctx.lineTo(x - 5.5, y);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }

    // Low / High detection triangles with surface halo stroke
    if (state.showLow) {
      ctx.fillStyle = cUp;
      ctx.strokeStyle = cBg;
      ctx.lineWidth = 1.4;
      for (let i = start; i <= end; i++) {
        if (!lowSet.has(i)) continue;
        const x = xOf(i), y = yOf(sym.bars[i][3]) + 22;
        ctx.beginPath();
        ctx.moveTo(x, y - 6); ctx.lineTo(x - 5.5, y + 4.5); ctx.lineTo(x + 5.5, y + 4.5);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }
    if (state.showHigh) {
      ctx.fillStyle = cDn;
      ctx.strokeStyle = cBg;
      ctx.lineWidth = 1.4;
      for (let i = start; i <= end; i++) {
        if (!highSet.has(i)) continue;
        const x = xOf(i), y = yOf(sym.bars[i][2]) - 22;
        ctx.beginPath();
        ctx.moveTo(x, y + 6); ctx.lineTo(x - 5.5, y - 4.5); ctx.lineTo(x + 5.5, y - 4.5);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
    }

    // Latest close price line & right-axis tag pill
    const lastBar = sym.bars[end];
    const lastY = yOf(lastBar[4]);
    const lastCol = lastBar[4] >= lastBar[1] ? cUp : cDn;
    ctx.save();
    ctx.strokeStyle = lastCol;
    ctx.globalAlpha = 0.45;
    ctx.setLineDash([2, 3]);
    ctx.beginPath(); ctx.moveTo(padL, lastY); ctx.lineTo(w - padR, lastY); ctx.stroke();
    ctx.restore();
    ctx.font = "600 11px " + fontNum;
    drawAxisPill(ctx, w - padR + 2, lastY, padR - 5, lastBar[4] >= 1000 ? lastBar[4].toFixed(0) : lastBar[4].toFixed(1), lastCol, cAccentFg);

    // Subpane rendering
    sctx.fillStyle = cBg;
    sctx.fillRect(0, 0, sw, sh);
    const sPadT = 22, sPadB = 18, sPlotH = sh - sPadT - sPadB;
    sctx.font = "11px " + fontNum;

    // Subpane right axis separator
    sctx.strokeStyle = cGrid;
    sctx.lineWidth = 1;
    sctx.beginPath(); sctx.moveTo(sw - padR + 0.5, 0); sctx.lineTo(sw - padR + 0.5, sh - sPadB); sctx.stroke();

    if (state.subpane === "breadth") {
      const syOf = (v) => sPadT + ((100 - v) / 100) * sPlotH;
      sctx.fillStyle = getCSSVar("--tw-up-soft", "#fff1f2");
      sctx.fillRect(padL, syOf(state.sandbox.bPanic), plotW, syOf(0) - syOf(state.sandbox.bPanic));
      sctx.fillStyle = getCSSVar("--tw-dn-soft", "#ecfdf5");
      sctx.fillRect(padL, syOf(100), plotW, syOf(state.sandbox.bHot) - syOf(100));

      sctx.save();
      sctx.strokeStyle = cGrid;
      sctx.setLineDash([3, 3]);
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      [0, 25, 50, 75, 100].forEach((lv) => {
        const y = Math.round(syOf(lv)) + 0.5;
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}%`, sw - padR + 7, y + 4);
      });
      sctx.restore();

      // Dynamic panic/hot threshold dashed lines
      sctx.save();
      sctx.setLineDash([4, 3]);
      sctx.lineWidth = 1;
      sctx.strokeStyle = cUp;
      const yPanic = syOf(state.sandbox.bPanic);
      sctx.beginPath(); sctx.moveTo(padL, yPanic); sctx.lineTo(sw - padR, yPanic); sctx.stroke();
      sctx.strokeStyle = cDn;
      const yHot = syOf(state.sandbox.bHot);
      sctx.beginPath(); sctx.moveTo(padL, yHot); sctx.lineTo(sw - padR, yHot); sctx.stroke();
      sctx.restore();

      [[0, cAccent], [1, cMa5]].forEach(([bIdx, col]) => {
        sctx.strokeStyle = col; sctx.lineWidth = 1.65; sctx.beginPath(); let st = false;
        for (let i = start; i <= end; i++) {
          const val = getBreadth(sym.bars[i][0], bIdx); if (val === null) continue;
          const x = xOf(i), y = syOf(val);
          if (!st) { sctx.moveTo(x, y); st = true; } else sctx.lineTo(x, y);
        }
        sctx.stroke();
      });
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      sctx.fillText(`市場寬度（180 檔池）：藍=20MA% ｜ 橘=60MA% ｜ 恐慌線 ≤${state.sandbox.bPanic}% / 過熱線 ≥${state.sandbox.bHot}%`, padL + 2, 14);
    } else if (state.subpane === "osc") {
      const syOf = (v) => sPadT + ((100 - v) / 100) * sPlotH;
      sctx.save();
      sctx.strokeStyle = cGrid;
      sctx.setLineDash([3, 3]);
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      [20, 30, 50, 70, 80].forEach((lv) => {
        const y = Math.round(syOf(lv)) + 0.5;
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}`, sw - padR + 7, y + 4);
      });
      sctx.restore();
      [[9, cAccent, 1.7], [10, cUp, 1.25], [11, cDn, 1.25]].forEach(([idx, col, lw]) => {
        sctx.strokeStyle = col; sctx.lineWidth = lw; sctx.beginPath(); let st = false;
        for (let i = start; i <= end; i++) {
          const v = sym.bars[i][idx]; if (v === null) continue;
          const x = xOf(i), y = syOf(v);
          if (!st) { sctx.moveTo(x, y); st = true; } else sctx.lineTo(x, y);
        }
        sctx.stroke();
      });
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      sctx.fillText("動能震盪：藍=RSI(14) ｜ 紅=KD K值 ｜ 綠=KD D值", padL + 2, 14);
    } else {
      let maxAbs = 10;
      for (let i = start; i <= end; i++) if (sym.bars[i][12] !== null) maxAbs = Math.max(maxAbs, Math.abs(sym.bars[i][12]));
      maxAbs = Math.ceil(maxAbs * 1.15);
      const syOf = (v) => sPadT + ((maxAbs - v) / (2 * maxAbs)) * sPlotH;
      sctx.save();
      sctx.strokeStyle = cGrid;
      sctx.setLineDash([3, 3]);
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      [-maxAbs, 0, maxAbs].forEach((lv) => {
        const y = Math.round(syOf(lv)) + 0.5;
        sctx.beginPath(); sctx.moveTo(padL, y); sctx.lineTo(sw - padR, y); sctx.stroke();
        sctx.fillText(`${lv}%`, sw - padR + 7, y + 4);
      });
      sctx.restore();
      const y0 = syOf(0);
      for (let i = start; i <= end; i++) {
        const v = sym.bars[i][12]; if (v === null) continue;
        const x = xOf(i), y = syOf(v);
        sctx.fillStyle = v >= 0 ? cUp : cDn;
        sctx.fillRect(x - bodyW / 2, Math.min(y0, y), bodyW, Math.max(1, Math.abs(y - y0)));
      }
      sctx.fillStyle = cAxis;
      sctx.textAlign = "left";
      sctx.fillText("20MA 乖離率 (%)：紅=正乖離 ｜ 綠=負乖離", padL + 2, 14);
    }

    // Crosshair + Telemetry Readout
    if (state.hoverIdx >= start && state.hoverIdx <= end) {
      const hb = sym.bars[state.hoverIdx];
      const hx = xOf(state.hoverIdx);
      const hy = yOf(hb[4]);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = cCross;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(hx, padT); ctx.lineTo(hx, h - padB); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padL, hy); ctx.lineTo(w - padR, hy); ctx.stroke();
      ctx.restore();

      ctx.font = "600 11px " + fontNum;
      drawAxisPill(ctx, w - padR + 2, hy, padR - 5, hb[4] >= 1000 ? hb[4].toFixed(0) : hb[4].toFixed(1), cAccent, cAccentFg);

      sctx.save();
      sctx.setLineDash([4, 4]);
      sctx.strokeStyle = cCross;
      sctx.lineWidth = 1;
      sctx.beginPath(); sctx.moveTo(hx, sPadT); sctx.lineTo(hx, sh - sPadB); sctx.stroke();
      sctx.restore();

      renderTelemetryReadout(sym, state.hoverIdx, lowSet, highSet);
    } else {
      renderTelemetryReadout(sym, end, lowSet, highSet);
    }

    mainCanvas._meta = { start, end, padL, plotW, visibleCount };
    subCanvas._meta = { start, end, padL, plotW, visibleCount };
  }

  function bindCanvasInteractions(canvas) {
    canvas.addEventListener("mousemove", (e) => {
      const m = canvas._meta;
      const sym = symbolMap.get(state.activeCode);
      if (!m || !sym) return;
      const x = e.clientX - canvas.getBoundingClientRect().left;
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
      const sym = symbolMap.get(state.activeCode); if (!sym) return;
      state.dragging = true;
      state.dragStartX = e.clientX - canvas.getBoundingClientRect().left;
      state.dragStartEnd = state.endIdx < 0 ? sym.bars.length - 1 : state.endIdx;
    });
    window.addEventListener("mouseup", () => { state.dragging = false; });
    canvas.addEventListener("mouseleave", () => { state.hoverIdx = -1; drawMainAndSubCharts(); });
    canvas.addEventListener("wheel", (e) => {
      const sym = symbolMap.get(state.activeCode); if (!sym) return;
      e.preventDefault();
      const curr = state.viewBars <= 0 ? sym.bars.length : state.viewBars;
      state.viewBars = e.deltaY > 0 ? Math.min(sym.bars.length, Math.round(curr * 1.18)) : Math.max(50, Math.round(curr * 0.84));
      document.querySelectorAll(".tf-btn").forEach((b) => b.classList.remove("active"));
      drawMainAndSubCharts();
    }, { passive: false });
  }

  function parseCSVText(text, fileName) {
    const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (lines.length < 30) throw new Error("CSV 有效資料列少於 30 筆，無法計算均線與波段轉折。");
    const header = lines[0].split(",").map((s) => s.replace(/"/g, "").trim().toLowerCase());
    const findIdx = (keys) => header.findIndex((h) => keys.some((k) => h === k || h.includes(k)));
    const iD = findIdx(["date", "日期"]), iO = findIdx(["open", "開盤"]), iH = findIdx(["high", "最高"]), iL = findIdx(["low", "最低"]), iC = findIdx(["close", "收盤"]), iV = findIdx(["volume", "成交量", "vol"]);
    if (iD < 0 || iO < 0 || iH < 0 || iL < 0 || iC < 0) throw new Error("CSV 標題列缺少必要欄位（Date, Open, High, Low, Close）。");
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
      const o = parseFloat(cols[iO].replace(/,/g, "")), h = parseFloat(cols[iH].replace(/,/g, "")), l = parseFloat(cols[iL].replace(/,/g, "")), c = parseFloat(cols[iC].replace(/,/g, ""));
      const v = iV >= 0 ? (parseFloat(cols[iV].replace(/,/g, "")) || 0) : 0;
      if (!Number.isFinite(o) || !Number.isFinite(h) || !Number.isFinite(l) || !Number.isFinite(c) || c <= 0 || h < l) continue;
      raw.push([dt, o, h, l, c, v]);
    }
    if (raw.length < 30) throw new Error("解析後有效 K 線筆數少於 30 筆。");
    raw.sort((a, b) => a[0].localeCompare(b[0]));
    const n = raw.length, bars = [];
    let kPrev = 50, dPrev = 50, avgG = 0, avgL = 0;
    for (let i = 0; i < n; i++) {
      const [dt, o, h, l, c, v] = raw[i];
      const sma = (p) => { if (i + 1 < p) return null; let s = 0; for (let j = i - p + 1; j <= i; j++) s += raw[j][4]; return s / p; };
      const ma5 = sma(5), ma20 = sma(20), ma60 = sma(60);
      const bias20 = ma20 ? ((c / ma20 - 1) * 100) : null;
      let rsi = 50;
      if (i > 0) {
        const ch = c - raw[i - 1][4], g = Math.max(ch, 0), ls = Math.max(-ch, 0);
        if (i <= 14) { avgG += g / 14; avgL += ls / 14; } else { avgG = (avgG * 13 + g) / 14; avgL = (avgL * 13 + ls) / 14; }
        rsi = avgL === 0 ? (avgG > 0 ? 100 : 50) : 100 - 100 / (1 + avgG / avgL);
      }
      let l9 = Infinity, h9 = -Infinity;
      for (let j = Math.max(0, i - 8); j <= i; j++) { l9 = Math.min(l9, raw[j][3]); h9 = Math.max(h9, raw[j][2]); }
      const rsv = h9 > l9 ? ((c - l9) / (h9 - l9)) * 100 : 50;
      const kCurr = (2 / 3) * kPrev + (1 / 3) * rsv, dCurr = (2 / 3) * dPrev + (1 / 3) * kCurr;
      kPrev = kCurr; dPrev = dCurr;
      let vSum = 0, vCnt = 0; for (let j = Math.max(0, i - 19); j <= i; j++) { vSum += raw[j][5]; vCnt++; }
      const vr = vCnt && vSum > 0 ? v / (vSum / vCnt) : 1;
      let bbB = null;
      if (ma20 !== null) {
        let sq = 0; for (let j = i - 19; j <= i; j++) sq += (raw[j][4] - ma20) ** 2;
        const sd = Math.sqrt(sq / 20); if (sd > 0) bbB = (c - (ma20 - 2 * sd)) / (4 * sd);
      }
      bars.push([dt, o, h, l, c, v, ma5, ma20, ma60, rsi, kCurr, dCurr, bias20, vr, bbB, 0, 0, 0]);
    }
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

  function renderSetupsTab() {
    document.getElementById("setup-cards-grid").innerHTML = DATA.setupDefs
      .map((s) => {
        const isLow = s.direction === "LOW", o = s.out_of_sample, ins = s.in_sample, idx = s.full_indices;
        const iconSvg = isLow
          ? '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><polygon points="5,1 9.5,9 0.5,9" fill="currentColor"/></svg>'
          : '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><polygon points="5,9 9.5,1 0.5,1" fill="currentColor"/></svg>';
        return `<article class="setup-card">
          <div class="setup-card-head">
            <h3>${s.id} · ${s.name}</h3>
            <span class="setup-badge ${isLow ? "badge-low" : "badge-high"}">${iconSvg}${isLow ? "波段低點" : "波段高點"}</span>
          </div>
          <div class="setup-card-body">
            <p class="setup-summary">${s.summary}</p>
            <div class="setup-formula num">${s.formula_text}</div>
          </div>
          <div class="setup-metrics-grid num">
            <div class="mini-stat"><div class="k">OOS 命中率 (IS)</div><div class="v ${isLow ? "text-up" : "text-dn"}">${o.hit_rate_pct}% <small style="color:var(--muted);font-weight:400">(${ins.hit_rate_pct}%)</small></div></div>
            <div class="mini-stat"><div class="k">OOS Lift 倍數</div><div class="v">${o.lift}x</div></div>
            <div class="mini-stat"><div class="k">價差誤差中位數</div><div class="v">${o.median_price_err_pct}%</div></div>
            <div class="mini-stat"><div class="k">延遲天數中位數</div><div class="v">${o.median_lag_days} 日</div></div>
            <div class="mini-stat"><div class="k">OOS 觸發次數</div><div class="v">${o.signals}</div></div>
            <div class="mini-stat"><div class="k">大盤全期命中率</div><div class="v">${idx.hit_rate_pct}%</div></div>
          </div>
        </article>`;
      }).join("");

    const g = DATA.summaryByGroup;
    document.getElementById("robust-tbody").innerHTML = ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]
      .map((sid) => {
        const is = g.IS_STOCKS_ATR[sid], a = g.OOS_STOCKS_ATR[sid], pct = g.OOS_STOCKS_PCT[sid], nx = g.OOS_STOCKS_ATR_NO_EXDIV[sid], idx = g.FULL_INDICES_ATR[sid];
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
      }).join("");
  }

  function drawHistogram(canvasId, values, bins, color, unitLabel) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || document.getElementById("panel-setups").hidden) return;
    const { ctx, w, h } = resizeCanvasHiDPI(canvas, 225);
    const cBg = getCSSVar("--surface", "#ffffff");
    const cGrid = getCSSVar("--chart-grid", "#e2e8f0");
    const cAxis = getCSSVar("--chart-axis", "#475569");
    const cText = getCSSVar("--text", "#0f172a");
    const fontNum = getCSSVar("--font-num", "monospace");

    ctx.fillStyle = cBg; ctx.fillRect(0, 0, w, h);
    if (!values || !values.length) {
      ctx.fillStyle = cAxis; ctx.font = "13px " + getCSSVar("--font-ui", "sans-serif"); ctx.textAlign = "center";
      ctx.fillText("無足夠樣本", w / 2, h / 2); return;
    }
    const counts = bins.map(() => 0);
    for (const v of values) for (let i = 0; i < bins.length; i++) if (v >= bins[i].min && v < bins[i].max) { counts[i]++; break; }
    const maxC = Math.max(1, ...counts);
    const padL = 38, padR = 14, padT = 30, padB = 34;
    const pw = w - padL - padR, ph = h - padT - padB, bw = pw / bins.length;

    ctx.save();
    ctx.strokeStyle = cGrid;
    ctx.setLineDash([3, 3]);
    ctx.font = "11px " + fontNum;
    ctx.fillStyle = cAxis;
    ctx.textAlign = "right";
    for (let g = 0; g <= 3; g++) {
      const y = Math.round(padT + ph - (ph * g) / 3) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillText(`${Math.round((maxC * g) / 3)}`, padL - 7, y + 4);
    }
    ctx.restore();

    ctx.textAlign = "center";
    ctx.font = "11px " + fontNum;
    bins.forEach((b, i) => {
      const bh = (counts[i] / maxC) * ph;
      const x = padL + i * bw + 4;
      const barW = Math.max(3, bw - 8);
      const y = padT + ph - bh;
      ctx.fillStyle = color;
      if (bh > 0) {
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(x, y, barW, bh, [3, 3, 0, 0]) : ctx.rect(x, y, barW, bh);
        ctx.fill();
      }
      ctx.fillStyle = cAxis;
      ctx.fillText(b.label, padL + (i + 0.5) * bw, h - 13);
      if (counts[i] > 0) {
        ctx.fillStyle = cText;
        ctx.fillText(`${((counts[i] / values.length) * 100).toFixed(0)}%`, padL + (i + 0.5) * bw, Math.max(18, y - 5));
      }
    });
    ctx.textAlign = "right"; ctx.fillStyle = cAxis;
    ctx.fillText(`n=${values.length}（${unitLabel}）`, w - padR, 14);
  }

  function drawDistributions() {
    const sid = document.getElementById("dist-setup-select").value;
    const dist = DATA.oosDistributions[sid] || { errors: [], lags: [] };
    const col = sid.startsWith("L") ? getCSSVar("--tw-up", "#be123c") : getCSSVar("--tw-dn", "#047857");
    drawHistogram("hist-error-canvas", dist.errors, [
      { min: -999, max: 0, label: "<0%" }, { min: 0, max: 2, label: "0-2%" }, { min: 2, max: 4, label: "2-4%" },
      { min: 4, max: 6, label: "4-6%" }, { min: 6, max: 9, label: "6-9%" }, { min: 9, max: 14, label: "9-14%" }, { min: 14, max: 999, label: "≥14%" },
    ], col, "價差誤差");
    drawHistogram("hist-lag-canvas", dist.lags, [
      { min: -3, max: -1, label: "-3~-2" }, { min: -1, max: 1, label: "-1~0" }, { min: 1, max: 3, label: "1~2" },
      { min: 3, max: 5, label: "3~4" }, { min: 5, max: 7, label: "5~6" }, { min: 7, max: 9, label: "7~8" }, { min: 9, max: 11, label: "9~10" },
    ], getCSSVar("--accent", "#0b57a4"), "延遲日");
  }

  const collator = new Intl.Collator("zh-Hant-TW", { numeric: true, sensitivity: "base" });

  function renderFeatureTable() {
    const dir = document.getElementById("feat-dir-filter").value;
    const rows = DATA.featureDiscovery.filter((r) => dir === "ALL" || r.direction === dir).slice().sort((a, b) => Number(b.lift) - Number(a.lift));
    document.getElementById("feat-tbody").innerHTML = rows.map((r) => `<tr>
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
    </tr>`).join("");
  }

  function setupSortableFeatureTable() {
    const table = document.getElementById("feat-table"), tbody = document.getElementById("feat-tbody"), status = document.getElementById("feat-sort-live");
    function sortBy(button) {
      const th = button.closest("th");
      const dir = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
      for (const h of table.tHead.rows[0].cells) h.removeAttribute("aria-sort");
      th.setAttribute("aria-sort", dir);
      const idx = th.cellIndex, type = th.dataset.type || "text", factor = dir === "ascending" ? 1 : -1;
      const trs = [...tbody.rows];
      trs.sort((a, b) => {
        const va = a.cells[idx].dataset.value ?? a.cells[idx].textContent.trim();
        const vb = b.cells[idx].dataset.value ?? b.cells[idx].textContent.trim();
        return factor * (type === "number" ? Number(va) - Number(vb) : collator.compare(va, vb));
      });
      for (const row of trs) {
        if (typeof tbody.moveBefore === "function") tbody.moveBefore(row, null);
        else tbody.appendChild(row);
      }
      status.textContent = `已依 ${button.textContent.trim()} ${dir === "ascending" ? "遞增" : "遞減"} 排序，共 ${trs.length} 筆`;
    }
    table.addEventListener("command", (e) => { if (e.command === "--sort") sortBy(e.source); });
    if (!("commandForElement" in HTMLButtonElement.prototype)) {
      for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) btn.addEventListener("click", () => sortBy(btn));
    }
  }

  function renderScannerTab() {
    const b = DATA.latestBreadth;
    document.getElementById("breadth-gauges").innerHTML = [
      ["站上 20MA 比例（180 檔池）", b.breadth_ma20, ""],
      ["站上 60MA 比例（180 檔池）", b.breadth_ma60, ""],
      ["池內 RSI<30 超賣比例", b.breadth_rsi_lt30, "up"],
      ["池內 RSI>70 過熱比例", b.breadth_rsi_gt70, "dn"],
    ].map(([label, val, tone]) => {
      const pct = Math.max(0, Math.min(100, Number(val) || 0));
      return `<div class="gauge-card">
        <div class="gauge-head"><span>${label}</span><strong class="num">${fmt(val, 1)}%</strong></div>
        <div class="gauge-track" role="progressbar" aria-label="${label}" aria-valuenow="${pct.toFixed(1)}" aria-valuemin="0" aria-valuemax="100">
          <div class="gauge-fill ${tone}" style="width:${pct}%"></div>
        </div>
      </div>`;
    }).join("");
    renderScannerRows();
  }

  function renderScannerRows() {
    const mkt = document.getElementById("scan-mkt-filter").value;
    const dir = document.getElementById("scan-dir-filter").value;
    const kw = document.getElementById("scan-search").value.trim().toLowerCase();
    const list = DATA.latestSignals.filter((r) => {
      if (mkt !== "ALL" && r.market !== mkt) return false;
      if (dir === "LOW" && r.direction !== "LOW") return false;
      if (dir === "HIGH" && r.direction !== "HIGH") return false;
      if (["L1", "L2", "L3", "H1", "H2", "H3"].includes(dir) && r.setup_id !== dir) return false;
      if (kw && !r.code.toLowerCase().includes(kw) && !r.name.toLowerCase().includes(kw)) return false;
      return true;
    });
    const maxRender = 400;
    const shown = list.slice(0, maxRender);
    document.getElementById("scan-count").textContent =
      `符合條件：${list.length} 筆${list.length > maxRender ? `（顯示最新前 ${maxRender} 筆）` : ""}`;
    if (!shown.length) {
      document.getElementById("scan-tbody").innerHTML =
        `<tr><td colspan="11" style="text-align:center;padding:1.5rem;color:var(--muted);">目前篩選條件下無近期觸發訊號，請放寬市場別、條件或搜尋關鍵字。</td></tr>`;
      return;
    }
    document.getElementById("scan-tbody").innerHTML = shown.map((r) => {
      const bClass = r.direction === "LOW" ? "badge-low" : "badge-high";
      const biasCls = Number(r.bias20) >= 0 ? "text-up" : "text-dn";
      const rsCls = Number(r.rs_20d) >= 0 ? "text-up" : "text-dn";
      return `<tr>
        <td class="num">${r.date}</td>
        <th scope="row"><button type="button" class="stock-link num" data-jump="${r.code}">${r.code}</button></th>
        <td>${r.name}</td>
        <td>${r.market}</td>
        <td><span class="setup-badge ${bClass}">${r.setup_id}</span></td>
        <td class="num num-col">${fmt(r.close)}</td>
        <td class="num num-col ${biasCls}">${fmt(r.bias20)}%</td>
        <td class="num num-col">${fmt(r.rsi14, 1)}</td>
        <td class="num num-col">${fmt(r.kd_k, 1)}</td>
        <td class="num num-col ${rsCls}">${fmt(r.rs_20d)}%</td>
        <td class="num num-col">${fmt(r.breadth_ma20, 1)}%</td>
      </tr>`;
    }).join("");
  }

  document.getElementById("scan-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-jump]");
    if (!btn) return;
    const code = btn.dataset.jump;
    document.getElementById("symbol-filter").value = "";
    populateSymbolSelect("");
    activateTab(document.getElementById("tab-chart"));
    selectSymbol(code);
  });

  function drawAllVisibleCharts() {
    drawMainAndSubCharts();
    drawDistributions();
  }

  // 事件綁定
  let filterDebounce = null;
  document.getElementById("symbol-filter").addEventListener("input", (e) => {
    const val = e.target.value;
    const shown = populateSymbolSelect(val);
    clearTimeout(filterDebounce);
    const kw = val.trim().toLowerCase();
    const exact = shown.find((s) => s.code.toLowerCase() === kw);
    if (exact || (kw && shown.length === 1)) {
      const target = (exact || shown[0]).code;
      filterDebounce = setTimeout(() => selectSymbol(target), 120);
    }
  });
  document.getElementById("symbol-filter").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const sel = document.getElementById("symbol-select");
      if (sel.value) selectSymbol(sel.value);
    }
  });
  document.getElementById("symbol-select").addEventListener("change", (e) => selectSymbol(e.target.value));
  document.getElementById("subpane-select").addEventListener("change", (e) => { state.subpane = e.target.value; drawMainAndSubCharts(); });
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
    document.getElementById(id).addEventListener("change", (e) => { state[key] = e.target.checked; drawMainAndSubCharts(); });
  });

  [
    ["sld-b-panic", "val-b-panic", "bPanic"], ["sld-b-hot", "val-b-hot", "bHot"],
    ["sld-rsi-os", "val-rsi-os", "rsiOs"], ["sld-rsi-ob", "val-rsi-ob", "rsiOb"], ["sld-cooldown", "val-cooldown", "cooldown"],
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
    const file = e.target.files?.[0]; if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseCSVText(String(reader.result || ""), file.name);
        symbolMap.set(parsed.code, parsed);
        if (!catalogMap.has(parsed.code)) {
          const entry = { code: parsed.code, name: parsed.name, market: "CSV" };
          catalog.unshift(entry);
          catalogMap.set(parsed.code, entry);
        }
        state.activeCode = parsed.code;
        state.endIdx = -1;
        state.viewBars = 0;
        document.getElementById("symbol-filter").value = "";
        populateSymbolSelect("");
        syncSymbolSelect(parsed.code);
        showAlert("");
        drawMainAndSubCharts();
      } catch (err) {
        showAlert(`CSV 匯入失敗：${err.message || err}`);
      } finally { e.target.value = ""; }
    };
    reader.onerror = () => showAlert("無法讀取選取的檔案，請確認檔案格式。");
    reader.readAsText(file, "utf-8");
  });

  document.getElementById("dist-setup-select").addEventListener("change", drawDistributions);
  document.getElementById("feat-dir-filter").addEventListener("change", renderFeatureTable);
  document.getElementById("scan-mkt-filter").addEventListener("change", renderScannerRows);
  document.getElementById("scan-dir-filter").addEventListener("change", renderScannerRows);
  document.getElementById("scan-search").addEventListener("input", renderScannerRows);

  bindCanvasInteractions(document.getElementById("main-chart-canvas"));
  bindCanvasInteractions(document.getElementById("sub-chart-canvas"));

  let resizeTimer = null;
  window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(drawAllVisibleCharts, 120); });

  syncThemeUI();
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
