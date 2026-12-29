"""一鍵執行入口：抓取台股資料 → 雙標準答案標註 → 無未來函數特徵計算 → 反向探勘與樣本外驗證 → 產出報告與獨立 HTML 儀表板。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd

from src.build_dashboard import build_dashboard_html
from src.config import OUTPUT_DIR
from src.data_fetcher import load_all_data
from src.features import compute_market_breadth, compute_symbol_features
from src.labeling import label_swings
from src.miner import calibrate_and_evaluate, export_latest_signals, run_feature_discovery, write_research_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("pipeline")


def main() -> int:
    parser = argparse.ArgumentParser(description="台灣股市大盤與個股波段高低點量化研究管線")
    parser.add_argument("--refresh", action="store_true", help="強制重新向官方與公開端點下載最新資料")
    parser.add_argument("--use-cache", action="store_true", help="僅讀取本地快取資料（秒級重跑研究與儀表板）")
    args = parser.parse_args()

    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 資料載入／下載
    universe_df, twii_df, otc_df, stock_dfs = load_all_data(refresh=args.refresh, use_cache=args.use_cache)
    latest_date = str(twii_df["date"].max())

    # 2. 計算 180 檔大盤市場寬度（零未來函數）
    LOGGER.info("計算 180 檔市場寬度與寬度背離指標...")
    breadth_df = compute_market_breadth(twii_df, stock_dfs)
    breadth_df.to_csv(OUTPUT_DIR / "market_breadth.csv", index=False, encoding="utf-8-sig")

    # 3. 標註 Ground Truth 與計算全體個股／大盤特徵
    LOGGER.info("執行 ATR 自適應／固定百分比 ZigZag 標註與無未來函數特徵工程...")
    index_panel: Dict[str, pd.DataFrame] = {}
    for code, idf in [("^TWII", twii_df), ("OTC", otc_df)]:
        labeled, _ = label_swings(idf, is_index=True)
        index_panel[code] = compute_symbol_features(labeled, breadth_df, is_index=True)

    stock_panel: Dict[str, pd.DataFrame] = {}
    for code, sdf in stock_dfs.items():
        labeled, _ = label_swings(sdf, is_index=False)
        stock_panel[code] = compute_symbol_features(labeled, breadth_df, is_index=False)

    # 4. In-Sample 單因子反向探勘
    feature_df = run_feature_discovery(stock_panel, end_date=latest_date)

    # 5. In-Sample 校正 6 組實戰條件組合 + Out-of-Sample 多維度驗證
    eval_result = calibrate_and_evaluate(stock_panel, index_panel, latest_date=latest_date)

    # 6. 最新 10 日訊號掃描與市場寬度快照
    latest_signals = export_latest_signals(universe_df, stock_panel, index_panel, eval_result["raw_masks"], lookback_days=10)
    last_b = breadth_df.iloc[-1]
    latest_breadth = {
        "date": str(last_b["date"]),
        "taiex_close": round(float(last_b["taiex_close"]), 2) if np.isfinite(last_b["taiex_close"]) else 0.0,
        "breadth_ma20": round(float(last_b["breadth_ma20"]), 1) if np.isfinite(last_b["breadth_ma20"]) else 0.0,
        "breadth_ma60": round(float(last_b["breadth_ma60"]), 1) if np.isfinite(last_b["breadth_ma60"]) else 0.0,
        "breadth_nh20": round(float(last_b["breadth_nh20"]), 1) if np.isfinite(last_b["breadth_nh20"]) else 0.0,
        "breadth_nl20": round(float(last_b["breadth_nl20"]), 1) if np.isfinite(last_b["breadth_nl20"]) else 0.0,
        "breadth_rsi_lt30": round(float(last_b["breadth_rsi_lt30"]), 1) if np.isfinite(last_b["breadth_rsi_lt30"]) else 0.0,
        "breadth_rsi_gt70": round(float(last_b["breadth_rsi_gt70"]), 1) if np.isfinite(last_b["breadth_rsi_gt70"]) else 0.0,
    }

    # 7. 產出 Markdown 報告與獨立單一 HTML 儀表板
    write_research_report(eval_result, feature_df, latest_signals, latest_breadth)
    html_path = build_dashboard_html(
        universe_df, index_panel, stock_panel, eval_result, feature_df, latest_signals, latest_breadth
    )

    elapsed = time.time() - t0
    print("\n================ 研究管線執行摘要 ================")
    print(f"耗時：{elapsed:.1f} 秒 ｜ 有效個股：{len(stock_panel)} 檔 ｜ 最新日期：{latest_date}")
    print(f"最新市場寬度：站上20MA={latest_breadth['breadth_ma20']}% ｜ 站上60MA={latest_breadth['breadth_ma60']}%")
    s = eval_result["summary_by_group"]
    for sid in ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]:
        a = s["OOS_STOCKS_ATR"][sid]
        idx = s["FULL_INDICES_ATR"][sid]
        print(
            f"  {sid:5s} | OOS命中率={a['hit_rate_pct']:5.1f}% (Lift {a['lift']:.2f}x, n={a['signals']:4d}) "
            f"| 誤差中位數={a['median_price_err_pct']:5.2f}% | 延遲={a['median_lag_days']:4.1f}日 "
            f"| 大盤全期={idx['hit_rate_pct']:5.1f}% ({idx['hits']}/{idx['signals']})"
        )
    print(f"獨立儀表板：{html_path}")
    print("==================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
