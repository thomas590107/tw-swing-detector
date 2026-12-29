"""一鍵執行入口：180 檔核心研究＋全部上市櫃約 1,900 檔近 5 年分檔建置與靜態網站輸出。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Dict

import numpy as np
import pandas as pd

from src.build_dashboard import build_full_market_site
from src.config import OUTPUT_DIR
from src.data_fetcher import load_all_data, load_full_market_stocks
from src.features import compute_market_breadth, compute_symbol_features
from src.labeling import label_swings
from src.miner import calibrate_and_evaluate, run_feature_discovery, write_research_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("pipeline")


def main() -> int:
    parser = argparse.ArgumentParser(description="台灣股市大盤與全上市櫃波段高低點量化研究管線")
    parser.add_argument("--refresh", action="store_true", help="強制重新向官方與公開端點更新最新資料")
    parser.add_argument("--use-cache", action="store_true", help="僅讀取本地快取資料（秒級重跑研究與站點）")
    parser.add_argument("--core-only", action="store_true", help="僅處理 180 檔核心寬度池（略過其餘上市櫃個股）")
    args = parser.parse_args()

    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 核心 180 檔寬度池＋大盤雙指數（10 年完整日線）
    universe_df, twii_df, otc_df, core_stock_dfs = load_all_data(refresh=args.refresh, use_cache=args.use_cache)
    latest_date = str(twii_df["date"].max())

    # 2. 計算 180 檔大盤市場寬度（零未來函數）
    LOGGER.info("計算 180 檔市場寬度與寬度背離指標...")
    breadth_df = compute_market_breadth(twii_df, core_stock_dfs)
    breadth_df.to_csv(OUTPUT_DIR / "market_breadth.csv", index=False, encoding="utf-8-sig")

    # 3. 標註 Ground Truth 與計算核心 180 檔及大盤雙指數特徵
    LOGGER.info("執行 ATR 自適應／固定百分比 ZigZag 標註與無未來函數特徵工程...")
    index_panel: Dict[str, pd.DataFrame] = {}
    for code, idf in [("^TWII", twii_df), ("OTC", otc_df)]:
        labeled, _ = label_swings(idf, is_index=True)
        index_panel[code] = compute_symbol_features(labeled, breadth_df, is_index=True)

    core_stock_panel: Dict[str, pd.DataFrame] = {}
    for code, sdf in core_stock_dfs.items():
        labeled, _ = label_swings(sdf, is_index=False)
        core_stock_panel[code] = compute_symbol_features(labeled, breadth_df, is_index=False)

    # 4. In-Sample 單因子反向探勘與 6 組實戰 Setup 校正＋Out-of-Sample 驗證
    feature_df = run_feature_discovery(core_stock_panel, end_date=latest_date)
    eval_result = calibrate_and_evaluate(core_stock_panel, index_panel, latest_date=latest_date)

    # 5. 載入／更新全部上市櫃普通股（近 5 年日線）
    all_stocks_df = None
    full_stock_dfs = None
    if not args.core_only:
        all_stocks_df, full_stock_dfs = load_full_market_stocks(
            core_stock_dfs=core_stock_dfs,
            latest_twii_date=latest_date,
            refresh=args.refresh,
            use_cache=args.use_cache,
        )

    last_row = breadth_df.iloc[-1]
    valid_b = breadth_df[breadth_df["breadth_ma20"].notna()]
    last_b = valid_b.iloc[-1] if len(valid_b) else last_row
    latest_breadth = {
        "date": str(last_row["date"]),
        "taiex_close": round(float(last_row["taiex_close"]), 2) if np.isfinite(last_row["taiex_close"]) else 0.0,
        "breadth_ma20": round(float(last_b["breadth_ma20"]), 1) if np.isfinite(last_b["breadth_ma20"]) else 0.0,
        "breadth_ma60": round(float(last_b["breadth_ma60"]), 1) if np.isfinite(last_b["breadth_ma60"]) else 0.0,
        "breadth_nh20": round(float(last_b["breadth_nh20"]), 1) if np.isfinite(last_b["breadth_nh20"]) else 0.0,
        "breadth_nl20": round(float(last_b["breadth_nl20"]), 1) if np.isfinite(last_b["breadth_nl20"]) else 0.0,
        "breadth_rsi_lt30": round(float(last_b["breadth_rsi_lt30"]), 1) if np.isfinite(last_b["breadth_rsi_lt30"]) else 0.0,
        "breadth_rsi_gt70": round(float(last_b["breadth_rsi_gt70"]), 1) if np.isfinite(last_b["breadth_rsi_gt70"]) else 0.0,
    }

    # 6. 建置全市場靜態站點（site/index.html + site/data/s/{code}.json）並彙整全市場最新 10 日訊號
    site_index, all_latest_signals, queryable_count = build_full_market_site(
        universe_df=universe_df,
        index_panel=index_panel,
        core_stock_panel=core_stock_panel,
        breadth_df=breadth_df,
        eval_result=eval_result,
        feature_df=feature_df,
        latest_breadth=latest_breadth,
        all_stocks_df=all_stocks_df,
        full_stock_dfs=full_stock_dfs,
    )

    # 7. 產出完整研究報告
    write_research_report(eval_result, feature_df, all_latest_signals, latest_breadth)

    elapsed = time.time() - t0
    print("\n================ 全市場研究管線執行摘要 ================")
    print(f"耗時：{elapsed:.1f} 秒 ｜ 核心寬度池：{len(core_stock_panel)} 檔 ｜ 全市場可查詢：{queryable_count} 檔 ｜ 最新日期：{latest_date}")
    print(f"最新市場寬度：站上20MA={latest_breadth['breadth_ma20']}% ｜ 站上60MA={latest_breadth['breadth_ma60']}% ｜ 近10日全市場訊號={len(all_latest_signals)} 筆")
    s = eval_result["summary_by_group"]
    for sid in ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]:
        a = s["OOS_STOCKS_ATR"][sid]
        idx = s["FULL_INDICES_ATR"][sid]
        print(
            f"  {sid:5s} | OOS命中率={a['hit_rate_pct']:5.1f}% (Lift {a['lift']:.2f}x, n={a['signals']:4d}) "
            f"| 誤差中位數={a['median_price_err_pct']:5.2f}% | 延遲={a['median_lag_days']:4.1f}日 "
            f"| 大盤全期={idx['hit_rate_pct']:5.1f}% ({idx['hits']}/{idx['signals']})"
        )
    print(f"靜態站點主頁：{site_index}")
    print("========================================================\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
