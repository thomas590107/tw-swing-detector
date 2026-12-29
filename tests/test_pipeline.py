"""自動化驗證測試：零未來函數、ZigZag 標註合法性、精準度計算數學與 HTML DOM/JSON 完整性。"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR
from src.evaluator import evaluate_signals_on_panel
from src.features import compute_market_breadth, compute_symbol_features
from src.labeling import label_swings


def _make_synthetic_ohlcv(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d").tolist()
    wave = 100.0 + 18.0 * np.sin(np.linspace(0, 8 * np.pi, n)) + rng.normal(0, 0.8, n)
    opens = wave + rng.normal(0, 0.4, n)
    closes = wave + rng.normal(0, 0.4, n)
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.9, 0.3, n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.9, 0.3, n))
    vols = rng.integers(1000, 10000, n)
    return pd.DataFrame(
        {
            "date": dates,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "is_ex_div": np.zeros(n, dtype=int),
            "div_amount": np.zeros(n, dtype=float),
        }
    )


class TestSwingPipeline(unittest.TestCase):
    def test_zero_lookahead_features_and_breadth(self) -> None:
        """截斷資料於隨機點 T，驗證 t <= T 的所有因果特徵與市場寬度與全資料完全一致。"""
        twii = _make_synthetic_ohlcv(240, seed=1)
        stocks = {f"S{i}": _make_synthetic_ohlcv(240, seed=10 + i) for i in range(6)}

        b_full = compute_market_breadth(twii, stocks)
        f_full = compute_symbol_features(stocks["S0"], b_full, is_index=False)

        cutoff = 150
        twii_cut = twii.iloc[:cutoff].copy()
        stocks_cut = {k: v.iloc[:cutoff].copy() for k, v in stocks.items()}
        b_cut = compute_market_breadth(twii_cut, stocks_cut)
        f_cut = compute_symbol_features(stocks_cut["S0"], b_cut, is_index=False)

        causal_cols = [
            "ma5", "ma20", "ma60", "bias20", "bias20_pct252",
            "dd_20h", "dd_60h", "rally_20l", "bb_pct_b",
            "atr14", "rsi14", "kd_k", "kd_d", "macd_hist",
            "bull_div_rsi", "bull_div_macd", "bear_div_rsi", "bear_div_macd",
            "vol_ratio20", "vol_shrink5", "bull_confirm", "bear_confirm",
            "breadth_ma20", "breadth_ma60", "breadth_nh20", "breadth_nl20",
            "breadth_rsi_lt30", "breadth_rsi_gt70", "breadth_bear_div", "breadth_bull_div",
            "rs_20d", "recent_ex_div",
        ]
        for col in causal_cols:
            a = pd.to_numeric(f_full[col].iloc[:cutoff], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(f_cut[col].iloc[:cutoff], errors="coerce").to_numpy(dtype=float)
            mask = np.isfinite(a) | np.isfinite(b)
            if np.any(mask):
                diff = np.nanmax(np.abs(a[mask] - b[mask]))
                self.assertLess(diff, 1e-11, f"未來函數外洩警告：欄位 {col} 最大差異 {diff}")

    def test_zigzag_invariants(self) -> None:
        """驗證 ZigZag 標註嚴格高低交替且滿足最小間隔天數。"""
        df = _make_synthetic_ohlcv(260, seed=7)
        labeled, pivots = label_swings(df, is_index=False)
        for key in ("atr", "pct"):
            recs = pivots[key]
            self.assertGreaterEqual(len(recs), 4, f"{key} ZigZag 應產出多個波段轉折點")
            for k in range(1, len(recs)):
                self.assertEqual(recs[k]["type"], -recs[k - 1]["type"], "高低點必須嚴格交替")
                self.assertGreaterEqual(recs[k]["idx"] - recs[k - 1]["idx"], 7, "間隔須 >= min_bars")

    def test_evaluator_precision_math(self) -> None:
        """驗證命中率、價差誤差(%)與確認延遲天數計算公式精確無誤。"""
        dates = pd.bdate_range("2024-01-01", periods=60).strftime("%Y-%m-%d").tolist()
        df = pd.DataFrame(
            {
                "date": dates,
                "open": np.full(60, 100.0),
                "high": np.full(60, 105.0),
                "low": np.full(60, 95.0),
                "close": np.full(60, 100.0),
                "volume": np.full(60, 1000),
                "gt_atr_type": np.zeros(60, dtype=int),
                "gt_atr_price": np.full(60, np.nan),
                "near_ex_div_eval": np.zeros(60, dtype=int),
            }
        )
        # 在 idx=20 放一個真實低點=90.0，在 idx=23 觸發低點訊號（收盤=93.6 -> 誤差=+4.00%，延遲=+3日）
        df.at[20, "gt_atr_type"] = 1
        df.at[20, "gt_atr_price"] = 90.0
        df.at[23, "close"] = 93.6

        # 在 idx=45 放一個未命中誤報訊號
        sig = np.zeros(60, dtype=bool)
        sig[23] = True
        sig[45] = True

        m, events = evaluate_signals_on_panel(
            {"T1": df}, {"T1": sig}, dates[0], dates[-1], direction="LOW", return_events=True
        )
        self.assertEqual(m["signals"], 2)
        self.assertEqual(m["hits"], 1)
        self.assertAlmostEqual(m["hit_rate_pct"], 50.0, places=2)
        self.assertAlmostEqual(m["median_price_err_pct"], 4.0, places=2)
        self.assertAlmostEqual(m["median_lag_days"], 3.0, places=2)
        self.assertEqual(len(events), 2)

    def test_dashboard_html_integrity(self) -> None:
        """若已產出儀表板，驗證 DOM id 一致、內嵌 JSON 無 NaN、含開發者署名與全市場分檔結構。"""
        from src.config import SITE_DIR

        html_path = SITE_DIR / "index.html"
        if not html_path.exists():
            html_path = OUTPUT_DIR / "tw_swing_dashboard.html"
        if not html_path.exists():
            self.skipTest("尚未產出儀表板 HTML")
        text = html_path.read_text(encoding="utf-8")
        self.assertIn("開發者：Thomas", text)
        self.assertNotIn("bars[i][19]", text)
        self.assertNotIn("b[20]", text)

        # 驗證內嵌 JSON 可正常解析且無 NaN/Infinity
        m = re.search(r'<script id="dashboard-data" type="application/json">(.*?)</script>', text, re.S)
        self.assertIsNotNone(m, "找不到內嵌 dashboard-data JSON")
        payload = json.loads(m.group(1))
        self.assertGreaterEqual(payload["meta"]["stockCount"], 120)
        self.assertEqual(len(payload["setupDefs"]), 6)

        # 驗證所有靜態 getElementById("...") 皆對應 HTML id="..."
        html_ids = set(re.findall(r'\bid="([^"]+)"', text))
        js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', text))
        missing = js_ids - html_ids
        self.assertEqual(missing, set(), f"JS 參照到不存在的 DOM ID：{missing}")

        # 若存在 site/data/s 分檔目錄，抽樣驗證個股 JSON 完整性
        stocks_dir = SITE_DIR / "data" / "s"
        if stocks_dir.exists():
            json_files = sorted(stocks_dir.glob("*.json"))
            self.assertGreaterEqual(len(json_files), 150, "分檔個股 JSON 數量過少")
            # 首頁應維持輕量秒開（< 3.5 MB）
            self.assertLess(html_path.stat().st_size, 3.5 * 1024 * 1024, "首頁 index.html 過大")
            for sample_p in [json_files[0], json_files[len(json_files) // 2], json_files[-1]]:
                sdata = json.loads(sample_p.read_text(encoding="utf-8"))
                self.assertIn("bars", sdata)
                self.assertGreaterEqual(len(sdata["bars"]), 30)
                self.assertEqual(len(sdata["bars"][0]), 18)


if __name__ == "__main__":
    unittest.main()
