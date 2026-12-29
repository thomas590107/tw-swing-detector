"""反向特徵探勘、精簡實戰條件組合（Rule-based Setups）校正與樣本外驗證報告產出模組。"""

from __future__ import annotations

import json
import logging
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import (
    IN_SAMPLE_END,
    OUT_OF_SAMPLE_START,
    OUTPUT_DIR,
    SIGNAL_COOLDOWN_BARS,
    STUDY_START_DATE,
)
from .evaluator import apply_cooldown, compute_baseline_density, evaluate_signals_on_panel

LOGGER = logging.getLogger(__name__)


def _single_feature_candidates() -> List[Tuple[str, str, str, Callable[[pd.DataFrame], np.ndarray]]]:
    """定義約 32 個候選單因子條件供 In-Sample（2017–2022）反向探勘。"""
    return [
        # --- 低點候選因子 (LOW) ---
        ("LOW", "B_MA20_LT20", "大盤站上20MA比例 < 20%", lambda d: (d["breadth_ma20"] < 20).to_numpy()),
        ("LOW", "B_MA20_LT28", "大盤站上20MA比例 < 28%", lambda d: (d["breadth_ma20"] < 28).to_numpy()),
        ("LOW", "B_MA60_LT25", "大盤站上60MA比例 < 25%", lambda d: (d["breadth_ma60"] < 25).to_numpy()),
        ("LOW", "B_RSI30_GT25", "池內RSI<30超賣比例 > 25%", lambda d: (d["breadth_rsi_lt30"] > 25).to_numpy()),
        ("LOW", "B_NL20_GT25", "池內創20日新低比例 > 25%", lambda d: (d["breadth_nl20"] > 25).to_numpy()),
        ("LOW", "B_BULL_DIV", "大盤市場寬度底背離", lambda d: (d["breadth_bull_div"] == 1).to_numpy()),
        ("LOW", "RSI_LT30", "個股 RSI(14) < 30", lambda d: (d["rsi14"] < 30).to_numpy()),
        ("LOW", "RSI_LT35_CONF", "RSI(14) < 35 且站回/轉強確認", lambda d: ((d["rsi14"].rolling(5, min_periods=1).min() < 35) & (d["bull_confirm"] == 1)).to_numpy()),
        ("LOW", "KD_LOW_GC", "KD K<25 且黃金交叉", lambda d: ((d["kd_k"] < 25) & (d["kd_gold_cross"] == 1)).to_numpy()),
        ("LOW", "BIAS20_PCT_LT10", "20MA乖離處於近1年最低10%", lambda d: (d["bias20_pct252"] < 10).to_numpy()),
        ("LOW", "BIAS20_LT_N10", "20MA乖離 < -10%", lambda d: (d["bias20"] < -10).to_numpy()),
        ("LOW", "BB_LOWER_BRK", "布林通道 %B < 0.05", lambda d: (d["bb_pct_b"] < 0.05).to_numpy()),
        ("LOW", "BULL_DIV_RSI", "RSI 價破低指標未破低（底背離）", lambda d: (d["bull_div_rsi"] == 1).to_numpy()),
        ("LOW", "BULL_DIV_MACD", "MACD 柱狀體底背離", lambda d: (d["bull_div_macd"] == 1).to_numpy()),
        ("LOW", "CLIMAX_SHADOW_L", "爆量(>1.6x)長下影(>0.40)洗盤", lambda d: ((d["vol_ratio20"] > 1.6) & (d["lower_shadow_ratio"] > 0.40) & (d["dd_20h"] < -5)).to_numpy()),
        ("LOW", "DD60_18_CONF", "距60日高回撤>18% 且轉強確認", lambda d: ((d["dd_60h"] < -18) & (d["bull_confirm"] == 1)).to_numpy()),
        # --- 高點候選因子 (HIGH) ---
        ("HIGH", "B_MA20_GT78", "大盤站上20MA比例 > 78%", lambda d: (d["breadth_ma20"] > 78).to_numpy()),
        ("HIGH", "B_MA20_GT70", "大盤站上20MA比例 > 70%", lambda d: (d["breadth_ma20"] > 70).to_numpy()),
        ("HIGH", "B_MA60_GT72", "大盤站上60MA比例 > 72%", lambda d: (d["breadth_ma60"] > 72).to_numpy()),
        ("HIGH", "B_RSI70_GT20", "池內RSI>70過熱比例 > 20%", lambda d: (d["breadth_rsi_gt70"] > 20).to_numpy()),
        ("HIGH", "B_NH20_GT25", "池內創20日新高比例 > 25%", lambda d: (d["breadth_nh20"] > 25).to_numpy()),
        ("HIGH", "B_BEAR_DIV", "大盤市場寬度頂背離", lambda d: (d["breadth_bear_div"] == 1).to_numpy()),
        ("HIGH", "RSI_GT70", "個股 RSI(14) > 70", lambda d: (d["rsi14"] > 70).to_numpy()),
        ("HIGH", "RSI_GT68_CONF", "近期RSI>68 且跌破/轉弱確認", lambda d: ((d["rsi14"].rolling(5, min_periods=1).max() > 68) & (d["bear_confirm"] == 1)).to_numpy()),
        ("HIGH", "KD_HIGH_DC", "KD K>75 且死亡交叉", lambda d: ((d["kd_k"] > 75) & (d["kd_dead_cross"] == 1)).to_numpy()),
        ("HIGH", "BIAS20_PCT_GT90", "20MA乖離處於近1年最高10%", lambda d: (d["bias20_pct252"] > 90).to_numpy()),
        ("HIGH", "BIAS20_GT_P12", "20MA乖離 > +12%", lambda d: (d["bias20"] > 12).to_numpy()),
        ("HIGH", "BB_UPPER_BRK", "布林通道 %B > 0.95", lambda d: (d["bb_pct_b"] > 0.95).to_numpy()),
        ("HIGH", "BEAR_DIV_RSI", "RSI 價創高指標未創高（頂背離）", lambda d: (d["bear_div_rsi"] == 1).to_numpy()),
        ("HIGH", "BEAR_DIV_MACD", "MACD 柱狀體頂背離", lambda d: (d["bear_div_macd"] == 1).to_numpy()),
        ("HIGH", "CLIMAX_SHADOW_H", "爆量(>1.6x)長上影(>0.40)滯漲", lambda d: ((d["vol_ratio20"] > 1.6) & (d["upper_shadow_ratio"] > 0.40) & (d["rally_20l"] > 6)).to_numpy()),
        ("HIGH", "RALLY60_25_CONF", "距60日低漲幅>25% 且轉弱確認", lambda d: ((d["rally_60l"] > 25) & (d["bear_confirm"] == 1)).to_numpy()),
    ]


def run_feature_discovery(stock_panel: Dict[str, pd.DataFrame], end_date: str) -> pd.DataFrame:
    """於 In-Sample（2017–2022）執行單因子反向探勘並產出排行榜。"""
    base_low = compute_baseline_density(stock_panel, STUDY_START_DATE, IN_SAMPLE_END, "LOW", "gt_atr_type")
    base_high = compute_baseline_density(stock_panel, STUDY_START_DATE, IN_SAMPLE_END, "HIGH", "gt_atr_type")

    rows: List[Dict[str, object]] = []
    for direction, fid, desc, fn in _single_feature_candidates():
        masks = {code: np.nan_to_num(fn(df).astype(float), nan=0.0).astype(bool) for code, df in stock_panel.items()}
        metrics, _ = evaluate_signals_on_panel(
            stock_panel,
            masks,
            start_date=STUDY_START_DATE,
            end_date=min(IN_SAMPLE_END, end_date),
            direction=direction,
            gt_col="gt_atr_type",
            price_col="gt_atr_price",
            baseline_density_pct=base_low if direction == "LOW" else base_high,
        )
        rows.append({"direction": direction, "feature_id": fid, "description": desc, **metrics})

    out_df = pd.DataFrame(rows).sort_values(["direction", "lift", "hit_rate_pct"], ascending=[True, False, False]).reset_index(drop=True)
    out_df.to_csv(OUTPUT_DIR / "feature_discovery.csv", index=False, encoding="utf-8-sig")
    LOGGER.info("完成 %d 個單因子 In-Sample 反向探勘", len(out_df))
    return out_df


def eval_setup_mask(df: pd.DataFrame, setup_id: str, params: Dict[str, float]) -> np.ndarray:
    """依據給定參數計算單一標的之實戰條件 Setup 原始觸發布林陣列（嚴格零未來函數）。"""
    is_idx = bool(int(df["is_index"].iloc[0])) if "is_index" in df.columns and len(df) > 0 else False
    bias_scale = 0.45 if is_idx else 1.0  # 指數波動約為個股 45%

    b20 = df["breadth_ma20"]
    b_rsi30 = df["breadth_rsi_lt30"]
    b_rsi70 = df["breadth_rsi_gt70"]
    b_bull_div = df["breadth_bull_div"] == 1
    b_bear_div = df["breadth_bear_div"] == 1
    b_nl20 = df["breadth_nl20"]
    b_nh20 = df["breadth_nh20"]

    rsi = df["rsi14"]
    rsi_min5 = rsi.rolling(5, min_periods=1).min()
    rsi_max5 = rsi.rolling(5, min_periods=1).max()
    kd_k = df["kd_k"]
    kd_min5 = kd_k.rolling(5, min_periods=1).min()
    kd_max5 = kd_k.rolling(5, min_periods=1).max()
    bias20 = df["bias20"]
    bias20_pct = df["bias20_pct252"]
    bb_min5 = df["bb_pct_b"].rolling(5, min_periods=1).min()
    bb_max5 = df["bb_pct_b"].rolling(5, min_periods=1).max()
    dd60 = df["dd_60h"]
    dd20 = df["dd_20h"]
    rally60 = df["rally_60l"]
    rally20 = df["rally_20l"]
    vol_r = df["vol_ratio20"]
    vol_sh5 = df["vol_shrink5"]
    lo_sh = df["lower_shadow_ratio"]
    hi_sh = df["upper_shadow_ratio"]
    bull_conf = df["bull_confirm"] == 1
    bear_conf = df["bear_confirm"] == 1
    reclaim5 = df["reclaim_ma5"] == 1
    break5 = df["break_ma5"] == 1
    rs20 = df["rs_20d"]
    not_exdiv = df["recent_ex_div"] == 0 if "recent_ex_div" in df.columns else pd.Series(True, index=df.index)

    if setup_id == "L1":
        # 大盤恐慌共振轉折低點
        b_panic = (b20.rolling(5, min_periods=1).min() <= params["b_panic"]) | (
            b_rsi30.rolling(5, min_periods=1).max() >= params["b_rsi_panic"]
        ) | (b_nl20.rolling(5, min_periods=1).max() >= 28.0) | (b_bull_div.rolling(3, min_periods=1).max() > 0)
        stock_os = (bias20.rolling(5, min_periods=1).min() <= -params["bias_os"] * bias_scale) | (
            rsi_min5 <= params["rsi_os"]
        )
        turn = bull_conf | ((df["kd_gold_cross"] == 1) & (kd_k < 45))
        mask = b_panic & stock_os & turn & not_exdiv

    elif setup_id == "L2":
        # 動能底背離與爆量洗盤止跌低點
        deep_pb = dd60 <= -params["dd60_min"] * bias_scale
        div_or_wash = (
            (df["bull_div_rsi"].rolling(4, min_periods=1).max() > 0)
            | (df["bull_div_macd"].rolling(4, min_periods=1).max() > 0)
            | (
                (vol_r.rolling(4, min_periods=1).max() >= params["wash_vol"])
                & (lo_sh.rolling(4, min_periods=1).max() >= 0.42)
                & (dd20 <= -6.0 * bias_scale)
            )
        )
        turn = bull_conf & (rsi_min5 <= params["rsi_cap"])
        mask = deep_pb & div_or_wash & turn & not_exdiv

    elif setup_id == "L3":
        # 多頭結構 / 相對強勢量縮回測支撐低點
        rs_or_trend = (df["close"] >= df["ma60"] * 0.96) | (rs20 >= 2.0) | (df["taiex_bias60"] > -2.0)
        pullback = (
            (bb_min5 <= params["bb_low"])
            | (bias20_pct.rolling(5, min_periods=1).min() <= params["pct_low"])
            | (kd_min5 <= params["kd_low"])
        ) & (dd20 <= -4.5 * bias_scale)
        shrink_or_gc = (vol_sh5 <= params["vol_shrink"]) | ((df["kd_gold_cross"] == 1) & (kd_k <= 35))
        turn = (reclaim5 & (df["close"] > df["open"])) | (bull_conf & (df["close"] >= df["ma5"]))
        mask = rs_or_trend & pullback & shrink_or_gc & turn & not_exdiv

    elif setup_id == "H1":
        # 大盤過熱／市場寬度頂背離轉弱高點
        if is_idx:
            mask = (
                (
                    (b_bear_div.rolling(8, min_periods=1).max() > 0)
                    | (b20.rolling(8, min_periods=1).max() >= params["b_hot"])
                    | (df["breadth_ma60"].rolling(8, min_periods=1).max() >= 75.0)
                )
                & ((kd_max5 >= 78.0) | (rsi_max5 >= params["rsi_ob"] - 2.0))
                & (
                    ((df["close"] < df["ma10"]) & (df["close"].shift(1) >= df["ma10"].shift(1)))
                    | ((df["breadth_ma20_chg5"] <= -12.0) & bear_conf)
                )
            )
        else:
            b_hot = (b20.rolling(5, min_periods=1).max() >= params["b_hot"]) | (
                b_rsi70.rolling(5, min_periods=1).max() >= params["b_rsi_hot"]
            ) | (b_nh20.rolling(5, min_periods=1).max() >= 28.0) | (b_bear_div.rolling(3, min_periods=1).max() > 0)
            stock_ob = (bias20.rolling(5, min_periods=1).max() >= params["bias_ob"] * bias_scale) | (
                rsi_max5 >= params["rsi_ob"]
            )
            turn = bear_conf | ((df["kd_dead_cross"] == 1) & (kd_k > 60))
            mask = b_hot & stock_ob & turn

    elif setup_id == "H2":
        # 動能頂背離與爆量長上影滯漲高點
        if is_idx:
            mask = (
                (rally60 >= 6.0)
                & (
                    (df["bear_div_macd"].rolling(6, min_periods=1).max() > 0)
                    | (df["bear_div_rsi"].rolling(6, min_periods=1).max() > 0)
                    | (b_bear_div.rolling(6, min_periods=1).max() > 0)
                )
                & (
                    ((df["close"] < df["ma10"]) & (df["close"] < df["open"]))
                    | ((df["macd_hist"] < 0) & (df["macd_hist"].shift(1) >= 0))
                )
            )
        else:
            high_zone = rally60 >= params["rally60_min"] * bias_scale
            div_or_climax = (
                (df["bear_div_rsi"].rolling(4, min_periods=1).max() > 0)
                | (df["bear_div_macd"].rolling(4, min_periods=1).max() > 0)
                | (
                    (vol_r.rolling(4, min_periods=1).max() >= params["climax_vol"])
                    & (hi_sh.rolling(4, min_periods=1).max() >= 0.42)
                    & (rally20 >= 6.0 * bias_scale)
                )
                | ((df["bear_engulf"].rolling(3, min_periods=1).max() > 0) & (vol_r.rolling(3, min_periods=1).max() >= 1.3))
            )
            turn = bear_conf & (rsi_max5 >= params["rsi_floor"])
            mask = high_zone & div_or_climax & turn

    elif setup_id == "H3":
        # 極端正乖離超漲反轉高點
        if is_idx:
            mask = (
                ((bias20_pct.rolling(6, min_periods=1).max() >= params["pct_high"] - 5.0) | (kd_max5 >= 85.0))
                & (rsi_max5 >= params["rsi_ext"] - 4.0)
                & (
                    ((df["close"] < df["ma10"]) & (df["close"].shift(1) >= df["ma10"].shift(1)))
                    | ((df["kd_dead_cross"] == 1) & (df["close"] < df["ma5"]) & (df["breadth_ma20_chg5"] <= -8.0))
                )
            )
        else:
            extreme_ob = (
                (bias20_pct.rolling(5, min_periods=1).max() >= params["pct_high"])
                & (rsi_max5 >= params["rsi_ext"])
                & (bb_max5 >= params["bb_high"])
            ) | ((bias20.rolling(5, min_periods=1).max() >= params["bias_ext"] * bias_scale) & (kd_max5 >= 82.0))
            turn = bear_conf | (break5 & (df["close"] < df["open"]))
            mask = extreme_ob & turn

    else:
        raise ValueError(f"Unknown setup_id: {setup_id}")

    return mask.fillna(False).to_numpy(dtype=bool)


def _setup_meta() -> Dict[str, Dict[str, object]]:
    return {
        "L1": {
            "id": "L1",
            "direction": "LOW",
            "name": "大盤恐慌共振轉折低點",
            "short_name": "恐慌共振低",
            "summary": "大盤市場寬度落入恐慌極值（或寬度底背離），疊加標的超賣負乖離，出現紅 K 站回 5MA 或低檔 KD 金叉確認（避開除息 5 日內跳空）。",
            "search_grid": [
                {"b_panic": 22.0, "b_rsi_panic": 22.0, "bias_os": 6.0, "rsi_os": 35.0},
                {"b_panic": 26.0, "b_rsi_panic": 20.0, "bias_os": 7.0, "rsi_os": 34.0},
                {"b_panic": 20.0, "b_rsi_panic": 25.0, "bias_os": 5.0, "rsi_os": 36.0},
                {"b_panic": 28.0, "b_rsi_panic": 18.0, "bias_os": 8.0, "rsi_os": 32.0},
            ],
        },
        "L2": {
            "id": "L2",
            "direction": "LOW",
            "name": "動能底背離洗盤止跌低點",
            "short_name": "底背離洗盤低",
            "summary": "標的經歷波段明顯回撤，出現 RSI/MACD 底背離或爆量長下影洗盤換手，並於低檔完成紅 K 轉強確認。",
            "search_grid": [
                {"dd60_min": 14.0, "wash_vol": 1.6, "rsi_cap": 42.0},
                {"dd60_min": 16.0, "wash_vol": 1.8, "rsi_cap": 40.0},
                {"dd60_min": 12.0, "wash_vol": 1.7, "rsi_cap": 38.0},
                {"dd60_min": 18.0, "wash_vol": 1.6, "rsi_cap": 42.0},
            ],
        },
        "L3": {
            "id": "L3",
            "direction": "LOW",
            "name": "相對強勢量縮回測支撐低點",
            "short_name": "強勢量縮低",
            "summary": "維持季線附近多頭結構或相對大盤強勢（RS>0），量縮回測布林下軌／低乖離分位或 KD 低檔金叉後，帶紅 K 站回 5MA。",
            "search_grid": [
                {"bb_low": 0.12, "pct_low": 15.0, "kd_low": 24.0, "vol_shrink": 0.85},
                {"bb_low": 0.08, "pct_low": 12.0, "kd_low": 20.0, "vol_shrink": 0.80},
                {"bb_low": 0.15, "pct_low": 18.0, "kd_low": 25.0, "vol_shrink": 0.82},
                {"bb_low": 0.10, "pct_low": 15.0, "kd_low": 22.0, "vol_shrink": 0.78},
            ],
        },
        "H1": {
            "id": "H1",
            "direction": "HIGH",
            "name": "大盤過熱／寬度背離轉弱高點",
            "short_name": "過熱寬度背離高",
            "summary": "大盤寬度進入過熱區或出現「指數創高但站上月線家數減少」的寬度頂背離，個股呈現正乖離並出現黑 K 破線或高檔死叉確認。",
            "search_grid": [
                {"b_hot": 75.0, "b_rsi_hot": 18.0, "bias_ob": 6.0, "rsi_ob": 66.0},
                {"b_hot": 72.0, "b_rsi_hot": 16.0, "bias_ob": 8.0, "rsi_ob": 68.0},
                {"b_hot": 78.0, "b_rsi_hot": 20.0, "bias_ob": 5.0, "rsi_ob": 65.0},
                {"b_hot": 70.0, "b_rsi_hot": 20.0, "bias_ob": 7.0, "rsi_ob": 67.0},
            ],
        },
        "H2": {
            "id": "H2",
            "direction": "HIGH",
            "name": "動能頂背離爆量滯漲高點",
            "short_name": "頂背離滯漲高",
            "summary": "波段累計明顯漲幅後，出現 RSI/MACD 頂背離、爆量長上影線或高檔黑 K 吞噬，並伴隨短線轉弱確認。",
            "search_grid": [
                {"rally60_min": 18.0, "climax_vol": 1.6, "rsi_floor": 58.0},
                {"rally60_min": 22.0, "climax_vol": 1.8, "rsi_floor": 60.0},
                {"rally60_min": 15.0, "climax_vol": 1.7, "rsi_floor": 62.0},
                {"rally60_min": 25.0, "climax_vol": 1.6, "rsi_floor": 58.0},
            ],
        },
        "H3": {
            "id": "H3",
            "direction": "HIGH",
            "name": "極端正乖離超漲反轉高點",
            "short_name": "極端乖離高",
            "summary": "20MA 正乖離衝上近一年極端高分位且 RSI/KD 與布林上軌同步過熱後，收黑跌破 5MA 或出現反轉確認。",
            "search_grid": [
                {"pct_high": 90.0, "rsi_ext": 68.0, "bb_high": 0.92, "bias_ext": 14.0},
                {"pct_high": 92.0, "rsi_ext": 70.0, "bb_high": 0.95, "bias_ext": 16.0},
                {"pct_high": 88.0, "rsi_ext": 66.0, "bb_high": 0.90, "bias_ext": 13.0},
                {"pct_high": 94.0, "rsi_ext": 72.0, "bb_high": 0.96, "bias_ext": 18.0},
            ],
        },
    }


def _describe_params(setup_id: str, p: Dict[str, float]) -> str:
    if setup_id == "L1":
        return f"寬度20MA ≤ {p['b_panic']:.0f}% 或超賣 ≥ {p['b_rsi_panic']:.0f}% 或寬度底背離 ＋ 乖離 ≤ -{p['bias_os']:.0f}% / RSI ≤ {p['rsi_os']:.0f} ＋ 轉強確認"
    if setup_id == "L2":
        return f"60日回撤 ≥ {p['dd60_min']:.0f}% ＋ (RSI/MACD底背離 或 量比≥{p['wash_vol']:.1f}長下影) ＋ 近期RSI≤{p['rsi_cap']:.0f} 且轉強確認"
    if setup_id == "L3":
        return f"多頭/RS≥+2% ＋ (BB%B≤{p['bb_low']:.2f} / 乖離分位≤{p['pct_low']:.0f}% / KD≤{p['kd_low']:.0f}) ＋ (量縮≤{p['vol_shrink']:.2f} 或 KD低叉) ＋ 站回5MA"
    if setup_id == "H1":
        return f"寬度20MA ≥ {p['b_hot']:.0f}% 或過熱 ≥ {p['b_rsi_hot']:.0f}% 或寬度頂背離 ＋ 乖離 ≥ +{p['bias_ob']:.0f}% / RSI ≥ {p['rsi_ob']:.0f} ＋ 轉弱確認"
    if setup_id == "H2":
        return f"60日漲幅 ≥ {p['rally60_min']:.0f}% ＋ (RSI/MACD頂背離 或 量比≥{p['climax_vol']:.1f}長上影 / 爆量黑吞噬) ＋ 近期RSI≥{p['rsi_floor']:.0f} 且轉弱確認"
    if setup_id == "H3":
        return f"(乖離分位≥{p['pct_high']:.0f}% & RSI≥{p['rsi_ext']:.0f} & BB≥{p['bb_high']:.2f}) 或 (乖離≥+{p['bias_ext']:.0f}% & KD≥82) ＋ 破5MA/轉弱確認"
    return ""


def calibrate_and_evaluate(
    stock_panel: Dict[str, pd.DataFrame],
    index_panel: Dict[str, pd.DataFrame],
    latest_date: str,
) -> Dict[str, object]:
    """嚴格僅於 In-Sample（2017–2022）校正參數，並於 Out-of-Sample（2023–2026）進行多維度純精準度驗證。"""
    meta = _setup_meta()
    is_end = min(IN_SAMPLE_END, latest_date)

    base_is_low = compute_baseline_density(stock_panel, STUDY_START_DATE, is_end, "LOW", "gt_atr_type")
    base_is_high = compute_baseline_density(stock_panel, STUDY_START_DATE, is_end, "HIGH", "gt_atr_type")

    calibrated_params: Dict[str, Dict[str, float]] = {}

    # 1. 嚴格在 In-Sample 校正 6 組 Setup 門檻
    for sid, info in meta.items():
        direction = str(info["direction"])
        best_score = -1e9
        best_p = info["search_grid"][0]
        base_d = base_is_low if direction == "LOW" else base_is_high

        for p in info["search_grid"]:
            masks = {c: eval_setup_mask(df, sid, p) for c, df in stock_panel.items()}
            m, _ = evaluate_signals_on_panel(
                stock_panel, masks, STUDY_START_DATE, is_end, direction,
                gt_col="gt_atr_type", price_col="gt_atr_price", baseline_density_pct=base_d,
            )
            sigs = int(m["signals"])
            if sigs < 120:
                continue
            # 目標：兼顧命中率、樣本量穩定性與低價差誤差
            score = float(m["hit_rate_pct"]) * (1.0 + 0.08 * np.log1p(sigs)) - 1.2 * float(m["median_price_err_pct"])
            if score > best_score:
                best_score = score
                best_p = p

        calibrated_params[sid] = best_p
        LOGGER.info("Setup %s In-Sample 最佳化門檻：%s", sid, best_p)

    # 2. 預先計算全體標的之原始觸發遮罩
    all_panel = {**index_panel, **stock_panel}
    raw_masks: Dict[str, Dict[str, np.ndarray]] = {}
    for sid in meta:
        raw_masks[sid] = {c: eval_setup_mask(df, sid, calibrated_params[sid]) for c, df in all_panel.items()}

    raw_masks["L_ALL"] = {
        c: (raw_masks["L1"][c] | raw_masks["L2"][c] | raw_masks["L3"][c]) for c in all_panel
    }
    raw_masks["H_ALL"] = {
        c: (raw_masks["H1"][c] | raw_masks["H2"][c] | raw_masks["H3"][c]) for c in all_panel
    }

    # 3. 進行完整多維度驗證矩陣
    eval_groups = [
        ("IS_STOCKS_ATR", stock_panel, STUDY_START_DATE, is_end, "gt_atr_type", "gt_atr_price", False),
        ("OOS_STOCKS_ATR", stock_panel, OUT_OF_SAMPLE_START, latest_date, "gt_atr_type", "gt_atr_price", False),
        ("OOS_INDICES_ATR", index_panel, OUT_OF_SAMPLE_START, latest_date, "gt_atr_type", "gt_atr_price", False),
        ("FULL_INDICES_ATR", index_panel, STUDY_START_DATE, latest_date, "gt_atr_type", "gt_atr_price", False),
        ("OOS_STOCKS_PCT", stock_panel, OUT_OF_SAMPLE_START, latest_date, "gt_pct_type", "gt_pct_price", False),
        ("OOS_STOCKS_ATR_NO_EXDIV", stock_panel, OUT_OF_SAMPLE_START, latest_date, "gt_atr_type", "gt_atr_price", True),
    ]

    metrics_rows: List[Dict[str, object]] = []
    summary_by_group: Dict[str, Dict[str, object]] = {}
    oos_event_samples: Dict[str, Dict[str, List[float]]] = {}

    setup_order = ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]

    for gname, gpanel, sdate, edate, gt_col, p_col, no_exdiv in eval_groups:
        base_low = compute_baseline_density(gpanel, sdate, edate, "LOW", gt_col, exclude_ex_div=no_exdiv)
        base_high = compute_baseline_density(gpanel, sdate, edate, "HIGH", gt_col, exclude_ex_div=no_exdiv)
        summary_by_group[gname] = {}

        for sid in setup_order:
            direction = "LOW" if sid.startswith("L") else "HIGH"
            need_events = (gname == "OOS_STOCKS_ATR")
            m, events = evaluate_signals_on_panel(
                gpanel, raw_masks[sid], sdate, edate, direction,
                gt_col=gt_col, price_col=p_col,
                exclude_ex_div=no_exdiv,
                baseline_density_pct=base_low if direction == "LOW" else base_high,
                return_events=need_events,
            )
            summary_by_group[gname][sid] = m
            metrics_rows.append({"group": gname, "setup_id": sid, "direction": direction, **m})

            if need_events:
                oos_event_samples[sid] = {
                    "errors": [round(float(e["price_err_pct"]), 2) for e in events if e["is_hit"] and e["price_err_pct"] is not None],
                    "lags": [int(e["lag_days"]) for e in events if e["is_hit"] and e["lag_days"] is not None],
                }

    pd.DataFrame(metrics_rows).to_csv(OUTPUT_DIR / "setup_metrics.csv", index=False, encoding="utf-8-sig")

    # 4. 儲存 Setup 定義與校正參數
    setup_defs = []
    for sid in ["L1", "L2", "L3", "H1", "H2", "H3"]:
        info = meta[sid]
        setup_defs.append(
            {
                "id": sid,
                "direction": info["direction"],
                "name": info["name"],
                "short_name": info["short_name"],
                "summary": info["summary"],
                "formula_text": _describe_params(sid, calibrated_params[sid]),
                "params": calibrated_params[sid],
                "in_sample": summary_by_group["IS_STOCKS_ATR"][sid],
                "out_of_sample": summary_by_group["OOS_STOCKS_ATR"][sid],
                "full_indices": summary_by_group["FULL_INDICES_ATR"][sid],
            }
        )

    with open(OUTPUT_DIR / "setup_definitions.json", "w", encoding="utf-8") as f:
        json.dump(setup_defs, f, ensure_ascii=False, indent=2)

    result = {
        "study_start": STUDY_START_DATE,
        "in_sample_end": is_end,
        "out_of_sample_start": OUT_OF_SAMPLE_START,
        "latest_date": latest_date,
        "stock_count": len(stock_panel),
        "setup_defs": setup_defs,
        "summary_by_group": summary_by_group,
        "oos_distributions": oos_event_samples,
        "raw_masks": raw_masks,
    }

    # 移除無法直接 JSON 化的 raw_masks 後寫出摘要檔
    json_safe = {k: v for k, v in result.items() if k != "raw_masks"}
    with open(OUTPUT_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(json_safe, f, ensure_ascii=False, indent=2)

    return result


def export_latest_signals(
    universe_df: pd.DataFrame,
    stock_panel: Dict[str, pd.DataFrame],
    index_panel: Dict[str, pd.DataFrame],
    raw_masks: Dict[str, Dict[str, np.ndarray]],
    lookback_days: int = 10,
) -> List[Dict[str, object]]:
    """掃描最近 10 個交易日內於大盤雙指數與 180 檔寬度池觸發之最新波段訊號。"""
    name_map = {str(r["code"]): (str(r["name"]), str(r["market"])) for _, r in universe_df.iterrows()}
    name_map["^TWII"] = ("加權指數", "INDEX")
    name_map["OTC"] = ("櫃買指數", "INDEX")

    all_panel = {**index_panel, **stock_panel}
    rows: List[Dict[str, object]] = []

    for code, df in all_panel.items():
        n = len(df)
        if n == 0:
            continue
        start_i = max(0, n - lookback_days)
        name, market = name_map.get(code, (code, "TWSE"))

        for sid in ["L1", "L2", "L3", "H1", "H2", "H3"]:
            cooled = apply_cooldown(raw_masks[sid][code], cooldown=SIGNAL_COOLDOWN_BARS)
            direction = "LOW" if sid.startswith("L") else "HIGH"
            for i in range(start_i, n):
                if cooled[i]:
                    r = df.iloc[i]
                    rows.append(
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

    rows.sort(key=lambda x: (x["date"], x["market"] == "INDEX", x["direction"]), reverse=True)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "latest_signals.csv", index=False, encoding="utf-8-sig")
    return rows


def write_research_report(
    eval_result: Dict[str, object],
    feature_df: pd.DataFrame,
    latest_signals: List[Dict[str, object]],
    latest_breadth: Dict[str, object],
) -> None:
    """產出繁體中文（台灣慣用術語）量化研究實證報告 output/research_report.md。"""
    s = eval_result["summary_by_group"]
    setup_defs = eval_result["setup_defs"]

    lines: List[str] = [
        "# 台灣股市大盤與個股波段高低點量化研究報告",
        "",
        f"- **資料區間**：`{eval_result['study_start']}` ～ `{eval_result['latest_date']}`（未還原現貨 OHLCV）",
        f"- **樣本切分**：特徵探勘期（In-Sample）`{eval_result['study_start']}` ～ `{eval_result['in_sample_end']}`；樣本外純驗證期（Out-of-Sample）`{eval_result['out_of_sample_start']}` ～ `{eval_result['latest_date']}`",
        f"- **研究標的**：加權指數（`^TWII`）＋ 櫃買指數（`OTC`）＋ **{eval_result['stock_count']} 檔**上市櫃高流動性普通股寬度池",
        f"- **驗收視窗**：主視窗 `[-3, +10]` 交易日（同方向冷卻期 `10` 日）｜嚴格視窗 `[-2, +5]` 交易日",
        "- **高低點非對稱結構發現**：大盤指數具備「急跌尖底、緩漲圓頂」特性，因此大盤高點（`H1–H3`）採破 `10MA`、寬度 5 日驟降或 `MACD` 柱狀體轉負確認；個股高點與大盤／個股低點則以 `5MA` 與轉折 K 線確認。",
        "- **開發者**：Thomas",
        "",
        "## 一、最新交易日大盤市場寬度快照",
        "",
        f"- 日期：`{latest_breadth['date']}`｜加權收盤：`{latest_breadth['taiex_close']}`｜站上 20MA 比例：**{latest_breadth['breadth_ma20']}%**｜站上 60MA 比例：**{latest_breadth['breadth_ma60']}%**",
        f"- 創 20 日新高比例：`{latest_breadth['breadth_nh20']}%`｜創 20 日新低比例：`{latest_breadth['breadth_nl20']}%`｜RSI<30 超賣：`{latest_breadth['breadth_rsi_lt30']}%`｜RSI>70 過熱：`{latest_breadth['breadth_rsi_gt70']}%`",
        "",
        "## 二、最終收斂之 6 組實戰條件組合（Rule-based Setups）",
        "",
    ]

    for sd in setup_defs:
        o = sd["out_of_sample"]
        ins = sd["in_sample"]
        lines.extend(
            [
                f"### {sd['id']}｜{sd['name']}（{'低點' if sd['direction'] == 'LOW' else '高點'}）",
                f"- **邏輯摘要**：{sd['summary']}",
                f"- **定量條件**：{sd['formula_text']}",
                f"- **樣本內 (IS 2017–2022)**：訊號 `{ins['signals']}` 次｜命中率 **{ins['hit_rate_pct']}%**（Lift `{ins['lift']}x`）｜價差誤差中位數 `{ins['median_price_err_pct']}%`｜延遲中位數 `{ins['median_lag_days']}` 日",
                f"- **樣本外 (OOS 2023–2026)**：訊號 `{o['signals']}` 次｜命中率 **{o['hit_rate_pct']}%**（基準 `{o['baseline_density_pct']}%`，Lift **{o['lift']}x**）｜價差誤差中位數 **{o['median_price_err_pct']}%**（P75 `{o['p75_price_err_pct']}%`）｜延遲中位數 **{o['median_lag_days']}` 日**｜誤報 15 日逆向波動 `{o['false_alarm_adverse_median_pct']}%`",
                "",
            ]
        )

    lines.extend(
        [
            "## 三、多維度穩健性對照表（Out-of-Sample 2023–2026）",
            "",
            "| 組合 | OOS ATR 命中率 | OOS 固定% 命中率 | OOS 排除除息命中率 | Lift (ATR) | 價差誤差中位數 | 延遲中位數 | 大盤全期命中率 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sid in ["L1", "L2", "L3", "L_ALL", "H1", "H2", "H3", "H_ALL"]:
        a = s["OOS_STOCKS_ATR"][sid]
        p = s["OOS_STOCKS_PCT"][sid]
        nx = s["OOS_STOCKS_ATR_NO_EXDIV"][sid]
        idx = s["FULL_INDICES_ATR"][sid]
        lines.append(
            f"| `{sid}` | {a['hit_rate_pct']}% | {p['hit_rate_pct']}% | {nx['hit_rate_pct']}% | {a['lift']}x | {a['median_price_err_pct']}% | {a['median_lag_days']} 日 | {idx['hit_rate_pct']}% ({idx['hits']}/{idx['signals']}) |"
        )

    lines.extend(["", "## 四、In-Sample 單因子反向探勘前 10 名（低點與高點各 5 名）", "", "| 方向 | 因子代碼 | 條件說明 | 命中率 | Lift | 價差誤差中位數 | 延遲中位數 | 訊號數 |", "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |"])
    for d in ["LOW", "HIGH"]:
        sub = feature_df[feature_df["direction"] == d].head(5)
        for _, r in sub.iterrows():
            lines.append(
                f"| {d} | `{r['feature_id']}` | {r['description']} | {r['hit_rate_pct']}% | {r['lift']}x | {r['median_price_err_pct']}% | {r['median_lag_days']} 日 | {int(r['signals'])} |"
            )

    lines.extend(["", f"## 五、近 10 個交易日觸發訊號摘要（共 {len(latest_signals)} 筆）", ""])
    if latest_signals:
        lines.extend(["| 日期 | 代號 | 名稱 | 市場 | 條件 | 收盤價 | 20MA乖離% | RSI(14) |", "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |"])
        for row in latest_signals[:25]:
            lines.append(
                f"| {row['date']} | `{row['code']}` | {row['name']} | {row['market']} | `{row['setup_id']}` | {row['close']} | {row['bias20']}% | {row['rsi14']} |"
            )
    else:
        lines.append("近 10 個交易日無觸發訊號。")

    (OUTPUT_DIR / "research_report.md").write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("已產出研究報告：%s", OUTPUT_DIR / "research_report.md")
