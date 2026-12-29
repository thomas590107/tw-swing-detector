"""嚴格零未來函數（Point-in-Time）技術指標與 180 檔大盤市場寬度特徵工程模組。"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def _wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # 當平均跌幅為 0 且有漲幅時 RSI=100；兩者皆 0 時為 50
    rsi = rsi.where(avg_loss > 0, np.where(avg_gain > 0, 100.0, 50.0))
    return rsi.clip(0.0, 100.0)


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()


def _taiwan_kd(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 9) -> tuple[pd.Series, pd.Series]:
    low_n = low.rolling(n, min_periods=1).min()
    high_n = high.rolling(n, min_periods=1).max()
    denom = (high_n - low_n).replace(0.0, np.nan)
    rsv = ((close - low_n) / denom * 100.0).fillna(50.0).to_numpy(dtype=float)
    k_arr = np.empty(len(rsv), dtype=float)
    d_arr = np.empty(len(rsv), dtype=float)
    k_prev, d_prev = 50.0, 50.0
    for i, val in enumerate(rsv):
        k_curr = (2.0 / 3.0) * k_prev + (1.0 / 3.0) * val
        d_curr = (2.0 / 3.0) * d_prev + (1.0 / 3.0) * k_curr
        k_arr[i] = k_curr
        d_arr[i] = d_curr
        k_prev, d_prev = k_curr, d_curr
    return pd.Series(k_arr, index=close.index), pd.Series(d_arr, index=close.index)


def compute_market_breadth(twii_df: pd.DataFrame, stock_dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """依據 180 檔寬度樣本池與加權指數，計算嚴格因果的市場寬度與寬度背離指標。"""
    base = twii_df[["date", "open", "high", "low", "close"]].copy().sort_values("date").reset_index(drop=True)
    dates = base["date"].tolist()

    # 對齊每檔個股因果指標至加權指數交易日曆（禁止未來前填 bfill）
    above_ma20_cols = {}
    above_ma60_cols = {}
    nh20_cols = {}
    nl20_cols = {}
    rsi_lt30_cols = {}
    rsi_gt70_cols = {}
    active_cols = {}

    for code, sdf in stock_dfs.items():
        s = sdf.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        c = s["close"].astype(float)
        h = s["high"].astype(float)
        l = s["low"].astype(float)
        ma20 = c.rolling(20, min_periods=20).mean()
        ma60 = c.rolling(60, min_periods=60).mean()
        h20 = h.rolling(20, min_periods=20).max()
        l20 = l.rolling(20, min_periods=20).min()
        rsi14 = _wilder_rsi(c, 14)

        re_c = c.reindex(dates)
        re_h = h.reindex(dates)
        re_l = l.reindex(dates)
        re_ma20 = ma20.reindex(dates)
        re_ma60 = ma60.reindex(dates)
        re_h20 = h20.reindex(dates)
        re_l20 = l20.reindex(dates)
        re_rsi = rsi14.reindex(dates)

        valid_ma20 = re_c.notna() & re_ma20.notna()
        active_cols[code] = valid_ma20.astype(float)
        above_ma20_cols[code] = (re_c > re_ma20).where(valid_ma20, np.nan)
        above_ma60_cols[code] = (re_c > re_ma60).where(re_c.notna() & re_ma60.notna(), np.nan)
        nh20_cols[code] = (re_h >= re_h20).where(re_h.notna() & re_h20.notna(), np.nan)
        nl20_cols[code] = (re_l <= re_l20).where(re_l.notna() & re_l20.notna(), np.nan)
        rsi_lt30_cols[code] = (re_rsi < 30.0).where(re_rsi.notna(), np.nan)
        rsi_gt70_cols[code] = (re_rsi > 70.0).where(re_rsi.notna(), np.nan)

    breadth = pd.DataFrame({"date": dates})
    breadth["breadth_active_n"] = pd.DataFrame(active_cols).sum(axis=1).to_numpy()
    breadth["breadth_ma20"] = (pd.DataFrame(above_ma20_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_ma60"] = (pd.DataFrame(above_ma60_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_nh20"] = (pd.DataFrame(nh20_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_nl20"] = (pd.DataFrame(nl20_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_nh_nl_diff"] = breadth["breadth_nh20"] - breadth["breadth_nl20"]
    breadth["breadth_rsi_lt30"] = (pd.DataFrame(rsi_lt30_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_rsi_gt70"] = (pd.DataFrame(rsi_gt70_cols).mean(axis=1, skipna=True) * 100.0).to_numpy()
    breadth["breadth_ma20_chg5"] = breadth["breadth_ma20"] - breadth["breadth_ma20"].shift(5)

    # 合併加權指數因果技術特徵
    tc = base["close"].astype(float)
    th = base["high"].astype(float)
    tl = base["low"].astype(float)
    breadth["taiex_close"] = tc
    breadth["taiex_ma20"] = tc.rolling(20, min_periods=1).mean()
    breadth["taiex_ma60"] = tc.rolling(60, min_periods=1).mean()
    breadth["taiex_bias20"] = (tc / breadth["taiex_ma20"].replace(0.0, np.nan) - 1.0) * 100.0
    breadth["taiex_bias60"] = (tc / breadth["taiex_ma60"].replace(0.0, np.nan) - 1.0) * 100.0
    breadth["taiex_rsi14"] = _wilder_rsi(tc, 14)
    breadth["taiex_ret20"] = (tc / tc.shift(20).replace(0.0, np.nan) - 1.0) * 100.0
    breadth["taiex_dd20h"] = (tc / th.rolling(20, min_periods=1).max().replace(0.0, np.nan) - 1.0) * 100.0
    breadth["taiex_rally20l"] = (tc / tl.rolling(20, min_periods=1).min().replace(0.0, np.nan) - 1.0) * 100.0

    # 無未來函數市場寬度背離（近 5 日極值 vs 前 [t-35, t-8] 日極值）
    tw_h_now = th.rolling(5, min_periods=1).max()
    tw_h_prev = th.shift(8).rolling(28, min_periods=10).max()
    b20_h_now = breadth["breadth_ma20"].rolling(5, min_periods=1).max()
    b20_h_prev = breadth["breadth_ma20"].shift(8).rolling(28, min_periods=10).max()
    breadth["breadth_bear_div"] = (
        (tw_h_now >= 0.99 * tw_h_prev)
        & (b20_h_now <= b20_h_prev - 6.0)
        & (breadth["taiex_rally20l"] > 3.5)
    ).fillna(False).astype(int)

    tw_l_now = tl.rolling(5, min_periods=1).min()
    tw_l_prev = tl.shift(8).rolling(28, min_periods=10).min()
    nl_h_now = breadth["breadth_nl20"].rolling(5, min_periods=1).max()
    nl_h_prev = breadth["breadth_nl20"].shift(8).rolling(28, min_periods=10).max()
    b20_l_now = breadth["breadth_ma20"].rolling(5, min_periods=1).min()
    b20_l_prev = breadth["breadth_ma20"].shift(8).rolling(28, min_periods=10).min()
    breadth["breadth_bull_div"] = (
        (tw_l_now <= 1.01 * tw_l_prev)
        & ((nl_h_now <= nl_h_prev - 5.0) | (b20_l_now >= b20_l_prev + 4.0))
        & (breadth["taiex_dd20h"] < -3.5)
    ).fillna(False).astype(int)

    return breadth


def compute_symbol_features(df: pd.DataFrame, breadth_df: pd.DataFrame, is_index: bool = False) -> pd.DataFrame:
    """計算單一標的之嚴格因果技術與量價特徵，並合併當日大盤市場寬度。"""
    out = df.copy().sort_values("date").reset_index(drop=True)
    o = out["open"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    c = out["close"].astype(float)
    v = out["volume"].astype(float).fillna(0.0)

    # 均線與乖離率
    out["ma5"] = c.rolling(5, min_periods=1).mean()
    out["ma10"] = c.rolling(10, min_periods=1).mean()
    out["ma20"] = c.rolling(20, min_periods=1).mean()
    out["ma60"] = c.rolling(60, min_periods=1).mean()
    out["ma120"] = c.rolling(120, min_periods=1).mean()

    out["bias5"] = (c / out["ma5"].replace(0.0, np.nan) - 1.0) * 100.0
    out["bias20"] = (c / out["ma20"].replace(0.0, np.nan) - 1.0) * 100.0
    out["bias60"] = (c / out["ma60"].replace(0.0, np.nan) - 1.0) * 100.0
    out["bias20_pct252"] = out["bias20"].rolling(252, min_periods=60).rank(pct=True) * 100.0

    # 區間回撤與反彈結構
    out["dd_20h"] = (c / h.rolling(20, min_periods=1).max().replace(0.0, np.nan) - 1.0) * 100.0
    out["dd_60h"] = (c / h.rolling(60, min_periods=1).max().replace(0.0, np.nan) - 1.0) * 100.0
    out["rally_20l"] = (c / l.rolling(20, min_periods=1).min().replace(0.0, np.nan) - 1.0) * 100.0
    out["rally_60l"] = (c / l.rolling(60, min_periods=1).min().replace(0.0, np.nan) - 1.0) * 100.0

    # 布林通道 (20, 2)
    bb_std = c.rolling(20, min_periods=5).std(ddof=0)
    out["bb_upper"] = out["ma20"] + 2.0 * bb_std
    out["bb_lower"] = out["ma20"] - 2.0 * bb_std
    bb_width = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct_b"] = (c - out["bb_lower"]) / bb_width

    # 波動與動能指標
    out["atr14"] = _wilder_atr(h, l, c, 14)
    out["atr_pct"] = (out["atr14"] / c.replace(0.0, np.nan)) * 100.0
    out["rsi14"] = _wilder_rsi(c, 14)
    kd_k, kd_d = _taiwan_kd(h, l, c, 9)
    out["kd_k"] = kd_k
    out["kd_d"] = kd_d

    ema12 = c.ewm(span=12, adjust=False, min_periods=1).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=1).mean()
    macd_dif = ema12 - ema26
    macd_dea = macd_dif.ewm(span=9, adjust=False, min_periods=1).mean()
    out["macd_dif"] = macd_dif
    out["macd_dea"] = macd_dea
    out["macd_hist"] = macd_dif - macd_dea

    # 無未來函數價量／動能背離（近 5 日 vs 前 [t-35, t-8] 日）
    l_now = l.rolling(5, min_periods=1).min()
    l_prev = l.shift(8).rolling(28, min_periods=10).min()
    rsi_l_now = out["rsi14"].rolling(5, min_periods=1).min()
    rsi_l_prev = out["rsi14"].shift(8).rolling(28, min_periods=10).min()
    mh_l_now = out["macd_hist"].rolling(5, min_periods=1).min()
    mh_l_prev = out["macd_hist"].shift(8).rolling(28, min_periods=10).min()

    out["bull_div_rsi"] = (
        (l_now <= 1.015 * l_prev) & (rsi_l_now >= rsi_l_prev + 2.5) & (rsi_l_prev < 38.0)
    ).fillna(False).astype(int)
    out["bull_div_macd"] = (
        (l_now <= 1.01 * l_prev) & (mh_l_now > mh_l_prev) & (mh_l_prev < 0.0)
    ).fillna(False).astype(int)

    h_now = h.rolling(5, min_periods=1).max()
    h_prev = h.shift(8).rolling(28, min_periods=10).max()
    rsi_h_now = out["rsi14"].rolling(5, min_periods=1).max()
    rsi_h_prev = out["rsi14"].shift(8).rolling(28, min_periods=10).max()
    mh_h_now = out["macd_hist"].rolling(5, min_periods=1).max()
    mh_h_prev = out["macd_hist"].shift(8).rolling(28, min_periods=10).max()

    out["bear_div_rsi"] = (
        (h_now >= 0.985 * h_prev) & (rsi_h_now <= rsi_h_prev - 2.5) & (rsi_h_prev > 62.0)
    ).fillna(False).astype(int)
    out["bear_div_macd"] = (
        (h_now >= 0.99 * h_prev) & (mh_h_now < mh_h_prev) & (mh_h_prev > 0.0)
    ).fillna(False).astype(int)

    # 量能與 K 棒影線結構（OTC 無成交量時安全預設量比為 1.0）
    vol_ma20 = v.rolling(20, min_periods=5).mean()
    vol_ma5 = v.rolling(5, min_periods=3).mean()
    has_vol = (vol_ma20 > 0)
    out["vol_ratio20"] = (v / vol_ma20.replace(0.0, np.nan)).where(has_vol, 1.0).fillna(1.0).clip(0.0, 20.0)
    out["vol_shrink5"] = (vol_ma5 / vol_ma20.replace(0.0, np.nan)).where(has_vol, 1.0).fillna(1.0).clip(0.0, 10.0)

    bar_range = (h - l).replace(0.0, np.nan)
    body_low = np.minimum(o, c)
    body_high = np.maximum(o, c)
    out["lower_shadow_ratio"] = ((body_low - l) / bar_range).fillna(0.0).clip(0.0, 1.0)
    out["upper_shadow_ratio"] = ((h - body_high) / bar_range).fillna(0.0).clip(0.0, 1.0)

    # 短線右側轉折確認
    out["reclaim_ma5"] = ((c > out["ma5"]) & (c.shift(1) <= out["ma5"].shift(1))).fillna(False).astype(int)
    out["break_ma5"] = ((c < out["ma5"]) & (c.shift(1) >= out["ma5"].shift(1))).fillna(False).astype(int)
    out["kd_gold_cross"] = ((out["kd_k"] > out["kd_d"]) & (out["kd_k"].shift(1) <= out["kd_d"].shift(1))).fillna(False).astype(int)
    out["kd_dead_cross"] = ((out["kd_k"] < out["kd_d"]) & (out["kd_k"].shift(1) >= out["kd_d"].shift(1))).fillna(False).astype(int)
    out["bull_engulf"] = ((c > o) & (c.shift(1) < o.shift(1)) & (c >= o.shift(1)) & (o <= c.shift(1))).fillna(False).astype(int)
    out["bear_engulf"] = ((c < o) & (c.shift(1) > o.shift(1)) & (c <= o.shift(1)) & (o >= c.shift(1))).fillna(False).astype(int)

    out["bull_confirm"] = (
        ((c > o) & (c > c.shift(1)))
        & ((out["reclaim_ma5"] == 1) | (out["kd_gold_cross"] == 1) | (c > h.shift(1)) | (out["bull_engulf"] == 1))
    ).fillna(False).astype(int)
    out["bear_confirm"] = (
        ((c < o) & (c < c.shift(1)))
        & ((out["break_ma5"] == 1) | (out["kd_dead_cross"] == 1) | (c < l.shift(1)) | (out["bear_engulf"] == 1))
    ).fillna(False).astype(int)

    out["ret20"] = (c / c.shift(20).replace(0.0, np.nan) - 1.0) * 100.0
    out["is_index"] = int(is_index)

    # 合併當日大盤市場寬度（左連接保持嚴格日期對齊）
    b_cols = [
        "date", "breadth_active_n", "breadth_ma20", "breadth_ma60",
        "breadth_nh20", "breadth_nl20", "breadth_nh_nl_diff",
        "breadth_rsi_lt30", "breadth_rsi_gt70", "breadth_ma20_chg5",
        "breadth_bear_div", "breadth_bull_div",
        "taiex_close", "taiex_bias20", "taiex_bias60", "taiex_rsi14",
        "taiex_ret20", "taiex_dd20h", "taiex_rally20l",
    ]
    out = out.merge(breadth_df[b_cols], on="date", how="left")
    # 僅允許向前補值（不可向後補值以免引入未來資料）
    for col in b_cols[1:]:
        out[col] = out[col].ffill()

    out["rs_20d"] = (out["ret20"] - out["taiex_ret20"]).fillna(0.0)

    # 除息旗標：recent_ex_div 為純因果（過去 6 日內）；near_ex_div_eval 僅供驗證對照表排除除息 ±3 日跳空
    ex_div = pd.to_numeric(out.get("is_ex_div", 0), errors="coerce").fillna(0).astype(int)
    out["is_ex_div"] = ex_div
    out["recent_ex_div"] = (ex_div.rolling(6, min_periods=1).max() > 0).astype(int)
    out["near_ex_div_eval"] = (
        ex_div.rolling(4, min_periods=1).max()
        .combine(ex_div.iloc[::-1].rolling(4, min_periods=1).max().iloc[::-1], max) > 0
    ).astype(int)

    return out
