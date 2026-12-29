"""事後標準答案（Ground Truth）波段高低點標註模組（ATR 自適應與固定百分比 ZigZag）。"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """計算 Wilder's ATR（嚴格因果，僅使用當日與過去資料）。"""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean()
    return atr


def _run_zigzag(
    dates: List[str],
    highs: np.ndarray,
    lows: np.ndarray,
    atr14: np.ndarray,
    atr_mult: float,
    min_pct: float,
    fixed_pct: float | None,
    min_bars: int,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    """嚴格維持 LOW -> HIGH -> LOW 交替的 ZigZag 狀態機（事後標準答案）。"""
    n = len(highs)
    types = np.zeros(n, dtype=np.int8)
    prices = np.full(n, np.nan, dtype=float)
    if n < max(min_bars * 2, 10):
        return types, prices, []

    def rev_threshold(idx: int, ext_price: float) -> float:
        if fixed_pct is not None:
            return fixed_pct * ext_price
        atr_val = float(atr14[idx]) if np.isfinite(atr14[idx]) else 0.0
        return max(atr_mult * atr_val, min_pct * ext_price)

    pivots: List[Tuple[int, int, float]] = []  # (idx, type: 1=LOW/-1=HIGH, price)

    # 初始化極值追蹤
    trend = 0  # 1=上升波, -1=下降波
    hi_idx, hi_price = 0, float(highs[0])
    lo_idx, lo_price = 0, float(lows[0])

    for i in range(1, n):
        h = float(highs[i])
        l = float(lows[i])

        if trend == 0:
            if h > hi_price:
                hi_price, hi_idx = h, i
            if l < lo_price:
                lo_price, lo_idx = l, i
            up_rev = rev_threshold(lo_idx, lo_price)
            dn_rev = rev_threshold(hi_idx, hi_price)
            if h - lo_price >= up_rev and hi_idx >= lo_idx:
                pivots.append((lo_idx, 1, lo_price))
                trend = 1
                hi_idx, hi_price = i, h
            elif hi_price - l >= dn_rev and lo_idx >= hi_idx:
                pivots.append((hi_idx, -1, hi_price))
                trend = -1
                lo_idx, lo_price = i, l
            continue

        if trend == 1:
            last_idx, last_type, last_price = pivots[-1]
            # 若尚未確認新高就跌破前低，直接下修前一個已確認低點
            if last_type == 1 and l < last_price:
                pivots[-1] = (i, 1, l)
                hi_idx, hi_price = i, h
                continue
            if h > hi_price:
                hi_price, hi_idx = h, i
            if hi_price - l >= rev_threshold(hi_idx, hi_price):
                if hi_idx - last_idx >= min_bars:
                    pivots.append((hi_idx, -1, hi_price))
                    trend = -1
                    lo_idx, lo_price = i, l
        else:
            last_idx, last_type, last_price = pivots[-1]
            # 若尚未確認新低就突破前高，直接上修前一個已確認高點
            if last_type == -1 and h > last_price:
                pivots[-1] = (i, -1, h)
                lo_idx, lo_price = i, l
                continue
            if l < lo_price:
                lo_price, lo_idx = l, i
            if h - lo_price >= rev_threshold(lo_idx, lo_price):
                if lo_idx - last_idx >= min_bars:
                    pivots.append((lo_idx, 1, lo_price))
                    trend = 1
                    hi_idx, hi_price = i, h

    # 最後尚未反轉的尾段極值（須符合 min_bars 且有顯著幅度，標記供視覺參考）
    if pivots:
        last_idx, last_type, last_price = pivots[-1]
        if trend == 1 and hi_idx - last_idx >= min_bars and hi_price > last_price:
            pivots.append((hi_idx, -1, hi_price))
        elif trend == -1 and lo_idx - last_idx >= min_bars and lo_price < last_price:
            pivots.append((lo_idx, 1, lo_price))

    # 再次保證嚴格交替與合法間隔（防禦性檢查）
    cleaned: List[Tuple[int, int, float]] = []
    for idx, ptype, pprice in pivots:
        if not cleaned:
            cleaned.append((idx, ptype, pprice))
            continue
        prev_idx, prev_type, prev_price = cleaned[-1]
        if ptype == prev_type:
            if (ptype == 1 and pprice < prev_price) or (ptype == -1 and pprice > prev_price):
                cleaned[-1] = (idx, ptype, pprice)
        elif idx - prev_idx >= min_bars:
            cleaned.append((idx, ptype, pprice))

    records: List[Dict[str, object]] = []
    for k, (idx, ptype, pprice) in enumerate(cleaned):
        types[idx] = ptype
        prices[idx] = pprice
        amp_pct = 0.0
        dur_bars = 0
        if k > 0:
            p_idx, _, p_val = cleaned[k - 1]
            dur_bars = idx - p_idx
            amp_pct = (pprice / p_val - 1.0) * 100.0 if p_val > 0 else 0.0
        records.append(
            {
                "idx": int(idx),
                "date": str(dates[idx]),
                "type": int(ptype),
                "label": "LOW" if ptype == 1 else "HIGH",
                "price": round(float(pprice), 4),
                "amplitude_pct": round(float(amp_pct), 2),
                "duration_bars": int(dur_bars),
            }
        )
    return types, prices, records


def label_swings(df: pd.DataFrame, is_index: bool = False) -> Tuple[pd.DataFrame, Dict[str, List[Dict[str, object]]]]:
    """對單一標的執行主標註（ATR 自適應）與副標註（固定百分比）ZigZag。"""
    out = df.copy().reset_index(drop=True)
    atr14 = compute_wilder_atr(out, period=14).to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    dates = out["date"].astype(str).tolist()

    if is_index:
        atr_mult, min_pct, fixed_pct, min_bars = 3.2, 0.045, 0.060, 8
    else:
        atr_mult, min_pct, fixed_pct, min_bars = 3.8, 0.090, 0.120, 7

    atr_types, atr_prices, atr_records = _run_zigzag(
        dates, highs, lows, atr14, atr_mult=atr_mult, min_pct=min_pct, fixed_pct=None, min_bars=min_bars
    )
    pct_types, pct_prices, pct_records = _run_zigzag(
        dates, highs, lows, atr14, atr_mult=atr_mult, min_pct=min_pct, fixed_pct=fixed_pct, min_bars=min_bars
    )

    out["gt_atr_type"] = atr_types
    out["gt_atr_price"] = atr_prices
    out["gt_pct_type"] = pct_types
    out["gt_pct_price"] = pct_prices

    return out, {"atr": atr_records, "pct": pct_records}
