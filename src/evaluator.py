"""純轉折偵測精準度驗證引擎：命中率、提升度、捕獲率、價差誤差(%)與確認延遲天數。"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import EVAL_WINDOW, SIGNAL_COOLDOWN_BARS, STRICT_EVAL_WINDOW


def apply_cooldown(raw_mask: np.ndarray, cooldown: int = SIGNAL_COOLDOWN_BARS) -> np.ndarray:
    """同方向訊號套用冷卻期，僅保留區間內首次觸發。"""
    n = len(raw_mask)
    out = np.zeros(n, dtype=bool)
    last_sig = -cooldown - 10
    for i in range(n):
        if raw_mask[i] and (i - last_sig) > cooldown:
            out[i] = True
            last_sig = i
    return out


def compute_baseline_density(
    panel: Dict[str, pd.DataFrame],
    start_date: str,
    end_date: str,
    direction: str,
    gt_col: str = "gt_atr_type",
    window: Tuple[int, int] = EVAL_WINDOW,
    exclude_ex_div: bool = False,
) -> float:
    """計算基準視窗密度（隨機選取交易日落入真實極值視窗內的機率，單位 %）。"""
    target_val = 1 if direction == "LOW" else -1
    w_low, w_high = window
    total_bars = 0
    in_win_bars = 0

    for df in panel.values():
        dates = df["date"].to_numpy()
        gt_vals = df[gt_col].to_numpy()
        pivot_indices = np.where(gt_vals == target_val)[0]

        period_mask = (dates >= start_date) & (dates <= end_date)
        if exclude_ex_div and "near_ex_div_eval" in df.columns:
            period_mask = period_mask & (df["near_ex_div_eval"].to_numpy() == 0)
        valid_indices = np.where(period_mask)[0]
        if len(valid_indices) == 0:
            continue

        total_bars += len(valid_indices)
        if len(pivot_indices) == 0:
            continue

        # 標記哪些 bar 落在至少一個真實極值的 [p + w_low, p + w_high] 內
        hit_flag = np.zeros(len(df), dtype=bool)
        for p in pivot_indices:
            a = max(0, p + w_low)
            b = min(len(df), p + w_high + 1)
            hit_flag[a:b] = True
        in_win_bars += int(hit_flag[valid_indices].sum())

    if total_bars == 0:
        return 0.0
    return (in_win_bars / total_bars) * 100.0


def evaluate_signals_on_panel(
    panel: Dict[str, pd.DataFrame],
    signal_masks: Dict[str, np.ndarray],
    start_date: str,
    end_date: str,
    direction: str,
    gt_col: str = "gt_atr_type",
    price_col: str = "gt_atr_price",
    window: Tuple[int, int] = EVAL_WINDOW,
    strict_window: Tuple[int, int] = STRICT_EVAL_WINDOW,
    cooldown: int = SIGNAL_COOLDOWN_BARS,
    exclude_ex_div: bool = False,
    baseline_density_pct: Optional[float] = None,
    return_events: bool = False,
) -> Tuple[Dict[str, float | int], List[Dict[str, object]]]:
    """對多檔標的評估波段高低點轉折偵測精準度（含價差誤差 % 與延遲天數）。"""
    target_val = 1 if direction == "LOW" else -1
    w_low, w_high = window
    sw_low, sw_high = strict_window

    if baseline_density_pct is None:
        baseline_density_pct = compute_baseline_density(
            panel, start_date, end_date, direction, gt_col=gt_col, window=window, exclude_ex_div=exclude_ex_div
        )

    total_signals = 0
    hits = 0
    strict_hits = 0
    total_pivots = 0
    captured_pivots = 0

    price_errors: List[float] = []
    lags: List[int] = []
    false_adverse: List[float] = []
    events: List[Dict[str, object]] = []

    for code, df in panel.items():
        raw_mask = signal_masks.get(code)
        if raw_mask is None or len(raw_mask) != len(df):
            continue

        dates = df["date"].to_numpy()
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        gt_vals = df[gt_col].to_numpy()
        gt_prices = df[price_col].to_numpy(dtype=float)
        ex_div_eval = df["near_ex_div_eval"].to_numpy() if "near_ex_div_eval" in df.columns else np.zeros(len(df), dtype=int)

        sig_mask = apply_cooldown(np.asarray(raw_mask, dtype=bool), cooldown=cooldown)
        period_mask = (dates >= start_date) & (dates <= end_date)
        if exclude_ex_div:
            period_mask = period_mask & (ex_div_eval == 0)

        # 僅評估區間內且預留最後 10 根以外的真實極值以利計算 Recall
        n = len(df)
        pivot_indices_all = np.where(gt_vals == target_val)[0]
        eval_pivots = [
            p for p in pivot_indices_all
            if (start_date <= dates[p] <= end_date) and (p <= n - 11) and (not exclude_ex_div or ex_div_eval[p] == 0)
        ]
        total_pivots += len(eval_pivots)

        sig_indices = np.where(sig_mask & period_mask)[0]
        captured_set = set()

        for s_idx in sig_indices:
            total_signals += 1
            best_p = None
            best_abs_lag = 999999

            for p_idx in pivot_indices_all:
                lag = int(s_idx - p_idx)
                if w_low <= lag <= w_high:
                    if abs(lag) < best_abs_lag or (abs(lag) == best_abs_lag and lag >= 0):
                        best_abs_lag = abs(lag)
                        best_p = int(p_idx)

            is_hit = best_p is not None
            lag_val = None
            err_pct = None
            adverse_pct = None

            if is_hit and best_p is not None:
                hits += 1
                lag_val = int(s_idx - best_p)
                if sw_low <= lag_val <= sw_high:
                    strict_hits += 1
                p_price = float(gt_prices[best_p])
                if not np.isfinite(p_price) or p_price <= 0:
                    p_price = float(lows[best_p] if direction == "LOW" else highs[best_p])
                if p_price > 0:
                    if direction == "LOW":
                        err_pct = (closes[s_idx] - p_price) / p_price * 100.0
                    else:
                        err_pct = (p_price - closes[s_idx]) / p_price * 100.0
                    price_errors.append(float(err_pct))
                lags.append(lag_val)
                if best_p in eval_pivots:
                    captured_set.add(best_p)
            else:
                # 誤報後 15 個交易日內的最大逆向波動（%）
                fwd_end = min(n, s_idx + 16)
                if fwd_end > s_idx + 1 and closes[s_idx] > 0:
                    if direction == "LOW":
                        adv = (closes[s_idx] - float(np.min(lows[s_idx + 1 : fwd_end]))) / closes[s_idx] * 100.0
                    else:
                        adv = (float(np.max(highs[s_idx + 1 : fwd_end])) - closes[s_idx]) / closes[s_idx] * 100.0
                    adverse_pct = max(0.0, float(adv))
                    false_adverse.append(adverse_pct)

            if return_events:
                events.append(
                    {
                        "code": code,
                        "date": str(dates[s_idx]),
                        "direction": direction,
                        "close": round(float(closes[s_idx]), 2),
                        "is_hit": bool(is_hit),
                        "lag_days": lag_val,
                        "price_err_pct": round(err_pct, 2) if err_pct is not None else None,
                        "adverse_15d_pct": round(adverse_pct, 2) if adverse_pct is not None else None,
                    }
                )

        captured_pivots += len(captured_set)

    hit_rate = (hits / total_signals * 100.0) if total_signals > 0 else 0.0
    strict_hit_rate = (strict_hits / total_signals * 100.0) if total_signals > 0 else 0.0
    recall = (captured_pivots / total_pivots * 100.0) if total_pivots > 0 else 0.0
    lift = (hit_rate / baseline_density_pct) if baseline_density_pct > 0 else 0.0

    def _stat(arr: List[float] | List[int], fn: str) -> float:
        if not arr:
            return 0.0
        a = np.asarray(arr, dtype=float)
        if fn == "median":
            return float(np.median(a))
        if fn == "mean":
            return float(np.mean(a))
        if fn == "p75":
            return float(np.percentile(a, 75))
        if fn == "p25":
            return float(np.percentile(a, 25))
        return 0.0

    metrics: Dict[str, float | int] = {
        "signals": int(total_signals),
        "hits": int(hits),
        "total_pivots": int(total_pivots),
        "captured_pivots": int(captured_pivots),
        "baseline_density_pct": round(float(baseline_density_pct), 2),
        "hit_rate_pct": round(float(hit_rate), 2),
        "strict_hit_rate_pct": round(float(strict_hit_rate), 2),
        "recall_pct": round(float(recall), 2),
        "lift": round(float(lift), 2),
        "median_price_err_pct": round(_stat(price_errors, "median"), 2),
        "mean_price_err_pct": round(_stat(price_errors, "mean"), 2),
        "p75_price_err_pct": round(_stat(price_errors, "p75"), 2),
        "median_lag_days": round(_stat(lags, "median"), 2),
        "mean_lag_days": round(_stat(lags, "mean"), 2),
        "p25_lag_days": round(_stat(lags, "p25"), 2),
        "p75_lag_days": round(_stat(lags, "p75"), 2),
        "false_alarm_adverse_median_pct": round(_stat(false_adverse, "median"), 2),
    }
    return metrics, events
