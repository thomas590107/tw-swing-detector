"""台股大盤雙指數與流動性前 180 檔個股未還原日線資料抓取與快取模組。"""

from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

from .config import (
    ALL_STOCKS_FILE,
    ALL_STOCK_MIN_BARS,
    FALLBACK_TPEX_UNIVERSE,
    FALLBACK_TWSE_UNIVERSE,
    FULL_MARKET_WARMUP_START,
    HTTP_HEADERS,
    MIN_HISTORY_BARS,
    RAW_DIR,
    TPEX_TARGET,
    TWSE_TARGET,
    UNIVERSE_FILE,
    WARMUP_START_DATE,
    YAHOO_PERIOD1,
    YAHOO_PERIOD1_5Y,
    YAHOO_PERIOD2,
)

LOGGER = logging.getLogger(__name__)
TAIPEI_TZ = timezone(timedelta(hours=8))

RAW_COLUMNS = ["date", "open", "high", "low", "close", "volume", "is_ex_div", "div_amount"]


def _safe_filename(code: str) -> str:
    return code.replace("^", "").replace("/", "_")


def _parse_int(value: object) -> int:
    if value is None:
        return 0
    s = str(value).replace(",", "").strip()
    if not s or s in {"-", "--", "N/A"}:
        return 0
    try:
        return int(float(s))
    except ValueError:
        return 0


def _parse_float(value: object) -> float:
    if value is None:
        return float("nan")
    s = str(value).replace(",", "").strip()
    if not s or s in {"-", "--", "---", "N/A"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _normalize_date(raw_date: str) -> Optional[str]:
    """支援西元年 YYYY/MM/DD、YYYY-MM-DD、YYYYMMDD 與民國年 YYY/MM/DD、YYYMMDD 轉換為 YYYY-MM-DD。"""
    s = str(raw_date).strip().replace("-", "/")
    s = re.sub(r"[^0-9/]", "", s)
    if "/" not in s:
        if len(s) == 7 and s.isdigit():
            year, month, day = int(s[:3]) + 1911, int(s[3:5]), int(s[5:7])
            return f"{year:04d}-{month:02d}-{day:02d}"
        if len(s) == 8 and s.isdigit():
            year, month, day = int(s[:4]), int(s[4:6]), int(s[6:8])
            return f"{year:04d}-{month:02d}-{day:02d}"
        return None
    parts = s.split("/")
    if len(parts) != 3:
        return None
    try:
        year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    if year < 1900:
        year += 1911
    try:
        return f"{year:04d}-{month:02d}-{day:02d}"
    except Exception:
        return None


def _is_ordinary_stock(code: str) -> bool:
    """僅保留台灣 4 碼普通股，剔除 ETF(00xx)、DR(91xx)、權證與特別股。"""
    c = str(code).strip()
    if len(c) != 4 or not c.isdigit():
        return False
    if c.startswith("0") or c.startswith("91"):
        return False
    return True


def _request_json(url: str, timeout: int = 20, retries: int = 3) -> Optional[object]:
    backoffs = [1.0, 2.5, 5.0]
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = backoffs[min(attempt, len(backoffs) - 1)]
                time.sleep(wait)
                continue
            LOGGER.warning("HTTP %s for %s", resp.status_code, url)
            return None
        except Exception as exc:
            if attempt + 1 < retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
            else:
                LOGGER.warning("Request failed for %s: %s", url, exc)
    return None


def fetch_all_market_snapshot() -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]]]:
    """一次向 TWSE 與 TPEx 官方 OpenAPI 取得全部上市櫃普通股名單與當日最新收盤 OHLCV。"""
    twse_all: List[Dict[str, object]] = []
    tpex_all: List[Dict[str, object]] = []
    latest_bars: Dict[str, Dict[str, object]] = {}

    twse_data = _request_json("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=20, retries=2)
    if isinstance(twse_data, list):
        for row in twse_data:
            code = str(row.get("Code", "")).strip()
            name = str(row.get("Name", "")).strip()
            if not _is_ordinary_stock(code):
                continue
            val = _parse_int(row.get("TradeValue"))
            dt_str = _normalize_date(str(row.get("Date", "")))
            o = _parse_float(row.get("OpeningPrice"))
            h = _parse_float(row.get("HighestPrice"))
            l = _parse_float(row.get("LowestPrice"))
            c = _parse_float(row.get("ClosingPrice"))
            vol = _parse_int(row.get("TradeVolume"))
            twse_all.append(
                {
                    "code": code,
                    "name": name,
                    "market": "TWSE",
                    "yahoo_symbol": f"{code}.TW",
                    "trade_value": val,
                }
            )
            if dt_str and np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c) and c > 0 and h >= l:
                latest_bars[code] = {
                    "date": dt_str,
                    "open": round(o, 4),
                    "high": round(h, 4),
                    "low": round(l, 4),
                    "close": round(c, 4),
                    "volume": max(0, vol),
                    "is_ex_div": 0,
                    "div_amount": 0.0,
                }
        twse_all.sort(key=lambda x: int(x["trade_value"]), reverse=True)
        LOGGER.info("TWSE OpenAPI 取得全部普通股 %d 檔", len(twse_all))

    tpex_data = _request_json(
        "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes",
        timeout=30,
        retries=2,
    )
    if isinstance(tpex_data, list):
        for row in tpex_data:
            code = str(row.get("SecuritiesCompanyCode", "")).strip()
            name = str(row.get("CompanyName", "")).strip()
            if not _is_ordinary_stock(code):
                continue
            val = _parse_int(row.get("TransactionAmount"))
            dt_str = _normalize_date(str(row.get("Date", "")))
            o = _parse_float(row.get("Open"))
            h = _parse_float(row.get("High"))
            l = _parse_float(row.get("Low"))
            c = _parse_float(row.get("Close"))
            vol = _parse_int(row.get("TradingShares"))
            tpex_all.append(
                {
                    "code": code,
                    "name": name,
                    "market": "TPEx",
                    "yahoo_symbol": f"{code}.TWO",
                    "trade_value": val,
                }
            )
            if dt_str and np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c) and c > 0 and h >= l:
                latest_bars[code] = {
                    "date": dt_str,
                    "open": round(o, 4),
                    "high": round(h, 4),
                    "low": round(l, 4),
                    "close": round(c, 4),
                    "volume": max(0, vol),
                    "is_ex_div": 0,
                    "div_amount": 0.0,
                }
        tpex_all.sort(key=lambda x: int(x["trade_value"]), reverse=True)
        LOGGER.info("TPEx OpenAPI 取得全部普通股 %d 檔", len(tpex_all))

    # 補足備援名單（防止官方 API 暫時異常，並跨市場去重避免轉上市股重複）
    seen_all = {str(x["code"]) for x in twse_all} | {str(x["code"]) for x in tpex_all}
    for code, name in FALLBACK_TWSE_UNIVERSE:
        if code not in seen_all:
            twse_all.append({"code": code, "name": name, "market": "TWSE", "yahoo_symbol": f"{code}.TW", "trade_value": 0})
            seen_all.add(code)
    for code, name in FALLBACK_TPEX_UNIVERSE:
        if code not in seen_all:
            tpex_all.append({"code": code, "name": name, "market": "TPEx", "yahoo_symbol": f"{code}.TWO", "trade_value": 0})
            seen_all.add(code)

    # 確保最終清單完全無重複 code（上市優先）
    combined = []
    final_seen = set()
    for x in twse_all + tpex_all:
        c = str(x["code"])
        if c not in final_seen:
            final_seen.add(c)
            combined.append(x)
    return combined, latest_bars


def fetch_candidate_universe() -> List[Dict[str, object]]:
    """從全市場清單中取出流動性前段候選名單（供 180 檔寬度核心池篩選）。"""
    all_list, _ = fetch_all_market_snapshot()
    twse_c = [x for x in all_list if x["market"] == "TWSE"][:165]
    tpex_c = [x for x in all_list if x["market"] == "TPEx"][:75]
    return twse_c + tpex_c


def fetch_yahoo_symbol(
    yahoo_sym: str,
    period1: int = YAHOO_PERIOD1,
    min_start_date: str = WARMUP_START_DATE,
) -> Optional[pd.DataFrame]:
    """向 Yahoo Finance v8 Chart API 下載未還原 OHLCV 與除息事件（UTC+8 日期）。"""
    encoded = quote(yahoo_sym, safe="")
    period2 = max(YAHOO_PERIOD2, int(time.time()) + 172800)
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?period1={period1}&period2={period2}&interval=1d&events=div,split"
    )
    payload = _request_json(url, timeout=18, retries=3)
    if not isinstance(payload, dict):
        return None
    results = payload.get("chart", {}).get("result")
    if not results:
        return None
    res = results[0]
    timestamps = res.get("timestamp") or []
    quotes = (res.get("indicators") or {}).get("quote") or []
    if not timestamps or not quotes:
        return None
    q = quotes[0]
    opens = q.get("open") or []
    highs = q.get("high") or []
    lows = q.get("low") or []
    closes = q.get("close") or []
    volumes = q.get("volume") or []

    rows = []
    for i, ts in enumerate(timestamps):
        if ts is None:
            continue
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        l = lows[i] if i < len(lows) else None
        c = closes[i] if i < len(closes) else None
        v = volumes[i] if i < len(volumes) else 0
        if o is None or h is None or l is None or c is None:
            continue
        o, h, l, c = float(o), float(h), float(l), float(c)
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
            continue
        dt_str = datetime.fromtimestamp(int(ts), tz=TAIPEI_TZ).strftime("%Y-%m-%d")
        if dt_str < min_start_date:
            continue
        rows.append(
            {
                "date": dt_str,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": int(v) if (v is not None and np.isfinite(float(v)) and float(v) >= 0) else 0,
            }
        )
    if not rows:
        return None

    df = pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df["is_ex_div"] = 0
    df["div_amount"] = 0.0

    # 解析除息事件並對齊至當日或下一個交易日
    div_events = (res.get("events") or {}).get("dividends") or {}
    if isinstance(div_events, dict) and div_events:
        date_list = df["date"].tolist()
        date_to_idx = {d: idx for idx, d in enumerate(date_list)}
        for ev in div_events.values():
            ev_ts = ev.get("date")
            ev_amt = ev.get("amount", 0.0)
            if ev_ts is None:
                continue
            ev_date = datetime.fromtimestamp(int(ev_ts), tz=TAIPEI_TZ).strftime("%Y-%m-%d")
            idx = date_to_idx.get(ev_date)
            if idx is None:
                # 尋找最接近的後續交易日（上限 3 日）
                pos = int(np.searchsorted(date_list, ev_date))
                if pos < len(date_list):
                    d0 = datetime.strptime(ev_date, "%Y-%m-%d")
                    d1 = datetime.strptime(date_list[pos], "%Y-%m-%d")
                    if 0 <= (d1 - d0).days <= 5:
                        idx = pos
            if idx is not None:
                df.at[idx, "is_ex_div"] = 1
                df.at[idx, "div_amount"] = round(float(ev_amt or 0.0), 4)

    return df[RAW_COLUMNS]


def _load_csv_cache(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, dtype={"date": str})
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                return None
            df[col] = pd.to_numeric(df[col], errors="coerce")
        if "is_ex_div" not in df.columns:
            df["is_ex_div"] = 0
        if "div_amount" not in df.columns:
            df["div_amount"] = 0.0
        df = df.dropna(subset=["date", "open", "high", "low", "close"])
        df = df[(df["close"] > 0) & (df["high"] >= df["low"])].sort_values("date").drop_duplicates("date")
        df["is_ex_div"] = pd.to_numeric(df["is_ex_div"], errors="coerce").fillna(0).astype(int)
        df["div_amount"] = pd.to_numeric(df["div_amount"], errors="coerce").fillna(0.0)
        return df[RAW_COLUMNS].reset_index(drop=True)
    except Exception:
        return None


def _month_list(start_ym: Tuple[int, int], end_ym: Tuple[int, int]) -> List[Tuple[int, int]]:
    months = []
    y, m = start_ym
    ey, em = end_ym
    while (y, m) <= (ey, em):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return months


def _fetch_tpex_index_month(ym: Tuple[int, int]) -> List[Dict[str, object]]:
    y, m = ym
    url = f"https://www.tpex.org.tw/www/zh-tw/indexInfo/inx?date={y:04d}/{m:02d}/01&response=json"
    data = _request_json(url, timeout=18, retries=2)
    if not isinstance(data, dict):
        return []
    tables = data.get("tables") or []
    if not tables:
        return []
    rows_raw = tables[0].get("data") or []
    parsed: List[Dict[str, object]] = []
    for r in rows_raw:
        if not isinstance(r, list) or len(r) < 5:
            continue
        dt_str = _normalize_date(str(r[0]))
        if not dt_str or dt_str < WARMUP_START_DATE:
            continue
        o = _parse_float(r[1])
        h = _parse_float(r[2])
        l = _parse_float(r[3])
        c = _parse_float(r[4])
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
            continue
        parsed.append(
            {
                "date": dt_str,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 0,
                "is_ex_div": 0,
                "div_amount": 0.0,
            }
        )
    return parsed


def fetch_otc_index(
    twii_df: pd.DataFrame,
    tpex_stock_dfs: Dict[str, pd.DataFrame],
    refresh: bool = False,
    use_cache: bool = False,
) -> pd.DataFrame:
    """抓取 TPEx 官方櫃買指數月查詢歷史日線，缺漏日則以上櫃 50 檔等權重日報酬平滑銜接。"""
    cache_path = RAW_DIR / "OTC.csv"
    if not refresh and cache_path.exists():
        cached = _load_csv_cache(cache_path)
        if cached is not None and len(cached) >= len(twii_df) * 0.8:
            LOGGER.info("從快取載入櫃買指數 OTC：%d 筆", len(cached))
            return cached
        if use_cache and cached is not None and len(cached) > 200:
            return cached

    end_date = twii_df["date"].max()
    ey, em = int(end_date[:4]), int(end_date[5:7])
    months = _month_list((2016, 9), (ey, em))

    all_rows: List[Dict[str, object]] = []
    if not use_cache:
        LOGGER.info("開始下載 TPEx 官方櫃買指數（共 %d 個月份）...", len(months))
        with ThreadPoolExecutor(max_workers=6) as ex:
            futures = {ex.submit(_fetch_tpex_index_month, ym): ym for ym in months}
            for fut in as_completed(futures):
                try:
                    all_rows.extend(fut.result())
                except Exception:
                    pass

    twii_dates = twii_df["date"].tolist()
    if all_rows:
        otc_df = pd.DataFrame(all_rows).drop_duplicates("date", keep="last").sort_values("date")
        otc_df = otc_df.set_index("date").reindex(twii_dates)
    else:
        otc_df = pd.DataFrame(index=twii_dates, columns=["open", "high", "low", "close", "volume", "is_ex_div", "div_amount"], dtype=float)

    official_count = int(otc_df["close"].notna().sum())
    LOGGER.info("TPEx 官方櫃買指數取得 %d / %d 交易日", official_count, len(twii_dates))

    # 若有缺漏交易日，使用上櫃池等權重報酬序列銜接（零未來函數備援）
    if official_count < len(twii_dates) and tpex_stock_dfs:
        close_mat = pd.DataFrame(
            {code: df.set_index("date")["close"].reindex(twii_dates) for code, df in tpex_stock_dfs.items()}
        )
        open_mat = pd.DataFrame(
            {code: df.set_index("date")["open"].reindex(twii_dates) for code, df in tpex_stock_dfs.items()}
        )
        high_mat = pd.DataFrame(
            {code: df.set_index("date")["high"].reindex(twii_dates) for code, df in tpex_stock_dfs.items()}
        )
        low_mat = pd.DataFrame(
            {code: df.set_index("date")["low"].reindex(twii_dates) for code, df in tpex_stock_dfs.items()}
        )
        ew_ret = close_mat.pct_change(fill_method=None).clip(-0.10, 0.10).mean(axis=1).fillna(0.0)
        ew_open_r = (open_mat / close_mat.shift(1) - 1.0).clip(-0.10, 0.10).mean(axis=1).fillna(0.0)
        ew_high_r = (high_mat / close_mat.shift(1) - 1.0).clip(-0.10, 0.10).mean(axis=1).fillna(0.0)
        ew_low_r = (low_mat / close_mat.shift(1) - 1.0).clip(-0.10, 0.10).mean(axis=1).fillna(0.0)

        closes = otc_df["close"].to_numpy(dtype=float).copy()
        opens = otc_df["open"].to_numpy(dtype=float).copy()
        highs = otc_df["high"].to_numpy(dtype=float).copy()
        lows = otc_df["low"].to_numpy(dtype=float).copy()

        # 先向後補齊，再以首個有效官方價往前反推
        first_valid = int(np.where(np.isfinite(closes))[0][0]) if np.any(np.isfinite(closes)) else -1
        if first_valid == -1:
            base = 130.0
            closes[0] = base
            opens[0] = base
            highs[0] = base * 1.005
            lows[0] = base * 0.995
            first_valid = 0

        for i in range(first_valid + 1, len(closes)):
            if not np.isfinite(closes[i]):
                prev_c = closes[i - 1]
                r_c = float(ew_ret.iloc[i])
                r_o = float(ew_open_r.iloc[i])
                r_h = float(ew_high_r.iloc[i])
                r_l = float(ew_low_r.iloc[i])
                c = prev_c * (1.0 + r_c)
                o = prev_c * (1.0 + r_o)
                h = max(o, c, prev_c * (1.0 + r_h))
                l = min(o, c, prev_c * (1.0 + r_l))
                closes[i], opens[i], highs[i], lows[i] = round(c, 2), round(o, 2), round(h, 2), round(l, 2)

        for i in range(first_valid - 1, -1, -1):
            if not np.isfinite(closes[i]):
                next_c = closes[i + 1]
                r_c = float(ew_ret.iloc[i + 1])
                c = next_c / max(1.0 + r_c, 0.5)
                closes[i] = round(c, 2)
                opens[i] = round(c, 2)
                highs[i] = round(c * 1.004, 2)
                lows[i] = round(c * 0.996, 2)

        otc_df["open"] = opens
        otc_df["high"] = highs
        otc_df["low"] = lows
        otc_df["close"] = closes
        LOGGER.info("已補齊櫃買指數缺漏日 %d 筆（銜接上櫃池等權重報酬）", len(twii_dates) - official_count)

    otc_df = otc_df.reset_index().rename(columns={"index": "date"})
    otc_df["volume"] = 0
    otc_df["is_ex_div"] = 0
    otc_df["div_amount"] = 0.0
    otc_df = otc_df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    otc_df[RAW_COLUMNS].to_csv(cache_path, index=False)
    return otc_df[RAW_COLUMNS]


def _topup_twii_from_twse(twii_df: pd.DataFrame) -> pd.DataFrame:
    """從 TWSE 官方 MI_5MINS_HIST 補齊 Yahoo ^TWII 可能延遲的最近 1~3 個交易日。"""
    url = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST?response=json"
    data = _request_json(url, timeout=10, retries=2)
    if not isinstance(data, dict):
        return twii_df
    rows_raw = data.get("data") or []
    if not rows_raw:
        return twii_df
    max_existing = str(twii_df["date"].max())
    added: List[Dict[str, object]] = []
    for r in rows_raw:
        if not isinstance(r, list) or len(r) < 5:
            continue
        dt_str = _normalize_date(str(r[0]))
        if not dt_str or dt_str <= max_existing:
            continue
        o, h, l, c = _parse_float(r[1]), _parse_float(r[2]), _parse_float(r[3]), _parse_float(r[4])
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(l) and np.isfinite(c)):
            continue
        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or h < l:
            continue
        added.append(
            {
                "date": dt_str,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 0,
                "is_ex_div": 0,
                "div_amount": 0.0,
            }
        )
    if not added:
        return twii_df
    merged = (
        pd.concat([twii_df, pd.DataFrame(added)[RAW_COLUMNS]], ignore_index=True)
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    merged.to_csv(RAW_DIR / "TWII.csv", index=False)
    LOGGER.info("已從 TWSE 官方端點補齊加權指數最新交易日 %d 筆（最新：%s）", len(added), merged["date"].max())
    return merged


def load_all_data(
    refresh: bool = False,
    use_cache: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """載入或下載完整研究資料集：universe、加權指數、櫃買指數、180 檔個股日線字典。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 加權指數 (^TWII) 並向 TWSE 官方補齊最新交易日
    twii_path = RAW_DIR / "TWII.csv"
    twii_df: Optional[pd.DataFrame] = None
    if not refresh and twii_path.exists():
        twii_df = _load_csv_cache(twii_path)
    if twii_df is None or (refresh and not use_cache):
        LOGGER.info("下載台灣加權指數 (^TWII)...")
        fetched = fetch_yahoo_symbol("^TWII")
        if fetched is not None and len(fetched) >= MIN_HISTORY_BARS:
            fetched.to_csv(twii_path, index=False)
            twii_df = fetched
    if twii_df is None or twii_df.empty:
        raise RuntimeError("無法取得台灣加權指數 (^TWII) 歷史資料，且本地無快取。")
    if not use_cache:
        twii_df = _topup_twii_from_twse(twii_df)

    # 2. 180 檔流動性池名單
    if not refresh and UNIVERSE_FILE.exists():
        universe_df = pd.read_csv(UNIVERSE_FILE, dtype={"code": str})
        if use_cache and len(universe_df) >= 120:
            stock_dfs: Dict[str, pd.DataFrame] = {}
            for _, row in universe_df.iterrows():
                code = str(row["code"])
                df = _load_csv_cache(RAW_DIR / f"{_safe_filename(code)}.csv")
                if df is not None and len(df) >= MIN_HISTORY_BARS:
                    stock_dfs[code] = df
            if len(stock_dfs) >= 120:
                universe_df = universe_df[universe_df["code"].isin(stock_dfs.keys())].reset_index(drop=True)
                tpex_dfs = {
                    str(r["code"]): stock_dfs[str(r["code"])]
                    for _, r in universe_df.iterrows()
                    if r["market"] == "TPEx" and str(r["code"]) in stock_dfs
                }
                otc_df = fetch_otc_index(twii_df, tpex_dfs, refresh=False, use_cache=True)
                return universe_df, twii_df, otc_df, stock_dfs

    candidates = fetch_candidate_universe() if (refresh or not UNIVERSE_FILE.exists()) else (
        pd.read_csv(UNIVERSE_FILE, dtype={"code": str}).to_dict(orient="records")
    )

    # 先從快取讀已有檔案，缺失者併發向 Yahoo 下載
    stock_dfs = {}
    to_download: List[Dict[str, object]] = []
    for item in candidates:
        code = str(item["code"])
        cpath = RAW_DIR / f"{_safe_filename(code)}.csv"
        if not refresh and cpath.exists():
            cached = _load_csv_cache(cpath)
            if cached is not None and len(cached) >= MIN_HISTORY_BARS:
                stock_dfs[code] = cached
                continue
        if not use_cache:
            to_download.append(item)

    if to_download:
        LOGGER.info("準備從 Yahoo Finance 下載 %d 檔候選個股未還原日線...", len(to_download))
        with ThreadPoolExecutor(max_workers=8) as ex:
            fut_map = {
                ex.submit(fetch_yahoo_symbol, str(item["yahoo_symbol"])): item
                for item in to_download
            }
            done = 0
            for fut in as_completed(fut_map):
                item = fut_map[fut]
                code = str(item["code"])
                done += 1
                try:
                    df = fut.result()
                except Exception:
                    df = None
                if df is not None and len(df) >= MIN_HISTORY_BARS:
                    df.to_csv(RAW_DIR / f"{_safe_filename(code)}.csv", index=False)
                    stock_dfs[code] = df
                else:
                    # 若單檔更新失敗，安全回退既有快取避免樣本流失
                    fallback_df = _load_csv_cache(RAW_DIR / f"{_safe_filename(code)}.csv")
                    if fallback_df is not None and len(fallback_df) >= MIN_HISTORY_BARS:
                        stock_dfs[code] = fallback_df
                if done % 30 == 0 or done == len(to_download):
                    LOGGER.info("下載進度 %d / %d（有效個股累計 %d 檔）", done, len(to_download), len(stock_dfs))

    # 依市場別選取前 130 檔上市 + 前 50 檔上櫃有效樣本
    twse_final = [x for x in candidates if x["market"] == "TWSE" and str(x["code"]) in stock_dfs][:TWSE_TARGET]
    tpex_final = [x for x in candidates if x["market"] == "TPEx" and str(x["code"]) in stock_dfs][:TPEX_TARGET]
    final_list = twse_final + tpex_final
    if len(final_list) < 100:
        raise RuntimeError(f"有效個股樣本數過低（僅 {len(final_list)} 檔），無法進行市場寬度研究。")

    universe_df = pd.DataFrame(final_list)
    universe_df.to_csv(UNIVERSE_FILE, index=False)

    final_codes = set(universe_df["code"].astype(str).tolist())
    stock_dfs = {k: v for k, v in stock_dfs.items() if k in final_codes}
    tpex_dfs = {str(r["code"]): stock_dfs[str(r["code"])] for _, r in universe_df.iterrows() if r["market"] == "TPEx"}

    # 3. 櫃買指數 (OTC)：若有快取則增量補抓當月與上月（跨月安全），無快取才抓全歷史
    otc_cached = _load_csv_cache(RAW_DIR / "OTC.csv")
    need_otc_refresh = refresh or (otc_cached is None) or (str(otc_cached["date"].max()) < str(twii_df["date"].max()))
    if need_otc_refresh and not use_cache and otc_cached is not None and len(otc_cached) >= len(twii_df) * 0.8:
        end_date = str(twii_df["date"].max())
        ey, em = int(end_date[:4]), int(end_date[5:7])
        py, pm = (ey - 1, 12) if em == 1 else (ey, em - 1)
        recent_rows = _fetch_tpex_index_month((py, pm)) + _fetch_tpex_index_month((ey, em))
        if recent_rows:
            merged_otc = (
                pd.concat([otc_cached, pd.DataFrame(recent_rows)[RAW_COLUMNS]], ignore_index=True)
                .drop_duplicates("date", keep="last")
                .sort_values("date")
                .reset_index(drop=True)
            )
            merged_otc.to_csv(RAW_DIR / "OTC.csv", index=False)
            otc_df = merged_otc
            LOGGER.info("已增量補齊櫃買指數 OTC（%04d/%02d～%04d/%02d）至 %s（共 %d 筆）", py, pm, ey, em, otc_df["date"].max(), len(otc_df))
        else:
            otc_df = fetch_otc_index(twii_df, tpex_dfs, refresh=True, use_cache=False)
    else:
        otc_df = fetch_otc_index(twii_df, tpex_dfs, refresh=refresh, use_cache=use_cache)

    LOGGER.info(
        "資料準備完成：上市 %d 檔 + 上櫃 %d 檔 = %d 檔，加權指數 %d 筆（%s），櫃買指數 %d 筆（%s）",
        len(twse_final), len(tpex_final), len(universe_df), len(twii_df), twii_df["date"].max(), len(otc_df), otc_df["date"].max(),
    )
    return universe_df, twii_df, otc_df, stock_dfs


def _merge_latest_bar(df: pd.DataFrame, bar: Optional[Dict[str, object]]) -> pd.DataFrame:
    """若官方盤後快照日期新於現有 DataFrame，安全增量附加單日 K 棒。"""
    if not bar:
        return df
    bar_date = str(bar["date"])
    if not df.empty and bar_date <= str(df["date"].max()):
        return df
    merged = (
        pd.concat([df, pd.DataFrame([bar])[RAW_COLUMNS]], ignore_index=True)
        .drop_duplicates("date", keep="last")
        .sort_values("date")
        .reset_index(drop=True)
    )
    return merged


def _days_between(d1: str, d2: str) -> int:
    try:
        t1 = datetime.strptime(d1[:10], "%Y-%m-%d")
        t2 = datetime.strptime(d2[:10], "%Y-%m-%d")
        return abs((t2 - t1).days)
    except Exception:
        return 9999


def load_full_market_stocks(
    core_stock_dfs: Dict[str, pd.DataFrame],
    latest_twii_date: str,
    refresh: bool = False,
    use_cache: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """載入或下載全部上市櫃普通股（近 5 年日線）：核心 180 檔沿用 10 年資料，其餘採快取＋每日官方增量或 Yahoo 補抓。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    latest_bars: Dict[str, Dict[str, object]] = {}

    if use_cache and ALL_STOCKS_FILE.exists():
        all_candidates = pd.read_csv(ALL_STOCKS_FILE, dtype={"code": str}).to_dict(orient="records")
    else:
        all_candidates, latest_bars = fetch_all_market_snapshot()
        if not all_candidates and ALL_STOCKS_FILE.exists():
            all_candidates = pd.read_csv(ALL_STOCKS_FILE, dtype={"code": str}).to_dict(orient="records")

    full_dfs: Dict[str, pd.DataFrame] = {}
    to_download: List[Dict[str, object]] = []
    incremental_count = 0

    for item in all_candidates:
        code = str(item["code"])
        # 1. 核心 180 檔直接沿用完整 10 年資料（並視需要補上官方當日快照）
        if code in core_stock_dfs:
            df = _merge_latest_bar(core_stock_dfs[code], latest_bars.get(code))
            full_dfs[code] = df
            continue

        cpath = RAW_DIR / f"{_safe_filename(code)}.csv"
        cached = _load_csv_cache(cpath) if cpath.exists() else None
        if cached is not None and len(cached) >= ALL_STOCK_MIN_BARS:
            max_dt = str(cached["date"].max())
            # 若使用快取模式，或本地快取距離最新交易日 ≤ 7 天，直接以官方盤後快照秒級增量更新
            if use_cache or _days_between(max_dt, latest_twii_date) <= 7:
                updated = _merge_latest_bar(cached, latest_bars.get(code))
                if len(updated) > len(cached):
                    updated.to_csv(cpath, index=False)
                    incremental_count += 1
                full_dfs[code] = updated
                continue

        if not use_cache:
            to_download.append(item)

    if to_download:
        LOGGER.info("全市場模式：準備下載 %d 檔上市櫃個股近 5.5 年未還原日線（12 執行緒併發）...", len(to_download))
        with ThreadPoolExecutor(max_workers=12) as ex:
            fut_map = {
                ex.submit(
                    fetch_yahoo_symbol,
                    str(item["yahoo_symbol"]),
                    YAHOO_PERIOD1_5Y,
                    FULL_MARKET_WARMUP_START,
                ): item
                for item in to_download
            }
            done = 0
            for fut in as_completed(fut_map):
                item = fut_map[fut]
                code = str(item["code"])
                done += 1
                try:
                    df = fut.result()
                except Exception:
                    df = None
                cpath = RAW_DIR / f"{_safe_filename(code)}.csv"
                if df is not None and len(df) >= ALL_STOCK_MIN_BARS:
                    df = _merge_latest_bar(df, latest_bars.get(code))
                    df.to_csv(cpath, index=False)
                    full_dfs[code] = df
                else:
                    fb = _load_csv_cache(cpath)
                    if fb is not None and len(fb) >= ALL_STOCK_MIN_BARS:
                        full_dfs[code] = _merge_latest_bar(fb, latest_bars.get(code))
                if done % 150 == 0 or done == len(to_download):
                    LOGGER.info("全市場下載進度 %d / %d（累計有效個股 %d 檔）", done, len(to_download), len(full_dfs))

    valid_meta = [x for x in all_candidates if str(x["code"]) in full_dfs]
    all_stocks_df = pd.DataFrame(valid_meta)
    all_stocks_df.to_csv(ALL_STOCKS_FILE, index=False)
    twse_n = int((all_stocks_df["market"] == "TWSE").sum()) if not all_stocks_df.empty else 0
    tpex_n = int((all_stocks_df["market"] == "TPEx").sum()) if not all_stocks_df.empty else 0
    LOGGER.info(
        "全市場可查詢池就緒：上市 %d 檔 + 上櫃 %d 檔 = 共 %d 檔（增量快取更新 %d 檔，新下載 %d 檔）",
        twse_n, tpex_n, len(all_stocks_df), incremental_count, len(to_download),
    )
    return all_stocks_df, full_dfs
