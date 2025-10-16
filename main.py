#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bitget 现货 双均线（4h）交易机器人 - asyncio + YAML 配置版
功能：
- 双均线(金叉买入、死叉清仓为USDT)，仅在 4h K线收盘时触发
- 模拟盘(PAPER) / 实盘(LIVE) 可切换
- 实时估算收益率并日志落盘（控制台 + 文件）
- 交易与状态持久化：logs/trades.csv, state/paper_state.json, state/live_initial_equity.json, logs/bitget_dual_ma.log

注意：
- 现货市价买单 size 是 USDT 金额；市价卖单 size 是 BASE 数量。
- 请先用 PAPER 模式验证策略，再切 LIVE。
"""

import os
import io
import csv
import json
import yaml
import hmac
import base64
import hashlib
import asyncio
import logging
import pathlib
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional, Tuple, List

import aiohttp
import pandas as pd
from datetime import datetime, timezone

# =========================
# 配置加载
# =========================
def load_config(path="config.yaml") -> Dict[str, Any]:
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"配置文件 {p} 不存在。")
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

CFG = load_config()

MODE: str = CFG["mode"].upper()             # PAPER / LIVE
BASE_URL: str = CFG["http"]["base_url"]
POLL_SEC: int = int(CFG["http"]["poll_sec"])

API_KEY: str = CFG["account"]["api_key"]
API_SECRET: str = CFG["account"]["api_secret"]
API_PASSPHRASE: str = CFG["account"]["api_passphrase"]

BASE_COIN: str = CFG["symbol"]["base"]
QUOTE_COIN: str = CFG["symbol"]["quote"]
SYMBOL: str = CFG["symbol"]["pair"]

GRANULARITY: str = CFG["strategy"]["granularity"]
FAST_MA: int = int(CFG["strategy"]["fast_ma"])
SLOW_MA: int = int(CFG["strategy"]["slow_ma"])
CANDLES_LIMIT: int = max(FAST_MA, SLOW_MA) + 5

PAPER_INIT_USDT: float = float(CFG["paper"]["initial_usdt"])
PAPER_TAKER_FEE: float = float(CFG["paper"]["taker_fee"])
BUY_QUOTE_FRACTION: float = float(CFG["paper"]["buy_quote_fraction"])

MIN_NOTIONAL_USDT: float = float(CFG["limits"]["min_notional_usdt"])

LOG_DIR = pathlib.Path(CFG["paths"]["log_dir"]); LOG_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR = pathlib.Path(CFG["paths"]["state_dir"]); STATE_DIR.mkdir(parents=True, exist_ok=True)
TRADE_CSV = pathlib.Path(CFG["paths"]["trade_csv"]); TRADE_CSV.parent.mkdir(parents=True, exist_ok=True)
LOG_FILE = pathlib.Path(CFG["paths"]["log_file"]); LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# =========================
# 日志
# =========================
logger = logging.getLogger("bitget-dual-ma-async")
logger.setLevel(logging.INFO)
fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

ch = logging.StreamHandler()
ch.setFormatter(fmt)
logger.addHandler(ch)

fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
fh.setFormatter(fmt)
logger.addHandler(fh)

# =========================
# 基础校验
# =========================
if MODE == "LIVE" and not (API_KEY and API_SECRET and API_PASSPHRASE):
    logger.warning("LIVE 模式未检测到完整 API Key/Secret/Passphrase。将无法正常实盘。")

# =========================
# 工具函数：签名与时间
# =========================
def utc_ms() -> str:
    return str(int(datetime.now(timezone.utc).timestamp() * 1000))

def sign_bitget(timestamp: str, method: str, request_path: str, query: str = "", body: str = "") -> str:
    """
    Bitget 签名：
    prehash = timestamp + method.upper() + requestPath + (?query) + body
    然后 HMAC-SHA256(secret) 再 Base64
    """
    prehash = f"{timestamp}{method.upper()}{request_path}"
    if query:
        prehash += f"?{query}"
    prehash += body
    mac = hmac.new(API_SECRET.encode(), prehash.encode(), hashlib.sha256).digest()
    return base64.b64encode(mac).decode()

def build_headers(timestamp: str, signature: str) -> Dict[str, str]:
    return {
        "ACCESS-KEY": API_KEY,
        "ACCESS-SIGN": signature,
        "ACCESS-TIMESTAMP": timestamp,
        "ACCESS-PASSPHRASE": API_PASSPHRASE,
        "Content-Type": "application/json",
        "locale": "en-US",
    }

# =========================
# HTTP Client
# =========================
class BitgetClientAsync:
    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self):
        # 细粒度超时：连接、读、总时长
        timeout = aiohttp.ClientTimeout(connect=10, sock_read=25, total=35)
        # 使用系统代理（HTTP_PROXY / HTTPS_PROXY），提升在受限网络下的连通性
        # ttl_dns_cache 避免频繁DNS解析；limit=0 由aiohttp自行管理连接池
        connector = aiohttp.TCPConnector(ttl_dns_cache=600)

        self.session = aiohttp.ClientSession(
            timeout=timeout,
            connector=connector,
            trust_env=True,  # 允许走系统代理
            headers={
                "User-Agent": "BitgetDualMA/1.0 (+https://example.com)",
                "Accept": "application/json",
            },
        )
        return self

    async def __aexit__(self, *exc):
        if self.session:
            await self.session.close()

    async def _request_with_retry(self, method: str, url: str, **kwargs) -> Dict[str, Any]:
        """
        公共重试：在网络抖动/暂时超时下更稳健（指数退避 + 抖动）。
        对 5xx/网络错误/超时重试；对 4xx 不重试（参数问题应直接报错）。
        """
        assert self.session
        max_attempts = 4
        backoff = 1.2  # 初始退避秒
        for attempt in range(1, max_attempts + 1):
            t0 = datetime.now(timezone.utc)
            try:
                async with self.session.request(method, url, **kwargs) as resp:
                    resp.raise_for_status()
                    data = await resp.json()
                    t1 = datetime.now(timezone.utc)
                    took = (t1 - t0).total_seconds()
                    logger.info(f"{method} {url} | {resp.status} | {took:.2f}s")
                    return data
            except aiohttp.ClientResponseError as e:
                # 4xx 基本是参数问题，不重试；5xx重试
                if 500 <= e.status < 600 and attempt < max_attempts:
                    await asyncio.sleep(backoff)
                    backoff *= 2
                    continue
                raise
            except (aiohttp.ClientConnectorError, aiohttp.ServerTimeoutError, asyncio.TimeoutError, aiohttp.ClientError):
                if attempt < max_attempts:
                    await asyncio.sleep(backoff + 0.3 * attempt)
                    backoff *= 2
                    continue
                raise

    # -------- 公共 GET --------
    async def public_get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        return await self._request_with_retry("GET", url, params=params)

    # -------- 私有 GET --------
    async def private_get(self, path: str, params: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        query = "&".join([f"{k}={params[k]}" for k in sorted(params.keys())]) if params else ""
        ts = utc_ms()
        sig = sign_bitget(ts, "GET", path, query, "")
        headers = build_headers(ts, sig)
        return await self._request_with_retry("GET", url if not query else f"{url}?{query}", headers=headers)

    # -------- 私有 POST --------
    async def private_post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, separators=(",", ":"))
        ts = utc_ms()
        sig = sign_bitget(ts, "POST", path, "", body)
        headers = build_headers(ts, sig)
        return await self._request_with_retry("POST", url, headers=headers, data=body)


# 周期对应毫秒（用于计算 startTime）
def period_to_ms(period: str) -> int:
    MAP = {
        "1min": 60_000, "3min": 180_000, "5min": 300_000, "15min": 900_000, "30min": 1_800_000,
        "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000, "12h": 43_200_000,
        "1day": 86_400_000, "3day": 259_200_000, "1week": 604_800_000, "1M": 2_592_000_000,
        "6Hutc": 21_600_000, "12Hutc": 43_200_000, "1Dutc": 86_400_000, "3Dutc": 259_200_000,
        "1Wutc": 604_800_000, "1Mutc": 2_592_000_000
    }
    return MAP[period]

# =========================
# 行情（现货 K 线）
# =========================
async def fetch_spot_candles(client, symbol: str, granularity: str, limit: int) -> pd.DataFrame:
    # v2 文档建议带 startTime/endTime；不带时部分机房会给 400172
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    # 多给一点缓冲：按周期 * (limit+5) 回溯
    window = period_to_ms(granularity) * (int(limit) + 5)
    start_ms = end_ms - window

    params = {
        "symbol": symbol,
        "granularity": granularity,  # e.g. "4h"
        "startTime": str(start_ms),
        "endTime": str(end_ms),
        "limit": str(limit)
    }
    data = await client.public_get("/api/v2/spot/market/candles", params)
    if data.get("code") != "00000":
        raise RuntimeError(f"fetch_spot_candles failed: {data}")

    rows = data.get("data", [])
    # v2 返回格式 index[0..7] 同文档
    df = pd.DataFrame(rows, columns=[
        "ts","open","high","low","close","vol_base","vol_usdt","vol_quote"
    ])
    df["ts"] = df["ts"].astype("int64")
    for c in ["open","high","low","close","vol_base","vol_usdt","vol_quote"]:
        df[c] = df[c].astype(float)
    df = df.sort_values("ts").reset_index(drop=True)
    return df


# =========================
# 账户与下单（实盘）
# =========================
async def get_spot_balances_live(client: BitgetClientAsync) -> Dict[str, Dict[str, float]]:
    res = await client.private_get("/api/v2/spot/account/assets", {})
    if res.get("code") != "00000":
        raise RuntimeError(f"get_spot_balances_live failed: {res}")
    out = {}
    for row in res.get("data", []):
        # v2 字段通常为 'coin'，有的环境返回小写，统一 upper
        name = (row.get("coin") or row.get("coinName") or "").upper()
        out[name] = {
            "available": float(row.get("available", "0")),
            "frozen": float(row.get("frozen", "0")),
            "locked": float(row.get("locked", "0")),
            "limitAvailable": float(row.get("limitAvailable", "0")),
        }
    return out


async def place_spot_market_order_live(client: BitgetClientAsync, symbol: str, side: str, size: float) -> Dict[str, Any]:
    payload = {
        "symbol": symbol,
        "side": side,               # "buy" or "sell"
        "orderType": "market",
        "size": str(size),          # buy: USDT金额； sell: BASE数量
    }
    return await client.private_post("/api/v2/spot/trade/place-order", payload)

# =========================
# 模拟盘状态
# =========================
@dataclass
class PaperState:
    usdt: float
    base: float
    taker_fee: float
    initial_equity: float
    last_price: float = 0.0

    @property
    def equity(self) -> float:
        return self.usdt + self.base * self.last_price

    @property
    def return_rate(self) -> float:
        return (self.equity / self.initial_equity - 1.0) if self.initial_equity > 0 else 0.0

def paper_state_path() -> pathlib.Path:
    return STATE_DIR / "paper_state.json"

def live_init_equity_path() -> pathlib.Path:
    return STATE_DIR / "live_initial_equity.json"

def load_paper_state() -> PaperState:
    p = paper_state_path()
    if p.exists():
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            return PaperState(**obj)
        except Exception:
            logger.warning("载入 paper_state 失败，使用配置初始值。")
    return PaperState(usdt=PAPER_INIT_USDT, base=0.0, taker_fee=PAPER_TAKER_FEE, initial_equity=PAPER_INIT_USDT)

def save_paper_state(state: PaperState):
    paper_state_path().write_text(json.dumps(asdict(state), ensure_ascii=False, indent=2), encoding="utf-8")

# =========================
# 技术指标/信号
# =========================
def compute_ma_cross_signal(df: pd.DataFrame, fast: int, slow: int) -> Tuple[Optional[str], float, float]:
    """
    返回 ("golden" | "dead" | None, ma_fast_last, ma_slow_last)
    基于最后两根已收盘K线判断穿越。
    """
    close = df["close"]
    ma_fast = close.rolling(fast).mean()
    ma_slow = close.rolling(slow).mean()
    if len(df) < max(fast, slow) + 1:
        return None, float("nan"), float("nan")

    prev_fast, prev_slow = ma_fast.iloc[-2], ma_slow.iloc[-2]
    curr_fast, curr_slow = ma_fast.iloc[-1], ma_slow.iloc[-1]

    if pd.isna(prev_fast) or pd.isna(prev_slow) or pd.isna(curr_fast) or pd.isna(curr_slow):
        return None, curr_fast, curr_slow

    if prev_fast <= prev_slow and curr_fast > curr_slow:
        return "golden", float(curr_fast), float(curr_slow)
    if prev_fast >= prev_slow and curr_fast < curr_slow:
        return "dead", float(curr_fast), float(curr_slow)
    return None, float(curr_fast), float(curr_slow)

def last_bar_ts(df: pd.DataFrame) -> int:
    return int(df["ts"].iloc[-1])

# =========================
# 交易记录 CSV
# =========================
def append_trade_csv(ts_ms: int, action: str, price: float, size: float, mode: str, note: str = ""):
    new_file = not TRADE_CSV.exists()
    with open(TRADE_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time_ms", "action", "price", "size", "mode", "note"])
        w.writerow([ts_ms, action, f"{price:.8f}", f"{size:.8f}", mode, note])

# =========================
# 策略执行（PAPER / LIVE）
# =========================
async def exec_signal_paper(state: PaperState, signal: Optional[str], last_price: float):
    state.last_price = last_price
    if signal is None:
        return

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    if signal == "golden":
        usdt_to_spend = state.usdt * BUY_QUOTE_FRACTION
        if usdt_to_spend < MIN_NOTIONAL_USDT:
            logger.info("PAPER: USDT 不足最小成交额，跳过买入。")
            return
        usdt_after_fee = usdt_to_spend * (1.0 - state.taker_fee)
        base_bought = usdt_after_fee / last_price
        state.usdt -= usdt_to_spend
        state.base += base_bought
        append_trade_csv(now_ms, "BUY", last_price, base_bought, "PAPER")
        logger.info(f"PAPER 交易 | 金叉买入 | price={last_price:.2f} | base+={base_bought:.8f} | usdt-={usdt_to_spend:.2f}")

    elif signal == "dead":
        if state.base <= 1e-12:
            logger.info("PAPER: 无可卖出 BASE，跳过。")
            return
        base_to_sell = state.base
        usdt_got = base_to_sell * last_price * (1.0 - state.taker_fee)
        state.base = 0.0
        state.usdt += usdt_got
        append_trade_csv(now_ms, "SELL", last_price, base_to_sell, "PAPER")
        logger.info(f"PAPER 交易 | 死叉清仓 | price={last_price:.2f} | base-={base_to_sell:.8f} | usdt+={usdt_got:.2f}")

    save_paper_state(state)

async def exec_signal_live(client: BitgetClientAsync, signal: Optional[str], last_price: float):
    if signal is None:
        return

    balances = await get_spot_balances_live(client)
    base_avail = balances.get(BASE_COIN, {}).get("available", 0.0)
    usdt_avail = balances.get(QUOTE_COIN, {}).get("available", 0.0)
    logger.info(f"LIVE 余额 | {BASE_COIN}={base_avail:.8f} | {QUOTE_COIN}={usdt_avail:.2f}")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    if signal == "golden":
        usdt_to_spend = usdt_avail * BUY_QUOTE_FRACTION
        if usdt_to_spend < MIN_NOTIONAL_USDT:
            logger.info("LIVE: USDT 不足最小成交额，跳过买入。")
            return
        res = await place_spot_market_order_live(client, SYMBOL, "buy", usdt_to_spend)
        append_trade_csv(now_ms, "BUY", last_price, usdt_to_spend/last_price, "LIVE", note=json.dumps(res, ensure_ascii=False))
        logger.info(f"LIVE 下单 | 金叉买入 市价 | USDT={usdt_to_spend:.2f} | resp={res}")

    elif signal == "dead":
        if base_avail <= 0:
            logger.info("LIVE: 无可卖出 BASE，跳过。")
            return
        res = await place_spot_market_order_live(client, SYMBOL, "sell", base_avail)
        append_trade_csv(now_ms, "SELL", last_price, base_avail, "LIVE", note=json.dumps(res, ensure_ascii=False))
        logger.info(f"LIVE 下单 | 死叉清仓 市价 | BASE={base_avail:.8f} | resp={res}")

# =========================
# 收益率估算
# =========================
async def estimate_equity_and_return(client: BitgetClientAsync, mode: str, last_price: float, paper_state: Optional[PaperState]) -> Tuple[float, float]:
    if mode == "PAPER":
        assert paper_state is not None
        paper_state.last_price = last_price
        return paper_state.equity, paper_state.return_rate

    # LIVE: 用当前余额估算；首次运行记录初始权益基准
    try:
        balances = await get_spot_balances_live(client)
        base_avail = balances.get(BASE_COIN, {}).get("available", 0.0)
        usdt_avail = balances.get(QUOTE_COIN, {}).get("available", 0.0)
        equity = usdt_avail + base_avail * last_price

        p = live_init_equity_path()
        if p.exists():
            init = json.loads(p.read_text(encoding="utf-8")).get("initial_equity", equity)
        else:
            init = equity
            p.write_text(json.dumps({"initial_equity": init}), encoding="utf-8")

        rr = (equity / init - 1.0) if init > 0 else 0.0
        return equity, rr
    except Exception as e:
        logger.warning(f"估算 LIVE 收益率失败：{e}")
        return 0.0, 0.0

# =========================
# 主任务循环
# =========================
async def run_bot():
    logger.info(f"启动 Bitget 双均线异步机器人 | MODE={MODE} | SYMBOL={SYMBOL} | 4h | fast={FAST_MA} slow={SLOW_MA}")
    paper_state: Optional[PaperState] = None
    if MODE == "PAPER":
        paper_state = load_paper_state()
        logger.info(f"PAPER 初始状态: {paper_state}")

    last_handled_bar_ts: Optional[int] = None

    async with BitgetClientAsync() as client:
        while True:
            try:
                df = await fetch_spot_candles(client, SYMBOL, GRANULARITY, CANDLES_LIMIT)
                if df.empty:
                    logger.warning("K线数据为空，等待重试……")
                    await asyncio.sleep(POLL_SEC)
                    continue

                cur_ts = last_bar_ts(df)
                last_price = float(df["close"].iloc[-1])

                # 实时打印收益与权益
                equity, rr = await estimate_equity_and_return(client, MODE, last_price, paper_state)
                logger.info(f"当前价={last_price:.2f} | 估算权益={equity:.2f} | 收益率={rr*100:.2f}%")

                # 仅在**新收盘K线**出现时决策
                if last_handled_bar_ts is not None and cur_ts == last_handled_bar_ts:
                    await asyncio.sleep(POLL_SEC)
                    continue

                signal, ma_f, ma_s = compute_ma_cross_signal(df, FAST_MA, SLOW_MA)
                logger.info(f"新K线收盘 | ts={cur_ts} | close={last_price:.2f} | MA{FAST_MA}={ma_f:.2f} | MA{SLOW_MA}={ma_s:.2f} | 信号={signal}")

                if MODE == "PAPER":
                    await exec_signal_paper(paper_state, signal, last_price)
                else:
                    await exec_signal_live(client, signal, last_price)

                last_handled_bar_ts = cur_ts
                await asyncio.sleep(POLL_SEC)

            except aiohttp.ClientResponseError as e:
                logger.error(f"HTTP 响应错误：{e.status} {e.message}")
                await asyncio.sleep(POLL_SEC)
            except aiohttp.ClientError as e:
                logger.error(f"HTTP 客户端错误：{e}")
                await asyncio.sleep(POLL_SEC)
            except Exception as e:
                logger.exception(f"未预期异常：{e}")
                await asyncio.sleep(POLL_SEC)

# =========================
# 入口
# =========================
if __name__ == "__main__":
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        logger.info("收到中断信号，退出。")