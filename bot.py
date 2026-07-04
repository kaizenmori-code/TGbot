import os
import json
import time
import threading
import numpy as np
import requests
from datetime import datetime
from flask import Flask

# ─── CONFIG ───────────────────────────────────────────────────────────────────

TOKEN = os.environ.get("TG_TOKEN", "")
CHAT_ID = os.environ.get("TG_CHAT_ID", "")
VIRTUAL_MODE = os.environ.get("VIRTUAL_MODE", "true").lower() != "false"

MY_WHITELIST = [
    "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT", "DOTUSDT",
    "LINKUSDT", "MATICUSDT", "NEARUSDT", "APTUSDT", "SUIUSDT",
    "HIVEUSDT", "KITEUSDT", "HUMUSDT", "SIGNUSDT"
]

# ── SCALP ──
SCALP_AMOUNT = 6.0
SCALP_MAX_POS = 3
SCALP_RSI = 40
SCALP_VOL_SPIKE = 1.5
SCALP_DROP_PCT = 2.0
SCALP_TP = 1.5
SCALP_SL = 0.8
SCALP_INTERVAL = 10
SCALP_MIN_VOL = 50000

# ── ROUND NUMBER ──
RN_AMOUNT = 6.0
RN_MAX_POS = 2
RN_TP = 1.2
RN_SL = 0.6
RN_PROXIMITY = 0.003
RN_VOL_MULT = 1.3
RN_INTERVAL = 15
RN_MIN_VOL = 50000

# ── V-SHAPE ──
VS_AMOUNT = 6.0
VS_MAX_POS = 2
VS_DROP_PCT = 3.0
VS_DROP_MINS = 5
VS_RECOVER_PCT = 0.5
VS_TP = 2.0
VS_SL = 1.0
VS_INTERVAL = 10
VS_MIN_VOL = 50000

# ── ГЛОБАЛ ──
BTC_DROP_LIMIT = 2.0
DAILY_LOSS_LIMIT = float(os.environ.get("DAILY_LOSS_LIMIT", 5.0))  # ФИКС: өмнө нь тодорхойлогдоогүй байсан
BLACKLIST_FILE = "blacklist.json"
TRADE_LOG_FILE = os.environ.get("TRADE_LOG_FILE", "trade_logs.json")
AI_BRAIN_FILE = "ai_brain.json"

_runtime = {
    "daily_loss": 0.0,
    "last_reset_date": "",
    "scalp_positions": {},
    "rn_positions": {},
    "vs_positions": {},
    "start_time": None,
    "scan_count": 0,
    "signal_count": 0,
}
_blacklist_cache = []
_blacklist_ts = 0

# ─── HELPERS ──────────────────────────────────────────────────────────────────
def fmt_price(p):
    if p >= 1: return f"{p:.4f}"
    if p >= 0.01: return f"{p:.6f}"
    return f"{p:.8f}"

def now_str(): return datetime.now().strftime("%H:%M:%S")
def pct(a, b): return (b - a) / a * 100 if a else 0

def load_blacklist():
    global _blacklist_cache, _blacklist_ts
    if time.time() - _blacklist_ts < 30:
        return _blacklist_cache
    try:
        if os.path.exists(BLACKLIST_FILE):
            with open(BLACKLIST_FILE) as f:
                _blacklist_cache = json.load(f)
        else:
            _blacklist_cache = []
    except Exception:
        _blacklist_cache = []
    _blacklist_ts = time.time()
    return _blacklist_cache

def save_blacklist(bl):
    global _blacklist_cache, _blacklist_ts
    with open(BLACKLIST_FILE, "w") as f:
        json.dump(bl, f)
    _blacklist_cache = bl
    _blacklist_ts = time.time()

def is_blacklisted(s): return s in load_blacklist()

def add_to_blacklist(symbol):
    bl = load_blacklist()
    if symbol not in bl:
        bl.append(symbol)
        save_blacklist(bl)
        send_telegram(f"🚫 *BLACKLISTED:* `{symbol.replace('USDT','')}`")

def send_telegram(msg, chat_id=None):
    if not TOKEN:
        print(f"[TG] {msg}")
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{TOKEN}/sendMessage",
            json={"chat_id": chat_id or CHAT_ID, "text": msg, "parse_mode": "Markdown"},
            timeout=10
        )
    except Exception as e:
        print(f"[TG] send error: {e}")

# ─── MEXC API ─────────────────────────────────────────────────────────────────
def get_klines(symbol, interval="1m", limit=30):
    try:
        r = requests.get(
            "https://api.mexc.com/api/v3/klines",
            params={"symbol": symbol, "interval": interval, "limit": limit},
            timeout=10
        )
        return r.json()
    except Exception:
        return []

def get_market_data():
    try:
        r = requests.get("https://api.mexc.com/api/v3/ticker/24hr", timeout=15).json()
        return {i["symbol"]: i for i in r if i["symbol"].endswith("USDT")}
    except Exception:
        return {}

def get_current_price(symbol):
    try:
        r = requests.get(
            f"https://api.mexc.com/api/v3/ticker/price?symbol={symbol}",
            timeout=5
        ).json()
        return float(r["price"])
    except Exception:
        return 0.0

def check_btc_health():
    try:
        r = requests.get(
            "https://api.mexc.com/api/v3/ticker/24hr?symbol=BTCUSDT",
            timeout=10
        ).json()
        c = float(r["priceChangePercent"])
        return c > -BTC_DROP_LIMIT, c
    except Exception:
        return True, 0.0

# ─── INDICATORS ───────────────────────────────────────────────────────────────
def calc_rsi(closes, period=14):
    if len(closes) < period + 1:
        return 50.0
    closes = np.array(closes, dtype=float)
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    ag = np.mean(gains[:period])
    al = np.mean(losses[:period])
    for g, l in zip(gains[period:], losses[period:]):
        ag = (ag * (period - 1) + g) / period
        al = (al * (period - 1) + l) / period
    if al == 0:
        return 100.0
    return round(100 - (100 / (1 + ag / al)), 2)

def calc_volume_spike(volumes):
    if len(volumes) < 5:
        return 1.0
    avg = np.mean(volumes[:-1])
    return volumes[-1] / avg if avg > 0 else 1.0

def get_round_levels(price):
    levels = []
    if price >= 100:
        step = 10
    elif price >= 10:
        step = 1
    elif price >= 1:
        step = 0.5
    elif price >= 0.1:
        step = 0.05
    elif price >= 0.01:
        step = 0.005
    else:
        step = 0.001

    base = round(price / step) * step
    for mult in [-2, -1, 0, 1, 2]:
        levels.append(round(base + mult * step, 10))
    return levels

def nearest_round_level(price):
    levels = get_round_levels(price)
    closest = min(levels, key=lambda x: abs(x - price))
    dist_pct = abs(pct(closest, price))
    return closest, dist_pct

# ─── LOGGING ──────────────────────────────────────────────────────────────────
def log_trade(action, symbol, strategy, price, profit=0.0, amount=0.0, extra=None):
    r = {
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "action": action,
        "symbol": symbol,
        "strategy": strategy,
        "price": price,
        "profit": round(profit, 4),
        "amount": amount,
        "virtual": VIRTUAL_MODE,
    }
    if extra:
        r.update(extra)
    try:
        logs = []
        if os.path.exists(TRADE_LOG_FILE):
            with open(TRADE_LOG_FILE) as f:
                logs = json.load(f)
        logs.append(r)
        with open(TRADE_LOG_FILE, "w") as f:
            json.dump(logs, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[LOG] error: {e}")

def update_ai_brain(outcome, strategy, rsi=50):
    try:
        brain = {"strategies": {}, "total": {"success": 0, "failed": 0}}
        if os.path.exists(AI_BRAIN_FILE):
            with open(AI_BRAIN_FILE) as f:
                brain = json.load(f)
        s = brain["strategies"].setdefault(strategy, {"success": 0, "failed": 0})
        if outcome == "SUCCESS":
            s["success"] += 1
            brain["total"]["success"] += 1
        else:
            s["failed"] += 1
            brain["total"]["failed"] += 1
        t = s["success"] + s["failed"]
        s["win_rate"] = round(s["success"] / t * 100, 1) if t else 0
        brain["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(AI_BRAIN_FILE, "w") as f:
            json.dump(brain, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[BRAIN] error: {e}")

# ─── SCALP STRATEGY ───────────────────────────────────────────────────────────
def scalp_scan(market_data):
    sp = _runtime["scalp_positions"]
    if len(sp) >= SCALP_MAX_POS:
        return
    btc_ok, _ = check_btc_health()
    if not btc_ok:
        return

    candidates = [
        s for s in MY_WHITELIST
        if s not in sp
        and not is_blacklisted(s)
        and s in market_data
        and float(market_data[s].get("quoteVolume", 0)) >= SCALP_MIN_VOL
    ]

    for symbol in candidates:
        if len(sp) >= SCALP_MAX_POS:
            break
        try:
            klines = get_klines(symbol, "1m", 25)
            if len(klines) < 22:
                continue
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]
            highs = [float(k[2]) for k in klines]

            rsi = calc_rsi(closes, 14)
            vol_spike = calc_volume_spike(volumes)
            peak = max(highs[-20:])
            cur = closes[-1]
            drop = pct(peak, cur)

            if (rsi <= SCALP_RSI or vol_spike >= SCALP_VOL_SPIKE) and drop <= -SCALP_DROP_PCT:
                sp[symbol] = {
                    "entry": cur, "peak": cur,
                    "type": "SCALP", "rsi": rsi,
                    "ts": datetime.now().isoformat()
                }
                log_trade("ENTRY", symbol, "SCALP", cur,
                          amount=SCALP_AMOUNT,
                          extra={"rsi": rsi, "drop": round(drop, 2)})
                mode = "🧪 VIRTUAL" if VIRTUAL_MODE else "💸 LIVE"
                send_telegram(
                    f"⚡ *SCALP ENTRY* ({mode})\n\n"
                    f"🪙 #{symbol.replace('USDT','')} @ `${fmt_price(cur)}`\n"
                    f"📉 Уналт: `{drop:.1f}%`\n"
                    f"📊 RSI: `{rsi}` | Vol: `{vol_spike:.1f}x`\n"
                    f"🎯 TP: `+{SCALP_TP}%` | SL: `-{SCALP_SL}%`"
                )
                _runtime["signal_count"] += 1
        except Exception as e:
            print(f"scalp_scan {symbol}: {e}")

def scalp_monitor():
    sp = _runtime["scalp_positions"]
    to_close = []
    for symbol, pos in list(sp.items()):
        try:
            price = get_current_price(symbol)
            if not price:
                continue
            entry = pos["entry"]
            peak = pos["peak"]
            profit = pct(entry, price)

            if price > peak:
                sp[symbol]["peak"] = price
                peak = price

            peak_profit = pct(entry, peak)

            if peak_profit >= SCALP_TP:
                if pct(peak, price) <= -0.15:
                    to_close.append((symbol, profit, "TP"))
                    continue
            if profit >= SCALP_TP * 1.5:
                to_close.append((symbol, profit, "TP"))
                continue
            if profit <= -SCALP_SL:
                to_close.append((symbol, profit, "SL"))
        except Exception as e:
            print(f"scalp_monitor {symbol}: {e}")

    for symbol, profit, reason in to_close:
        _close_position("scalp_positions", symbol, profit, reason, "SCALP", SCALP_AMOUNT, SCALP_SL)

# ─── ROUND NUMBER STRATEGY ────────────────────────────────────────────────────
def rn_scan(market_data):
    rp = _runtime["rn_positions"]
    sp = _runtime["scalp_positions"]
    if len(rp) >= RN_MAX_POS:
        return
    btc_ok, _ = check_btc_health()
    if not btc_ok:
        return

    candidates = [
        s for s in MY_WHITELIST
        if s not in rp
        and s not in sp
        and not is_blacklisted(s)
        and s in market_data
        and float(market_data[s].get("quoteVolume", 0)) >= RN_MIN_VOL
    ]

    for symbol in candidates:
        if len(rp) >= RN_MAX_POS:
            break
        try:
            klines = get_klines(symbol, "1m", 20)
            if len(klines) < 15:
                continue
            closes = [float(k[4]) for k in klines]
            volumes = [float(k[5]) for k in klines]

            cur = closes[-1]
            level, dist_pct = nearest_round_level(cur)
            vol_spike = calc_volume_spike(volumes)

            if dist_pct > RN_PROXIMITY * 100:
                continue
            if vol_spike < RN_VOL_MULT:
                continue
            if not (closes[-1] > closes[-2] > closes[-3]):
                continue
            lows = [float(k[3]) for k in klines]
            if not any(l < level for l in lows[-5:]):
                continue

            rp[symbol] = {
                "entry": cur, "peak": cur,
                "type": "RN", "level": level,
                "ts": datetime.now().isoformat()
            }
            log_trade("ENTRY", symbol, "ROUND_NUMBER", cur,
                      amount=RN_AMOUNT,
                      extra={"level": level, "dist_pct": round(dist_pct, 3)})
            mode = "🧪 VIRTUAL" if VIRTUAL_MODE else "💸 LIVE"
            send_telegram(
                f"🔵 *ROUND NUMBER ENTRY* ({mode})\n\n"
                f"🪙 #{symbol.replace('USDT','')} @ `${fmt_price(cur)}`\n"
                f"🎯 Round Level: `${fmt_price(level)}`\n"
                f"📏 Зай: `{dist_pct:.2f}%` | Vol: `{vol_spike:.1f}x`\n"
                f"🎯 TP: `+{RN_TP}%` | SL: `-{RN_SL}%`"
            )
            _runtime["signal_count"] += 1
        except Exception as e:
            print(f"rn_scan {symbol}: {e}")

def rn_monitor():
    rp = _runtime["rn_positions"]
    to_close = []
    for symbol, pos in list(rp.items()):
        try:
            price = get_current_price(symbol)
            if not price:
                continue
            entry = pos["entry"]
            peak = pos["peak"]
            profit = pct(entry, price)

            if price > peak:
                rp[symbol]["peak"] = price
                peak = price

            peak_profit = pct(entry, peak)

            if peak_profit >= RN_TP:
                if pct(peak, price) <= -0.2:
                    to_close.append((symbol, profit, "TP"))
                    continue
            if profit >= RN_TP:
                to_close.append((symbol, profit, "TP"))
                continue
            if profit <= -RN_SL:
                to_close.append((symbol, profit, "SL"))
        except Exception as e:
            print(f"rn_monitor {symbol}: {e}")

    for symbol, profit, reason in to_close:
        _close_position("rn_positions", symbol, profit, reason, "ROUND_NUMBER", RN_AMOUNT, RN_SL)

# ─── V-SHAPE STRATEGY ─────────────────────────────────────────────────────────
def vs_scan(market_data):
    vp = _runtime["vs_positions"]
    sp = _runtime["scalp_positions"]
    rp = _runtime["rn_positions"]
    if len(vp) >= VS_MAX_POS:
        return
    btc_ok, _ = check_btc_health()
    if not btc_ok:
        return

    candidates = [
        s for s in MY_WHITELIST
        if s not in vp
        and s not in sp
        and s not in rp
        and not is_blacklisted(s)
        and s in market_data
        and float(market_data[s].get("quoteVolume", 0)) >= VS_MIN_VOL
    ]

    for symbol in candidates:
        if len(vp) >= VS_MAX_POS:
            break
        try:
            klines = get_klines(symbol, "1m", VS_DROP_MINS + 10)
            if len(klines) < VS_DROP_MINS + 5:
                continue
            closes = [float(k[4]) for k in klines]
            lows = [float(k[3]) for k in klines]
            volumes = [float(k[5]) for k in klines]

            cur = closes[-1]
            bottom = min(lows[-VS_DROP_MINS:])
            start_price = closes[-(VS_DROP_MINS + 1)]
            drop = pct(start_price, bottom)
            recover = pct(bottom, cur)
            vol_spike = calc_volume_spike(volumes)

            if drop > -VS_DROP_PCT:
                continue
            if recover < VS_RECOVER_PCT:
                continue
            if vol_spike < 1.2:
                continue
            if not (closes[-1] > closes[-2]):
                continue

            vp[symbol] = {
                "entry": cur,
                "peak": cur,
                "bottom": bottom,
                "type": "VSHAPE",
                "ts": datetime.now().isoformat()
            }
            log_trade("ENTRY", symbol, "VSHAPE", cur,
                      amount=VS_AMOUNT,
                      extra={"drop": round(drop, 2), "recover": round(recover, 2)})
            mode = "🧪 VIRTUAL" if VIRTUAL_MODE else "💸 LIVE"
            send_telegram(
                f"📈 *V-SHAPE ENTRY* ({mode})\n\n"
                f"🪙 #{symbol.replace('USDT','')} @ `${fmt_price(cur)}`\n"
                f"📉 Уналт: `{drop:.1f}%` → 📈 Эргэлт: `+{recover:.1f}%`\n"
                f"🔻 Bottom: `${fmt_price(bottom)}` | Vol: `{vol_spike:.1f}x`\n"
                f"🎯 TP: `+{VS_TP}%` | SL: `-{VS_SL}%`"
            )
            _runtime["signal_count"] += 1
        except Exception as e:
            print(f"vs_scan {symbol}: {e}")

def vs_monitor():
    vp = _runtime["vs_positions"]
    to_close = []
    for symbol, pos in list(vp.items()):
        try:
            price = get_current_price(symbol)
            if not price:
                continue
            entry = pos["entry"]
            peak = pos["peak"]
            profit = pct(entry, price)

            if price > peak:
                vp[symbol]["peak"] = price
                peak = price

            peak_profit = pct(entry, peak)

            if peak_profit >= VS_TP:
                if pct(peak, price) <= -0.3:
                    to_close.append((symbol, profit, "TP"))
                    continue
            if profit >= VS_TP:
                to_close.append((symbol, profit, "TP"))
                continue
            if profit <= -VS_SL:
                to_close.append((symbol, profit, "SL"))
        except Exception as e:
            print(f"vs_monitor {symbol}: {e}")

    for symbol, profit, reason in to_close:
        _close_position("vs_positions", symbol, profit, reason, "VSHAPE", VS_AMOUNT, VS_SL)

# ─── GENERIC CLOSE ────────────────────────────────────────────────────────────
def _close_position(pool_key, symbol, profit, reason, strategy, amount, sl_threshold):
    pool = _runtime[pool_key]
    pos = pool.pop(symbol, {})
    if not pos:
        return
    usd = amount * profit / 100
    emoji = "✅" if profit > 0 else "❌"
    sign = "+" if profit >= 0 else ""
    labels = {"SCALP": "⚡ SCALP", "ROUND_NUMBER": "🔵 ROUND NUMBER", "VSHAPE": "📈 V-SHAPE"}
    label = labels.get(strategy, strategy)

    update_ai_brain("SUCCESS" if profit > 0 else "FAILED", strategy)
    log_trade(reason, symbol, strategy, get_current_price(symbol),
              profit=profit, amount=amount)
    record_loss(usd)

    send_telegram(
        f"{emoji} *{label} {reason}*\n\n"
        f"🪙 #{symbol.replace('USDT','')} хаагдлаа\n"
        f"💰 P&L: `{sign}{profit:.2f}%` (`{sign}${usd:.3f}`)"
    )

# ─── TELEGRAM ─────────────────────────────────────────────────────────────────
_tg_offset = 0

def get_telegram_updates():
    global _tg_offset
    if not TOKEN:
        return []
    try:
        r = requests.get(
            f"https://api.telegram.org/bot{TOKEN}/getUpdates",
            params={"offset": _tg_offset, "timeout": 5},
            timeout=10
        )
        updates = r.json().get("result", [])
        if updates:
            _tg_offset = updates[-1]["update_id"] + 1
        return updates
    except Exception:
        return []

def handle_command(text, chat_id=None):
    if not chat_id:
        chat_id = CHAT_ID
    text = text.strip()

    if text == "/status":
        sp = _runtime["scalp_positions"]
        rp = _runtime["rn_positions"]
        vp = _runtime["vs_positions"]
        tot = len(sp) + len(rp) + len(vp)
        pos_lines = []
        for sym, pos in sp.items():
            pos_lines.append(f" ⚡ SCALP #{sym.replace('USDT','')} @ ${fmt_price(pos['entry'])}")
        for sym, pos in rp.items():
            pos_lines.append(f" 🔵 RN #{sym.replace('USDT','')} @ ${fmt_price(pos['entry'])}")
        for sym, pos in vp.items():
            pos_lines.append(f" 📈 V-SHAPE #{sym.replace('USDT','')} @ ${fmt_price(pos['entry'])}")

        up = _runtime["start_time"]
        uptime = str(datetime.now() - up).split('.')[0] if up else "N/A"
        mode = "🧪 VIRTUAL" if VIRTUAL_MODE else "💸 LIVE"
        pos_text = '\n'.join(pos_lines) if pos_lines else "Хоосон"

        send_telegram(
            f"🤖 *Ботын статус* ({mode})\n"
            f"⏱ Uptime: `{uptime}`\n"
            f"📊 Скан: `{_runtime['scan_count']}` | Сигнал: `{_runtime['signal_count']}`\n"
            f"📌 Позиц ({tot}/7):\n{pos_text}",
            chat_id
        )

    elif text == "/help":
        send_telegram(
            f"📋 *Available Commands:*\n\n"
            f"`/status` - Ботын статус\n"
            f"`/help` - Энэ сообщение\n"
            f"`/start` - Ботыг асаах\n"
            f"`/stop` - Ботыг унтраах\n"
            f"`/win_rate` - Win rate статистик\n"
            f"`/blacklist` - Blacklist харах\n"
            f"`/add_blacklist SYMBOL`\n"
            f"`/remove_blacklist SYMBOL`",
            chat_id
        )

    elif text == "/start":
        _runtime["start_time"] = datetime.now()
        send_telegram("✅ Бот асагдлаа!", chat_id)

    elif text == "/stop":
        send_telegram("🛑 Бот унтарч байна...", chat_id)

    elif text.startswith("/add_blacklist "):
        symbol = text.replace("/add_blacklist ", "").upper().strip() + "USDT"
        bl = load_blacklist()
        if symbol not in bl:
            bl.append(symbol)
            save_blacklist(bl)
            send_telegram(f"Blacklist нэмэгдлээ: {symbol}", chat_id)
        else:
            send_telegram(f"Аль хэдийн байна: {symbol}", chat_id)

    elif text.startswith("/remove_blacklist "):
        symbol = text.replace("/remove_blacklist ", "").upper().strip() + "USDT"
        bl = load_blacklist()
        if symbol in bl:
            bl.remove(symbol)
            save_blacklist(bl)
            send_telegram(f"Хасагдлаа: {symbol}", chat_id)
        else:
            send_telegram(f"Байхгүй: {symbol}", chat_id)

    elif text == "/blacklist":
        bl = load_blacklist()
        if not bl:
            send_telegram("Blacklist хоосон", chat_id)
            return
        msg = "Blacklisted:\n" + "\n".join(bl)
        send_telegram(msg, chat_id)

    elif text == "/win_rate":
        try:
            trades = []
            if os.path.exists(TRADE_LOG_FILE):
                with open(TRADE_LOG_FILE) as f:
                    trades = json.load(f)
            trades_closed = [t for t in trades if t.get("action") != "ENTRY"]
            if not trades_closed:
                send_telegram("Хаагдсан trade байхгүй байна", chat_id)
                return
            total = len(trades_closed)  # ФИКС: өмнө нь тодорхойлогдоогүй байсан
            wins = len([t for t in trades_closed if t.get("profit", 0) > 0])
            losses = total - wins
            wr = wins / total * 100
            tp = sum([t.get("profit", 0) for t in trades_closed])
            send_telegram(
                f"Win Rate: {wr:.1f}%\nTotal: {total} | Win: {wins} | Loss: {losses}\nTotal PnL: {tp:.2f}%",
                chat_id
            )
        except Exception as e:
            send_telegram(f"Error: {e}", chat_id)

# ─── MAIN LOOP ─────────────────────────────────────────────────────────────────
def check_daily_loss():
    today = datetime.now().strftime("%Y-%m-%d")
    if _runtime["last_reset_date"] != today:
        _runtime["daily_loss"] = 0.0
        _runtime["last_reset_date"] = today
    return _runtime["daily_loss"] <= DAILY_LOSS_LIMIT

def record_loss(amount):
    if amount < 0:
        _runtime["daily_loss"] += abs(amount)
        if _runtime["daily_loss"] > DAILY_LOSS_LIMIT:
            send_telegram("🛑 Өдрийн алдагдлын хязгаар хүрлээ! Bot түр зогссон.")

def scan_loop():
    while True:
        try:
            if check_daily_loss():
                market_data = get_market_data()
                if market_data:
                    _runtime["scan_count"] += 1
                    scalp_scan(market_data)
                    rn_scan(market_data)
                    vs_scan(market_data)
            time.sleep(SCALP_INTERVAL)
        except Exception as e:
            print(f"[SCAN] Error: {e}")
            time.sleep(5)

def monitor_loop():
    while True:
        try:
            scalp_monitor()
            rn_monitor()
            vs_monitor()
            time.sleep(5)
        except Exception as e:
            print(f"[MONITOR] Error: {e}")
            time.sleep(5)

def telegram_loop():
    while True:
        try:
            updates = get_telegram_updates()
            for upd in updates:
                msg = upd.get("message", {})
                text = msg.get("text", "").strip()
                chat = msg.get("chat", {}).get("id")
                if text and chat:
                    handle_command(text, chat)
            time.sleep(1)
        except Exception as e:
            print(f"[TG] Error: {e}")
            time.sleep(5)

# ─── HEALTH SERVER (Render Web Service-д шаардлагатай) ────────────────────────

app = Flask(__name__)

@app.route("/")
@app.route("/healthz")
def healthz():
    return {
        "status": "ok",
        "mode": "VIRTUAL" if VIRTUAL_MODE else "LIVE",
        "scan_count": _runtime["scan_count"],
        "signal_count": _runtime["signal_count"],
        "positions": len(_runtime["scalp_positions"]) + len(_runtime["rn_positions"]) + len(_runtime["vs_positions"]),
    }

def start_background_threads():
    threads = [
        threading.Thread(target=scan_loop, daemon=True),
        threading.Thread(target=monitor_loop, daemon=True),
        threading.Thread(target=telegram_loop, daemon=True),
    ]
    for t in threads:
        t.start()

# Threads-ийг модуль ачаалагдах үед нэг л удаа асаана (gunicorn/Flask reload-той ч ажиллана)
_started = False
_start_lock = threading.Lock()

def ensure_started():
    global _started
    with _start_lock:
        if not _started:
            if not TOKEN or not CHAT_ID:
                print("⚠️ ОШИБКА: TG_TOKEN болон TG_CHAT_ID environment variables тохируулна уу!")
            else:
                _runtime["start_time"] = datetime.now()
                start_background_threads()
                send_telegram(f"🟢 Trading Bot v3 асагдлаа! Mode: {'VIRTUAL' if VIRTUAL_MODE else 'LIVE'}")
            _started = True

ensure_started()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)