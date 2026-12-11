"""Price questions: build a good search query and pull real prices out of search snippets and pages.

Nothing here asks a language model for a number. A price is only reported if it was found, as text,
on a page, and the page's website is named with it."""

from __future__ import annotations

import math
import re

CURRENCY = r"(?:₹|Rs\.?|INR|\$|US\$|USD|€|EUR|£|GBP)"
PRICE_RE = re.compile(rf"({CURRENCY})\s?(\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d+)?|\d{{2,7}}(?:\.\d+)?)(?!\d)", re.I)
PRICE_Q = re.compile(r"\b(prices?|pricing|cost|costs|how much|worth|rupees?|inr|dollars?|usd|₹)\b|\bhow much\b", re.I)
STOP = set("""what whats what's is are the a an of in on at for to me tell please check let know and web online internet
price prices pricing cost costs how much does do it its it's current latest new now today market indian india american
rupee rupees dollar dollars inr usd us uk can you could would find search look up give show about this that with from""".split())
SYMBOL = {"₹": "INR", "RS": "INR", "RS.": "INR", "INR": "INR", "$": "USD", "US$": "USD", "USD": "USD",
          "€": "EUR", "EUR": "EUR", "£": "GBP", "GBP": "GBP"}


def wants_currency(topic: str) -> str | None:
    t = topic.lower()
    if re.search(r"\b(india|indian|rupees?|inr)\b|₹", t):
        return "INR"
    if re.search(r"\b(american|usa|us market|dollars?|usd)\b|\$", t):
        return "USD"
    return None


def product_tokens(topic: str) -> list[str]:
    norm = re.sub(r"\b([a-z])\s(\d{1,3})\b", r"\1\2", topic.lower())  # "s 26" -> "s26"
    words = re.findall(r"[a-z0-9]+", norm)
    return list(dict.fromkeys(w for w in words if w not in STOP and (len(w) > 1)))


def build_query(topic: str) -> str:
    """'what is the price of samsung s 26 in indian market' -> 'samsung s26 price India'."""
    base = " ".join(product_tokens(topic))
    region = {"INR": " India", "USD": " USA"}.get(wants_currency(topic) or "", "")
    return f"{base} price{region}".strip()


NOT_A_PRICE = re.compile(
    r"\b(hike|hiked|increase|increased|off|cashback|cash back|discount|emi|/mo|per month|a month|monthly|save|saving|savings|"
    r"bank offer|exchange|bonus|upto|up to|coupon|reduced|cut|drop|dropped|cheaper|less|instant|starting emi|down payment|deposit)\b", re.I)


def drop_outliers(values: list[float]) -> set[float]:
    """Values far below the others are usually discounts or EMIs; return the ones to keep."""
    if len(values) < 2:
        return set(values)
    srt = sorted(values)
    med = srt[len(srt) // 2]
    return {v for v in values if v >= 0.45 * med}


def _norm_cur(sym: str) -> str:
    return SYMBOL.get(sym.upper().rstrip("."), SYMBOL.get(sym.upper(), sym))


def extract_prices(text: str, tokens: list[str], currency: str | None) -> list[dict]:
    """Prices that sit near the product name. Returns [{'price','currency','value','context'}]."""
    low = text.lower().replace(" ", "")
    out = []
    prev_end = 0
    need = max(1, math.ceil(0.6 * len(tokens))) if tokens else 0
    for m in PRICE_RE.finditer(text):
        cur = _norm_cur(m.group(1))
        if currency and cur != currency:
            continue
        value = float(m.group(2).replace(",", ""))
        if value < 100 and cur == "INR" or value < 20:
            continue  # shipping fees, EMI crumbs, "$5"
        a, b = max(0, m.start() - 220, prev_end), min(len(text), m.end() + 120)
        near_start = max(0, m.start() - 45, prev_end)
        prev_end = m.end()
        ctx = text[a:b]
        near = text[near_start:min(len(text), m.end() + 35)]
        if NOT_A_PRICE.search(near):
            continue
        cl = ctx.lower().replace(" ", "")
        if tokens and sum(1 for t in tokens if t in cl) < need:
            continue
        shown = f"{m.group(1).strip()}{m.group(2)}" if m.group(1) in ("₹", "$", "€", "£") else f"{m.group(1)} {m.group(2)}"
        out.append({"price": shown, "currency": cur, "value": value, "context": re.sub(r"\s+", " ", ctx).strip()})
    # one entry per distinct value
    keep = drop_outliers([p["value"] for p in out])
    seen, uniq = set(), []
    for p in out:
        if p["value"] in keep and p["value"] not in seen:
            seen.add(p["value"])
            uniq.append(p)
    return uniq[:5]
