import base64
import urllib.parse

import pytest

from conftest import make_router
from jarvis_core import prices, web

DDG = '''<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.91mobiles.com%2Fsamsung-galaxy-s26-price-in-india&rut=x">Samsung Galaxy S26 Price in India</a>
<a class="result__snippet" href="x">Samsung Galaxy S26 price in India starts at <b>₹79,999</b> for 256GB.</a></div>
<div class="result"><a class="result__a" href="https://www.gsmarena.com/samsung_galaxy_s26-1.php">Samsung Galaxy S26 - GSMArena</a>
<a class="result__snippet" href="x">Specs and price. About 899 EUR.</a></div>'''

def _bing_link(url):
    return "https://www.bing.com/ck/a?!&&p=x&u=a1" + base64.urlsafe_b64encode(url.encode()).decode().rstrip("=") + "&ntb=1"

BING = f'''<li class="b_algo"><h2><a href="{_bing_link("https://www.samsung.com/in/smartphones/galaxy-s26/")}">Galaxy S26 | Samsung India</a></h2>
<div class="b_caption"><p>Buy Galaxy S26 from Rs. 74,999 with offers.</p></div></li>'''

LITE = '''<a rel="nofollow" href="https://www.flipkart.com/samsung-s26" class='result-link'>Samsung S26 - Flipkart</a>
<td class='result-snippet'>Samsung S26 5G ₹ 71,499 on Flipkart</td>'''


def test_parsers_unwrap_redirects():
    d = web.parse_ddg_html(DDG, 5)
    assert d[0]["url"] == "https://www.91mobiles.com/samsung-galaxy-s26-price-in-india" and "₹79,999" in d[0]["snippet"]
    assert web.parse_bing(BING, 5)[0]["url"] == "https://www.samsung.com/in/smartphones/galaxy-s26/"
    assert web.parse_ddg_lite(LITE, 5)[0]["url"] == "https://www.flipkart.com/samsung-s26"


def test_query_builder_and_currency():
    assert prices.build_query("What is the price of Samsung S 26 in Indian market?") == "samsung s26 price India"
    assert prices.wants_currency("price of s26 in rupees") == "INR" and prices.wants_currency("iphone price in dollars") == "USD"
    assert prices.wants_currency("price of iphone") is None


def test_extract_prices_requires_product_nearby_and_ignores_noise():
    toks = ["samsung", "s26"]
    txt = "Free shipping $5. Samsung Galaxy S26 price: ₹79,999. Sponsored: Pixel 10 at ₹55,000."
    got = prices.extract_prices(txt, toks, "INR")
    assert [g["price"] for g in got] == ["₹79,999"]
    assert prices.extract_prices("Samsung S26 $899", toks, "INR") == []
    assert prices.extract_prices("Rs. 74,999 Samsung S26", toks, "INR")[0]["value"] == 74999


def fake_search(results):
    return lambda q: results


def test_price_answer_names_each_website_and_dedupes(cfg):
    results = [
        {"title": "Samsung Galaxy S26 Price in India", "url": "https://www.91mobiles.com/a", "snippet": "Samsung Galaxy S26 price starts ₹79,999"},
        {"title": "dup", "url": "https://91mobiles.com/b", "snippet": "Samsung S26 ₹81,000"},
        {"title": "Samsung S26", "url": "https://www.samsung.com/in/s26", "snippet": "Galaxy S26 from Rs. 74,999"},
        {"title": "Wiki", "url": "https://en.wikipedia.org/wiki/S26", "snippet": "no price here"},
    ]
    router, client, *_ = make_router(cfg, [], web_search=fake_search(results), web_fetch=lambda u: ("", "nothing"))
    r = router.handle("what is the price of samsung s26 in indian market")
    final = r.then()
    assert "₹79,999 on 91mobiles.com" in final.text and "74,999 on samsung.com" in final.text
    assert final.text.count("91mobiles.com") == 1 and "differ" in final.text
    assert not final.llm_task and not client.calls  # no model involved in the number


def test_price_page_fetch_used_when_snippet_has_no_price(cfg):
    results = [{"title": "Samsung S26", "url": "https://shop.example/s26", "snippet": "Great phone"}]
    router, *_ = make_router(cfg, [], web_search=fake_search(results),
                             web_fetch=lambda u: ("", "Samsung S26 now only ₹68,490 incl. offers"))
    final = router.handle("price of samsung s26 in india").then()
    assert "₹68,490 on shop.example" in final.text


def test_price_not_found_is_plain_and_names_sites_without_guessing(cfg):
    results = [{"title": "Samsung S26 rumours", "url": "https://www.gsmarena.com/x", "snippet": "leaks"},
               {"title": "Wiki", "url": "https://en.wikipedia.org/wiki/y", "snippet": "history"}]
    router, client, *_ = make_router(cfg, [], web_search=fake_search(results), web_fetch=lambda u: ("", "no numbers"))
    final = router.handle("price of samsung s26").then()
    assert "none of them showed a price" in final.text and "gsmarena.com" in final.text and "won't guess" in final.text
    assert not client.calls


def test_price_search_returns_nothing(cfg):
    router, *_ = make_router(cfg, [], web_search=fake_search([]))
    assert "web search returned nothing" in router.handle("price of samsung s26").then().text


@pytest.mark.parametrize("fragment", ["in the web", "search online", "in Indian market", "check again"])
def test_fragments_continue_the_previous_question(cfg, fragment):
    router, client, *_ = make_router(cfg, [], web_search=fake_search([]))
    router.handle("what is price of samsung s26")
    r = router.handle(fragment)
    assert r is not None and r.then is not None and not client.calls


def test_search_providers_fall_through_and_report(cfg, monkeypatch):
    cfg.web_allow_private = True
    def boom(q, c, n): raise web.WebError("blocked")
    monkeypatch.setattr(web, "_ddg", boom)
    monkeypatch.setattr(web, "_ddg_lite", lambda q, c, n: [])
    monkeypatch.setattr(web, "_bing", lambda q, c, n: web.parse_bing(BING, n))
    monkeypatch.setattr(web, "_wikipedia", lambda q, c, n: [{"title": "w", "url": "https://en.wikipedia.org/w", "snippet": ""}])
    diag = []
    res = web.search_web("x", cfg, 5, diagnostics=diag)
    assert res[0]["url"].startswith("https://www.samsung.com") and any("duckduckgo: failed" in d for d in diag)


def test_keyed_providers_skipped_without_keys_and_key_never_in_diagnostics(cfg, monkeypatch):
    cfg.brave_api_key = "BRAVE-SECRET-KEY"
    seen = {}
    def fake_open(self, req, timeout=None):
        seen["token"] = req.headers.get("X-subscription-token")
        raise web.urllib.error.HTTPError(req.full_url, 401, "no", {}, None)
    monkeypatch.setattr(web.urllib.request.OpenerDirector, "open", fake_open)
    monkeypatch.setattr(web, "check_public_url", lambda u, p=False: u)
    for name in ("_ddg", "_ddg_lite", "_bing", "_wikipedia"):
        monkeypatch.setattr(web, name, lambda q, c, n: [])
    diag = []
    web.search_web("x", cfg, 3, diagnostics=diag)
    assert seen["token"] == "BRAVE-SECRET-KEY" and "BRAVE-SECRET-KEY" not in " ".join(diag) and "brave: failed" in " ".join(diag)
    assert "BRAVE-SECRET-KEY" not in repr(cfg)


def test_new_product_question_is_not_a_follow_up(cfg):
    calls = []
    router, *_ = make_router(cfg, [], web_search=lambda q: calls.append(q) or [])
    router.handle("what is the price of samsung s26 in indian market").then()
    router.handle("price of iphone 16 in india").then()
    assert calls[-1] == "iphone 16 price India"
    router.handle("in the web").then()
    assert calls[-1].startswith("iphone 16")


def test_hikes_cashback_and_emi_are_not_prices():
    toks = ["samsung", "s26"]
    txt = ("Samsung S26 price hiked by Rs 25,000 in India. Samsung S26 gets ₹4,000 instant cashback. "
           "Samsung S26 EMI ₹3,999/mo. Samsung S26 now sells for ₹87,999 on Flipkart.")
    assert [p["price"] for p in prices.extract_prices(txt, toks, "INR")] == ["₹87,999"]


def test_cross_site_outliers_dropped(cfg):
    results = [{"title": "Samsung S26", "url": "https://a.example/1", "snippet": "Samsung S26 ₹87,999"},
               {"title": "Samsung S26", "url": "https://b.example/1", "snippet": "Samsung S26 ₹86,500"},
               {"title": "Samsung S26", "url": "https://c.example/1", "snippet": "Samsung S26 ₹4,000.00"}]
    router, *_ = make_router(cfg, [], web_search=lambda q: results, web_fetch=lambda u: ("", ""))
    text = router.handle("price of samsung s26 in india").then().text
    assert "4,000" not in text and "87,999" in text and "86,500" in text
