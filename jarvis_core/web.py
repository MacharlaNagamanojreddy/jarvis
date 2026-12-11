"""Safe, free web access for the research agent: search and fetch public pages only."""

from __future__ import annotations

import html
import ipaddress
import json
import re
import socket
from concurrent.futures import ThreadPoolExecutor, as_completed
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from .config import Config

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) "
      "Version/17.0 Safari/605.1.15")


class WebError(Exception):
    """A failure whose message is safe to speak aloud."""


def check_public_url(url: str, allow_private: bool = False) -> str:
    """Reject anything that is not a public http(s) address (blocks SSRF to your LAN/localhost)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise WebError("I only fetch http and https pages.")
    if allow_private:
        return url
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise WebError("I couldn't look up that website.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise WebError("I won't open addresses on your own network.")
    return url


class _Redirects(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_public_url(newurl, self.allow_private)  # every hop is re-checked
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form", "iframe"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.depth += 1
        elif tag == "title":
            self._in_title = True

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.depth:
            self.depth -= 1
        elif tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self.depth and data.strip():
            self.parts.append(data.strip())


def html_to_text(raw: str) -> tuple[str, str]:
    p = _TextExtractor()
    try:
        p.feed(raw)
    except Exception:  # noqa: BLE001  (malformed HTML)
        pass
    return re.sub(r"\s+", " ", " ".join(p.parts)).strip(), re.sub(r"\s+", " ", p.title).strip()


def _open(url: str, cfg: Config, accept: str = "text/html,text/plain", data: bytes | None = None):
    check_public_url(url, cfg.web_allow_private)
    opener = urllib.request.build_opener(_Redirects(cfg.web_allow_private))
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, "Accept": accept, "Accept-Language": "en-US,en;q=0.9"})
    try:
        return opener.open(req, timeout=cfg.web_timeout_s)
    except WebError:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise WebError(f"I couldn't reach {urllib.parse.urlparse(url).hostname}.") from error


def fetch_text(url: str, cfg: Config) -> tuple[str, str]:
    """Return (title, readable text) for a public page. Size and type are capped."""
    with _open(url, cfg) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if not any(t in ctype for t in ("text/html", "text/plain", "xhtml")):
            raise WebError("That isn't a readable web page.")
        raw = resp.read(cfg.web_max_bytes).decode(resp.headers.get_content_charset() or "utf-8", "ignore")
    if "html" in ctype:
        text, title = html_to_text(raw)
        return title, text
    return "", re.sub(r"\s+", " ", raw).strip()


def _clean(s: str) -> str:
    return html.unescape(re.sub(r"<.*?>", "", s, flags=re.S)).strip()


def _unwrap(href: str) -> str:
    """Search engines wrap result links in redirects; return the real address."""
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        href = urllib.parse.unquote(href.split("uddg=")[1].split("&")[0])
    elif "bing.com/ck/a" in href:
        u = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("u", [""])[0]
        if u.startswith("a1"):
            import base64
            try:
                href = base64.urlsafe_b64decode(u[2:] + "=" * (-len(u[2:]) % 4)).decode()
            except Exception:  # noqa: BLE001
                pass
    return href


def parse_ddg_html(page: str, n: int) -> list[dict]:
    links = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', page, re.S)
    out = []
    for i, (href, title) in enumerate(links):
        href = _unwrap(href)
        if href.startswith("http"):
            out.append({"title": _clean(title), "url": href, "snippet": _clean(snippets[i]) if i < len(snippets) else ""})
        if len(out) >= n:
            break
    return out


def parse_ddg_lite(page: str, n: int) -> list[dict]:
    links = re.findall(r"<a[^>]+href=[\"']([^\"']+)[\"'][^>]*class=[\"']result-link[\"'][^>]*>(.*?)</a>", page, re.S)
    if not links:
        links = re.findall(r"<a[^>]+class=[\"']result-link[\"'][^>]+href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", page, re.S)
    snippets = re.findall(r"class=[\"']result-snippet[\"'][^>]*>(.*?)</td>", page, re.S)
    out = []
    for i, (href, title) in enumerate(links):
        href = _unwrap(href)
        if href.startswith("http"):
            out.append({"title": _clean(title), "url": href, "snippet": _clean(snippets[i]) if i < len(snippets) else ""})
        if len(out) >= n:
            break
    return out


def parse_bing(page: str, n: int) -> list[dict]:
    out = []
    for block in re.findall(r'<li class="b_algo".*?</li>', page, re.S):
        m = re.search(r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        href = _unwrap(m.group(1))
        sn = re.search(r'<p[^>]*>(.*?)</p>', block, re.S)
        if href.startswith("http"):
            out.append({"title": _clean(m.group(2)), "url": href, "snippet": _clean(sn.group(1)) if sn else ""})
        if len(out) >= n:
            break
    return out


def _brave(query: str, cfg: Config, n: int) -> list[dict]:
    if not cfg.brave_api_key:
        raise WebError("no Brave key")
    url = "https://api.search.brave.com/res/v1/web/search?count=%d&q=%s" % (min(n, 20), urllib.parse.quote_plus(query))
    check_public_url(url, cfg.web_allow_private)
    req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": cfg.brave_api_key,
                                               "User-Agent": UA})
    try:
        with urllib.request.build_opener(_Redirects(cfg.web_allow_private)).open(req, timeout=cfg.web_timeout_s) as resp:
            data = json.loads(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        raise WebError(f"Brave search returned {e.code}") from None
    return [{"title": _clean(r.get("title", "")), "url": r["url"], "snippet": _clean(r.get("description", ""))}
            for r in (data.get("web") or {}).get("results", []) if r.get("url", "").startswith("http")][:n]


def _tavily(query: str, cfg: Config, n: int) -> list[dict]:
    if not cfg.tavily_api_key:
        raise WebError("no Tavily key")
    body = json.dumps({"query": query, "max_results": min(n, 10), "search_depth": "basic"}).encode()
    req = urllib.request.Request("https://api.tavily.com/search", data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {cfg.tavily_api_key}", "User-Agent": UA})
    check_public_url(req.full_url, cfg.web_allow_private)
    try:
        with urllib.request.build_opener(_Redirects(cfg.web_allow_private)).open(req, timeout=cfg.web_timeout_s) as resp:
            data = json.loads(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"))
    except urllib.error.HTTPError as e:
        raise WebError(f"Tavily returned {e.code}") from None
    return [{"title": _clean(r.get("title", "")), "url": r["url"], "snippet": _clean(r.get("content", ""))}
            for r in data.get("results", []) if r.get("url", "").startswith("http")][:n]


def _ddg(query: str, cfg: Config, n: int) -> list[dict]:
    body = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode()
    with _open("https://html.duckduckgo.com/html/", cfg, data=body) as resp:
        return parse_ddg_html(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"), n)


def _ddg_lite(query: str, cfg: Config, n: int) -> list[dict]:
    body = urllib.parse.urlencode({"q": query}).encode()
    with _open("https://lite.duckduckgo.com/lite/", cfg, data=body) as resp:
        return parse_ddg_lite(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"), n)


def _bing(query: str, cfg: Config, n: int) -> list[dict]:
    url = "https://www.bing.com/search?setlang=en-US&q=" + urllib.parse.quote_plus(query)
    with _open(url, cfg) as resp:
        return parse_bing(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"), n)


def _wikipedia(query: str, cfg: Config, n: int) -> list[dict]:
    url = ("https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit="
           f"{n}&srsearch=" + urllib.parse.quote_plus(query))
    with _open(url, cfg, accept="application/json") as resp:
        data = json.loads(resp.read(cfg.web_max_bytes).decode("utf-8", "ignore"))
    out = []
    for item in data.get("query", {}).get("search", []):
        title = item["title"]
        out.append({
            "title": title,
            "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
            "snippet": html.unescape(re.sub(r"<.*?>", "", item.get("snippet", ""))),
        })
    return out


def host_of(url: str) -> str:
    return (urllib.parse.urlparse(url).hostname or "").removeprefix("www.")


def search_web(query: str, cfg: Config, n: int = 6, diagnostics: list | None = None) -> list[dict]:
    """Free search with no key: DuckDuckGo, then DuckDuckGo Lite, then Bing; Wikipedia only as a last resort.
    One result per website. `diagnostics` (if given) collects what each provider did."""
    providers = (("brave", _brave), ("tavily", _tavily), ("duckduckgo", _ddg),
                 ("duckduckgo-lite", _ddg_lite), ("bing", _bing))
    results: list[dict] = []
    # Search providers in parallel to avoid paying the full timeout for each blocked scraper.
    pool = ThreadPoolExecutor(max_workers=len(providers))
    futures = {pool.submit(provider, query, cfg, n + 4): name for name, provider in providers}
    try:
        for future in as_completed(futures):
            name = futures[future]
            try:
                found = future.result()
                if diagnostics is not None:
                    diagnostics.append(f"{name}: {len(found)} results")
                results += found
            except Exception as error:  # noqa: BLE001  (blocked, offline, markup changed)
                if diagnostics is not None and not str(error).startswith("no "):
                    diagnostics.append(f"{name}: failed ({str(error)[:60]})")
            if len({host_of(r['url']) for r in results}) >= n:
                break
    finally:
        for pending in futures:
            if not pending.done():
                pending.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
    if len({host_of(r["url"]) for r in results}) < 2:  # nothing better: encyclopedia pages
        try:
            wiki = _wikipedia(query, cfg, 2)
            if diagnostics is not None:
                diagnostics.append(f"wikipedia: {len(wiki)} results")
            results += wiki
        except Exception as error:  # noqa: BLE001
            if diagnostics is not None:
                diagnostics.append(f"wikipedia: failed ({str(error)[:60]})")
    seen, unique = set(), []
    for r in results:
        host = host_of(r["url"])
        if host and host not in seen:
            seen.add(host)
            unique.append(r)
    return unique[:n]
