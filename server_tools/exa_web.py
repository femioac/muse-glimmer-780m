from html.parser import HTMLParser
import ipaddress
import json
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request


EXA_SEARCH_URL = "https://api.exa.ai/search"
EXA_CONTENTS_URL = "https://api.exa.ai/contents"
USER_AGENT = "shifter-780m/1.0"
MAX_FETCH_BYTES = 2 * 1024 * 1024


def _is_public_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("url is missing hostname")
    low = host.lower().rstrip(".")
    if low == "localhost" or low.endswith((".local", ".internal", ".localhost")):
        raise ValueError(f"blocked host: {host}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"DNS lookup failed for {host}: {e}") from e
    if not infos:
        raise ValueError(f"no addresses resolved for {host}")
    for info in infos:
        ip_str = info[4][0]
        if not _is_public_ip(ip_str):
            raise ValueError(f"blocked non-public address for {host}: {ip_str}")
    return parsed.geturl()


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title.append(data)
        self.parts.append(data)


def _html_to_text(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html)
    title = " ".join("".join(parser.title).split())
    raw = "".join(parser.parts)
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(l for l in lines if l)).strip()
    return title, text


def _exa_post(url: str, api_key: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "x-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Exa API HTTP {e.code}: {body}") from e


def _web_search(args: dict, ctx) -> str:
    api_key = (ctx.env.get("EXA_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("EXA_API_KEY is not set")
    query = (args.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    num_results = max(1, min(10, int(args.get("num_results", 5))))
    payload = {
        "query": query,
        "numResults": num_results,
        "contents": {
            "highlights": {"numSentences": 4, "highlightsPerUrl": 3},
            "text": {"maxCharacters": 1500},
        },
    }
    if args.get("category"):
        payload["category"] = str(args["category"])
    if isinstance(args.get("include_domains"), list) and args["include_domains"]:
        payload["includeDomains"] = [str(d) for d in args["include_domains"]]
    if isinstance(args.get("exclude_domains"), list) and args["exclude_domains"]:
        payload["excludeDomains"] = [str(d) for d in args["exclude_domains"]]
    data = _exa_post(EXA_SEARCH_URL, api_key, payload, timeout=min(ctx.timeout, 25.0))
    results = data.get("results") or []
    if not results:
        return f"No results found for: {query}"
    blocks = []
    for i, r in enumerate(results, 1):
        title = (r.get("title") or "").strip() or "(untitled)"
        url = (r.get("url") or "").strip()
        pub = (r.get("publishedDate") or "").strip()
        highlights = r.get("highlights") or []
        snippet = "\n".join(h.strip() for h in highlights if isinstance(h, str) and h.strip())
        if not snippet:
            snippet = (r.get("text") or "").strip()[:1200]
        header = f"{i}. {title}" + (f" ({pub[:10]})" if pub else "")
        blocks.append(f"{header}\nURL: {url}\n{snippet}".strip())
    return "\n\n".join(blocks)


def _direct_fetch(url: str, max_chars: int, timeout: float) -> str:
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        raw = resp.read(MAX_FETCH_BYTES)
    text_raw = raw.decode("utf-8", errors="replace")
    if "html" in ctype or "<html" in text_raw[:512].lower():
        title, text = _html_to_text(text_raw)
        header = f"Title: {title}\nURL: {url}\n\n" if title else f"URL: {url}\n\n"
        return header + text[:max_chars]
    return f"URL: {url}\n\n" + text_raw[:max_chars]


def _web_fetch(args: dict, ctx) -> str:
    url = _validate_public_url(args.get("url") or "")
    max_chars = max(500, min(30000, int(args.get("max_chars", 12000))))
    api_key = (ctx.env.get("EXA_API_KEY") or "").strip()
    if api_key:
        try:
            data = _exa_post(
                EXA_CONTENTS_URL,
                api_key,
                {"urls": [url], "text": {"maxCharacters": max_chars}},
                timeout=min(ctx.timeout, 25.0),
            )
            results = data.get("results") or []
            if results and (results[0].get("text") or "").strip():
                r = results[0]
                title = (r.get("title") or "").strip()
                header = f"Title: {title}\nURL: {url}\n\n" if title else f"URL: {url}\n\n"
                return header + r["text"].strip()[:max_chars]
        except Exception:
            pass
    return _direct_fetch(url, max_chars=max_chars, timeout=min(ctx.timeout, 20.0))


def register(ctx):
    tools = []
    if (ctx.env.get("EXA_API_KEY") or "").strip():
        tools.append({
            "name": "web_search",
            "description": "Search the web using Exa and return relevant pages with URLs and excerpts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "num_results": {"type": "integer", "description": "Number of results (1-10, default 5)"},
                    "category": {"type": "string", "description": "Optional Exa category (e.g. news, github, research paper)"},
                    "include_domains": {"type": "array", "items": {"type": "string"}},
                    "exclude_domains": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
            "handler": _web_search,
            "timeout": 30.0,
            "max_output_chars": 16000,
        })
    else:
        sys.stderr.write("server_tools/exa_web.py: EXA_API_KEY not set; skipping web_search (web_fetch uses direct HTTP)\n")

    tools.append({
        "name": "web_fetch",
        "description": "Fetch and extract readable text content from a public HTTP/HTTPS web page URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL to fetch"},
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 12000)"},
            },
            "required": ["url"],
        },
        "handler": _web_fetch,
        "timeout": 30.0,
        "max_output_chars": 32000,
    })
    return tools
