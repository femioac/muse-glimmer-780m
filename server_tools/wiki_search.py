import hashlib
import ipaddress
import json
import mimetypes
import os
import re
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request


USER_AGENT = "shifter-780m/1.0 (https://github.com/shifter-780m; wiki_search)"
LANG_RE = re.compile(r"^[a-z]{2,12}(?:-[a-z0-9]{2,12})*$")
HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$", re.MULTILINE)
ALLOWED_IMAGE_MIMES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
SKIP_IMAGE_PATTERNS = (
    "commons-logo",
    "wiki_letter",
    "ambox_",
    "question_book",
    "edit-clear",
    "padlock",
    "symbol_",
    "nuvola_",
    "crystal_clear",
    "folder_hexagonal",
    "disambig",
    "stub",
    "icon",
    "pictogram",
    "flag_of_",
)
MAX_API_BYTES = 4 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_DOWNLOADS = 10
DEFAULT_THUMB_WIDTH = 1024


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


def _validate_wikimedia_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise ValueError("url must be a non-empty string")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are allowed")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise ValueError("url is missing hostname")
    if not (
        host == "wikimedia.org"
        or host.endswith(".wikimedia.org")
        or host == "wikipedia.org"
        or host.endswith(".wikipedia.org")
    ):
        raise ValueError(f"blocked non-wikimedia host: {host}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"DNS lookup failed for {host}: {e}") from e
    if not infos:
        raise ValueError(f"no addresses resolved for {host}")
    for info in infos:
        if not _is_public_ip(info[4][0]):
            raise ValueError(f"blocked non-public address for {host}: {info[4][0]}")
    return parsed.geturl()


class _SafeWikimediaRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_wikimedia_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _validate_lang(lang: str) -> str:
    val = (lang or "en").strip().lower().replace("_", "-")
    if not LANG_RE.match(val):
        raise ValueError(f"invalid Wikipedia language code: {lang!r}")
    return val


def _wiki_api_get(lang: str, params: dict, timeout: float) -> dict:
    q = dict(params)
    q["format"] = "json"
    q["formatversion"] = "2"
    url = f"https://{lang}.wikipedia.org/w/api.php?{urllib.parse.urlencode(q)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_API_BYTES)
            return json.loads(raw.decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        body = e.read(500).decode("utf-8", errors="replace")
        raise RuntimeError(f"Wikipedia API HTTP {e.code}: {body}") from e


def _wiki_text_to_markdown(text: str) -> str:
    def _repl(m: re.Match) -> str:
        level = min(6, len(m.group(1)) + 1)
        return f"{'#' * level} {m.group(2).strip()}"

    md = HEADING_RE.sub(_repl, text or "")
    return re.sub(r"\n{3,}", "\n\n", md).strip()


def _is_useful_image(title: str, mime: str, width: int, height: int) -> bool:
    if mime not in ALLOWED_IMAGE_MIMES:
        return False
    low = (title or "").lower()
    if any(pat in low for pat in SKIP_IMAGE_PATTERNS):
        return False
    if (width and width < 100) or (height and height < 100):
        return False
    return True


def _collect_page_images(lang: str, page: dict, max_images: int, timeout: float) -> list[dict]:
    images: list[dict] = []
    seen_urls: set[str] = set()

    thumb = page.get("thumbnail") or {}
    orig = page.get("original") or {}
    lead_url = thumb.get("source") or orig.get("source")
    if isinstance(lead_url, str) and lead_url.strip():
        lead_title = page.get("pageimage") or page.get("title") or "image"
        images.append({"url": lead_url.strip(), "alt": str(lead_title).replace("_", " ")})
        seen_urls.add(lead_url.strip())

    if len(images) >= max_images:
        return images[:max_images]

    pageid = page.get("pageid")
    if not pageid:
        return images

    try:
        data = _wiki_api_get(
            lang,
            {
                "action": "query",
                "pageids": str(pageid),
                "generator": "images",
                "gimlimit": str(min(20, max_images * 4)),
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": str(DEFAULT_THUMB_WIDTH),
            },
            timeout=timeout,
        )
    except Exception:
        return images

    for img_page in (data.get("query") or {}).get("pages") or []:
        infos = img_page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        width = int(info.get("width") or 0)
        height = int(info.get("height") or 0)
        title = str(img_page.get("title") or "")
        if not _is_useful_image(title, mime, width, height):
            continue
        url = (info.get("thumburl") or info.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        alt = re.sub(r"^[^:]+:", "", title).rsplit(".", 1)[0].replace("_", " ").strip() or "image"
        images.append({"url": url, "alt": alt})
        seen_urls.add(url)
        if len(images) >= max_images:
            break
    return images


def _resolve_image_dir(ctx) -> str:
    env_dir = (ctx.env.get("WIKI_IMAGE_DIR") or "").strip()
    base = os.path.abspath(os.path.expanduser(env_dir)) if env_dir else os.path.join(tempfile.gettempdir(), "wiki_search_images")
    os.makedirs(base, exist_ok=True)
    return base


def _download_image(url: str, image_dir: str, timeout: float) -> str:
    safe_url = _validate_wikimedia_url(url)
    opener = urllib.request.build_opener(_SafeWikimediaRedirectHandler())
    req = urllib.request.Request(safe_url, headers={"User-Agent": USER_AGENT})
    with opener.open(req, timeout=timeout) as resp:
        ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype not in ALLOWED_IMAGE_MIMES and not ctype.startswith("image/"):
            raise ValueError(f"unexpected content type: {ctype}")
        data = resp.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("image exceeds maximum allowed size")

    ext = ALLOWED_IMAGE_MIMES.get(ctype)
    if not ext:
        path_ext = os.path.splitext(urllib.parse.urlparse(safe_url).path)[1].lower()
        ext = path_ext if re.match(r"^\.[a-z0-9]{1,5}$", path_ext) else (mimetypes.guess_extension(ctype) or ".img")
    raw_name = os.path.basename(urllib.parse.unquote(urllib.parse.urlparse(safe_url).path))
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", os.path.splitext(raw_name)[0]).strip("._-")[:48] or "wiki_img"
    digest = hashlib.sha256(safe_url.encode("utf-8")).hexdigest()[:12]
    filename = f"{digest}_{stem}{ext}"
    dest = os.path.join(image_dir, filename)
    tmp_dest = f"{dest}.tmp.{os.getpid()}"
    try:
        with open(tmp_dest, "wb") as f:
            f.write(data)
        os.replace(tmp_dest, dest)
    except Exception:
        if os.path.exists(tmp_dest):
            try:
                os.unlink(tmp_dest)
            except OSError:
                pass
        raise
    return dest


def _escape_md_alt(text: str) -> str:
    return re.sub(r"[\r\n]+", " ", text).replace("[", "\\[").replace("]", "\\]").strip()


def _wiki_search(args: dict, ctx) -> str:
    query = (args.get("query") or "").strip()
    if not query:
        raise ValueError("query is required")
    lang = _validate_lang(args.get("lang") or "en")
    num_results = max(1, min(10, int(args.get("num_results", 3))))
    fmt = str(args.get("format") or "markdown").strip().lower()
    if fmt not in ("markdown", "text"):
        raise ValueError(f"unsupported format '{fmt}'; allowed: markdown, text")
    intro_only = bool(args.get("intro_only", True))
    download_images = bool(args.get("download_images", False))
    include_images = bool(args.get("include_images", False)) or download_images
    max_images = max(1, min(5, int(args.get("max_images", 2))))
    max_chars = max(500, min(28000, int(args.get("max_chars", 8000))))
    timeout = min(float(ctx.timeout), 25.0)

    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": query,
        "gsrlimit": str(num_results),
        "gsrnamespace": "0",
        "prop": "info|extracts|pageimages" if include_images else "info|extracts",
        "inprop": "url",
        "explaintext": "1",
        "exsectionformat": "wiki",
        "exintro": "1",
        "exlimit": "max",
    }
    if include_images:
        params["piprop"] = "thumbnail|original|name"
        params["pithumbsize"] = str(DEFAULT_THUMB_WIDTH)

    data = _wiki_api_get(lang, params, timeout=timeout)
    pages = (data.get("query") or {}).get("pages") or []
    if not pages:
        return f"No Wikipedia ({lang}) results found for: {query}"
    pages.sort(key=lambda p: p.get("index", 0))

    image_dir = _resolve_image_dir(ctx) if download_images else ""
    total_downloaded = 0
    per_page_budget = max(400, max_chars // len(pages))
    blocks: list[str] = []

    for i, page in enumerate(pages, 1):
        title = (page.get("title") or "").strip() or "(untitled)"
        url = (page.get("fullurl") or f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}").strip()
        extract = (page.get("extract") or "").strip()

        if not intro_only and page.get("pageid"):
            try:
                full_data = _wiki_api_get(
                    lang,
                    {
                        "action": "query",
                        "pageids": str(page["pageid"]),
                        "prop": "extracts",
                        "explaintext": "1",
                        "exsectionformat": "wiki",
                    },
                    timeout=timeout,
                )
                full_pages = (full_data.get("query") or {}).get("pages") or []
                if full_pages and (full_pages[0].get("extract") or "").strip():
                    extract = full_pages[0]["extract"].strip()
            except Exception:
                pass

        if len(extract) > per_page_budget:
            extract = extract[:per_page_budget].rstrip() + "..."

        img_lines: list[str] = []
        if include_images:
            imgs = _collect_page_images(lang, page, max_images=max_images, timeout=timeout)
            for img in imgs:
                alt = _escape_md_alt(img["alt"])
                ref = img["url"]
                if download_images and total_downloaded < MAX_TOTAL_DOWNLOADS:
                    try:
                        ref = _download_image(img["url"], image_dir, timeout=timeout)
                        total_downloaded += 1
                    except Exception:
                        pass
                if fmt == "markdown":
                    img_lines.append(f"![{alt}]({ref})")
                else:
                    img_lines.append(f"Image ({img['alt']}): {ref}")

        if fmt == "markdown":
            body = _wiki_text_to_markdown(extract)
            parts = [f"## {i}. [{title}]({url})"]
            if img_lines:
                parts.append("\n".join(img_lines))
            if body:
                parts.append(body)
            blocks.append("\n\n".join(parts))
        else:
            parts = [f"{i}. {title}\nURL: {url}"]
            if img_lines:
                parts.append("\n".join(img_lines))
            if extract:
                parts.append(extract)
            blocks.append("\n\n".join(parts))

    sep = "\n\n---\n\n" if fmt == "markdown" else "\n\n"
    return sep.join(blocks)[:max_chars]


def register(ctx):
    return [{
        "name": "wiki_search",
        "description": (
            "Search Wikipedia articles in any language (default English 'en') and return results in Markdown or plain text. "
            "Optionally includes article images, and can download images to a temporary directory and reference the local file paths in Markdown."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query or Wikipedia article title"},
                "lang": {"type": "string", "description": "Wikipedia language code (default 'en', e.g. 'zh', 'ja', 'fr', 'de')"},
                "num_results": {"type": "integer", "description": "Number of articles to return (1-10, default 3)"},
                "format": {
                    "type": "string",
                    "enum": ["markdown", "text"],
                    "description": "Output format (default 'markdown')",
                },
                "intro_only": {
                    "type": "boolean",
                    "description": "Return only the article introduction (default true); set false for full article sections",
                },
                "include_images": {
                    "type": "boolean",
                    "description": "Include article images in the output (default false)",
                },
                "download_images": {
                    "type": "boolean",
                    "description": "Download article images to a temp directory and reference local file paths in Markdown (implies include_images; default false)",
                },
                "max_images": {
                    "type": "integer",
                    "description": "Maximum images per article when images are enabled (1-5, default 2)",
                },
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum total output characters (500-28000, default 8000)",
                },
            },
            "required": ["query"],
        },
        "handler": _wiki_search,
        "timeout": 30.0,
        "max_output_chars": 32000,
    }]
