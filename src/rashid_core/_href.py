"""Pure href interpretation and the catalog, crawl, structural, and live policies."""

from __future__ import annotations

import posixpath
import re
import string
from pathlib import PurePath, PurePosixPath
from typing import TYPE_CHECKING
from unicodedata import normalize
from urllib.parse import SplitResult, quote, unquote, urljoin, urlsplit

if TYPE_CHECKING:
    from collections.abc import Callable

    from rashid_core.catalog import Node


def split_href(href: str) -> SplitResult | None:
    """Parse an untrusted href while keeping semicolons in its path."""
    try:
        return urlsplit(href)
    except ValueError:
        return None


def _has_url_form(href: str) -> bool:
    """False for an href with a lone surrogate: JSON can escape one, but no URL can hold it."""
    try:
        href.encode()
    except UnicodeEncodeError:
        return False
    return True


def is_absolute_href(href: str) -> bool:
    """True for hrefs with a URI scheme or a leading slash."""
    parsed = split_href(href)
    return href.startswith("/") or parsed is None or bool(parsed.scheme)


def relative_href(source: str, target: str) -> str:
    """Relative URI reference between two already-encoded document paths."""
    path = posixpath.relpath(target, posixpath.dirname(source) or ".")
    return path if path.startswith("../") else "./" + path


def href_host(href: str) -> str:
    """The host and port of ``href`` in one spelling, without a user name or a password."""
    parsed = split_href(href)
    return url_authority(parsed).rpartition("@")[2] if parsed is not None else ""


def off_https_reference(href: str) -> bool:
    """Whether a Location names another scheme; a relative or unreadable one does not."""
    parsed = split_href(href)
    return parsed is not None and parsed.scheme.lower() not in ("", "https")


# RFC 3986 appendix B: scheme, authority, path, query, and fragment, each with its delimiter.
_REFERENCE = re.compile(
    r"([A-Za-z][A-Za-z0-9+.-]*:)?(//[^/?#]*)?([^?#]*)(\?[^#]*)?(#.*)?", re.DOTALL
)
# A browser reads any number of slashes before the host of an https URL as two.
_EXTRA_SLASHES = re.compile(r"(https:)?//+", re.IGNORECASE)


_ENCODED_DOT = re.compile("%2e", re.IGNORECASE)


def _resolve_reference(url: str, reference: str) -> str:
    """RFC 3986 section 5.2 for an https ``url``, keeping the empty segments that ``urljoin`` drops.

    ``https:x`` is relative, as browsers read it.
    """
    slashes = _EXTRA_SLASHES.match(reference)
    if slashes is not None:
        reference = f"{slashes[1] or ''}//{reference[slashes.end() :]}"
    parts = _REFERENCE.fullmatch(reference)
    if parts is None:  # pragma: no cover - every string matches
        return reference
    scheme, authority, path, query, fragment = (part or "" for part in parts.groups())
    if scheme and scheme.lower() != "https:":
        return reference
    base = urlsplit(url)
    if not authority:
        authority = f"//{base.netloc}"
        if not path:  # the base path stands as it is
            return f"https:{authority}{base.path}{query or href_suffix(url.partition('#')[0])}{fragment}"
        if not path.startswith("/"):
            directory, slash, _name = (base.path or "/").rpartition("/")
            path = directory + slash + path
    return f"https:{authority}{_remove_dot_segments(path)}{query}{fragment}"


def _remove_dot_segments(path: str) -> str:
    """RFC 3986 section 5.2.4 for an absolute path or an empty one."""
    segments = re.findall(r"/[^/]*", path)
    kept: list[str] = []
    for segment in segments:
        dots = _ENCODED_DOT.sub(".", segment)  # a browser reads %2e as a dot here
        if dots == "/..":
            del kept[-1:]
        elif dots != "/.":
            kept.append(segment)
    if segments and _ENCODED_DOT.sub(".", segments[-1]) in ("/.", "/.."):
        kept.append("/")
    return "".join(kept)


def redirect_url(url: str, location: str) -> str | None:
    """The https URL that ``location`` names in an answer from ``url``; None when it names none.

    Spaces and raw bytes go out percent-encoded, and existing escapes stay as the server wrote them.
    """
    path = re.split("[?#]", location, maxsplit=1)[0]
    location = path.replace("\\", "/") + location[len(path) :]  # as browsers read it
    try:
        target = _resolve_reference(
            url, quote(location, safe=string.punctuation, encoding="iso-8859-1")
        )
        parsed = urlsplit(target)
        _ = parsed.port  # an invalid port raises
    except ValueError:
        return None
    return target if is_https_href(target) and parsed.hostname else None


def has_credentials(url: str) -> bool:
    """Whether a URL names a user or a password."""
    parsed = split_href(url)
    named = parsed is not None and bool(parsed.username or parsed.password)
    return named or _USER_INFO.match(url.strip(_CONTROLS_AND_SPACE)) is not None


def same_origin(first: str, second: str) -> bool:
    """Whether two https URLs have one origin: the same host and port."""
    one, other = urlsplit(first), urlsplit(second)
    return (one.hostname, one.port or 443) == (other.hostname, other.port or 443)


def self_link_base(root: Node | None) -> str | None:
    """The URL prefix a root catalog is published under, from its ``self`` link (PORTO-CORE-081).

    None unless ``root`` has an absolute ``self`` link that ends in the root's own file name.
    """
    if root is None:
        return None
    raw = root.data.get("links")
    for link in raw if isinstance(raw, list) else []:
        if not isinstance(link, dict) or link.get("rel") != "self":
            continue
        href = link.get("href")
        if isinstance(href, str) and split_href(href) is not None and is_absolute_href(href):
            prefix, sep, tail = containment_href(href).rpartition("/")
            if tail == root.path.name:
                return prefix + sep
    return None


def is_catalog_url(location: str) -> bool:
    """True when ``location`` is an https URL rather than a filesystem path."""
    parsed = split_href(location)
    return parsed is not None and is_https_href(location) and bool(parsed.netloc)


def split_catalog_url(url: str) -> tuple[str, str]:
    """``(base, root_url)`` for a URL naming the root ``catalog.json`` or its directory.

    The base always ends in one slash, and the root URL is the base plus ``catalog.json``.
    """
    parsed = split_href(url)
    if parsed is None or not is_https_href(url) or not parsed.netloc:
        raise ValueError(f"catalog URL must be https, got: {shown_url(url)!r}")
    parsed = parsed._replace(query="", fragment="")
    parsed = parsed._replace(scheme=parsed.scheme.lower(), netloc=_lower(parsed.netloc))
    path = parsed.path
    if path.endswith("/catalog.json") or path == "catalog.json":
        path = path[: -len("catalog.json")]
    path = path.rstrip("/") + "/"
    base = parsed._replace(path=path).geturl()
    return base, f"{base}catalog.json"


def is_https_href(href: str) -> bool:
    """Data-reader policy: an HTTPS scheme, even without an authority."""
    parsed = split_href(href)
    return parsed is not None and parsed.scheme.lower() == "https"


def containment_href(href: str) -> str:
    """Href spelling used for containment, without query or fragment."""
    return href.split("#", 1)[0].split("?", 1)[0]


def decoded_path(href: object) -> str:
    """The path of an href without its query, decoded (RFC 3986); empty when it does not parse."""
    parsed = split_href(href) if isinstance(href, str) else None
    return unquote(parsed.path) if parsed is not None else ""


_CONTROLS_AND_SPACE = "".join(map(chr, range(33)))
# A browser reads any number of slashes, and backslashes, before the host.
_USER_INFO = re.compile(
    r"^((?i:https?):[/\\]*|[A-Za-z][A-Za-z0-9+.-]*:[/\\]+|[/\\]{2,})(?:[^/\\?#][^/?#]*)?@"
)
# The bound keeps a long text without a URL from a search in quadratic time.
_URL_IN_TEXT = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]{0,30}:|(?<![A-Za-z0-9+.:/-]))//[^\s\"<>]+")
# The rest of a longer query, without the punctuation of the sentence.
_QUERY_REST = r"(?:[^\s\"<>]*[^\s\"<>,.:;)\]'])?"
_QUERY_IN_TEXT = re.compile(r"\?[^\s\"<>]*[^\s\"<>,.:;)\]']")
_NEXT_URL = re.compile(r",(?=(?:[A-Za-z][A-Za-z0-9+.-]{0,30}:)?//)")


def shown_url(href: str) -> str:
    """Href spelling for a message: no query or fragment, and no user name or password.

    Each of those can hold a secret, and a report can be public.
    """
    # A URL parser drops these characters too.
    plain = containment_href(href).strip(_CONTROLS_AND_SPACE)
    return _USER_INFO.sub(r"\1", re.sub(r"[\t\r\n]", "", plain))


def _shown_urls(found: re.Match[str]) -> str:
    """One URL of a text, or several with a comma between them, as a repeated header has."""
    return ",".join(map(shown_url, _NEXT_URL.split(containment_href(found[0]))))


def shown_value(value: object) -> object:
    """A header or a field without the secrets of a URL, or of several URLs, in it."""
    return shown_text(shown_url(value)) if isinstance(value, str) else value


def shown_text(text: str, url: str | None = None) -> str:
    """``text``, such as the message of a transport error, with each URL as :func:`shown_url`.

    Pass the ``url`` of the request when it can hold a space, which ends a URL in a text.
    """
    if url:
        suffix = href_suffix(url)
        rest = _QUERY_REST if suffix else ""
        text = re.sub(re.escape(url) + rest, lambda _: shown_url(url), text)
        # An error can name the path alone.
        query, _, fragment = suffix.partition("#")
        # GDAL can name only what follows the last slash, also when the query has that slash.
        tails = {part.rpartition("/")[2] for part in (suffix, query) if "/" in part}
        # A short part can stand inside a longer one.
        for part in sorted({suffix, query, f"#{fragment}", *tails}, key=len, reverse=True):
            whole = rf"(?<!\w){re.escape(part)}(?!\w)" if part in tails else re.escape(part) + rest
            text = re.sub(whole, "", text) if part.strip("?#") else text
    # A space ends a URL in a text, so the query of an unknown one can stand apart from it.
    return _QUERY_IN_TEXT.sub("", _URL_IN_TEXT.sub(_shown_urls, text))


def href_suffix(href: str) -> str:
    """The original query and fragment, including empty delimiters and escapes."""
    return href[len(containment_href(href)) :]


def store_member_href(href: str, member: str) -> str:
    """The href of ``member`` inside the Zarr store that ``href`` names, keeping the href's class.

    The query and fragment move to the end: a signed URL's signature must reach every member.
    """
    base = containment_href(href).rstrip("/")
    trimmed = member.strip("/")
    joined = f"{base}/{trimmed}" if trimmed else base
    return joined + href_suffix(href)


def _relative_join(directory: str, path: str) -> str | None:
    joined = posixpath.normpath(posixpath.join(directory, path))
    if joined in {".", ".."} or joined.startswith(("../", "..\\")):
        return None
    return joined


def relative_path(directory: str, href: str) -> str | None:
    """Encoded, root-relative document identity; never a decoded filename."""
    if not href or is_absolute_href(href):
        return None
    return _relative_join(directory, containment_href(href))


def local_path(directory: str, href: str) -> str | None:
    """Decode only a classified relative href at the local filesystem boundary."""
    if relative_path(directory, href) is None:
        return None
    path = unquote(containment_href(href))
    if posixpath.isabs(path) or "\\" in path or "\x00" in path:
        return None
    joined = _relative_join(unquote(directory), path)
    return None if joined is None or has_host_drive(joined) else joined


# PureWindowsPath on Windows and PurePosixPath elsewhere.
_HOST_PATH: type[PurePath] = type(PurePath())


def has_host_drive(path: str) -> bool:
    """True when the host reads a path as drive-qualified, such as ``C:/x`` or ``C:x``.

    Only Windows has drives, and there a drive makes a relative path leave the root on join.
    """
    return bool(host_path(path).drive)


def host_path(path: str) -> PurePath:
    """The path as the host compares it, case-insensitively on Windows."""
    return _HOST_PATH(path)


def resolve_local_href(document: str | PurePosixPath, href: str) -> PurePosixPath | None:
    """Resolve an href against the document that holds it, as the graph does on disk.

    Returns the decoded root-relative path, or None for an absolute, escaping, or unsafe href.
    """
    resolved = local_path(quote(str(PurePosixPath(document).parent), safe="/"), href)
    return PurePosixPath(resolved) if resolved is not None else None


def request_target(directory: str, href: str) -> str | None:
    """Encoded request target, including its original query and fragment."""
    path = relative_path(directory, href)
    return path + href_suffix(href) if path is not None else None


def names_directory(href: str) -> bool:
    """True when the decoded path of an href ends in a slash or a dot segment."""
    return unquote(containment_href(href)).endswith(("/", "/.", "/.."))


def structural_prefix(href: str, base: str | None) -> str | None:
    """Structural policy: absolute hrefs must start with the language self base.

    Relative hrefs resolve from their document; absolute ones need no https.
    """
    href = containment_href(href)
    if not is_absolute_href(href):
        return href
    if base is None or not href.startswith(base):
        return None
    return href[len(base) :]


def crawl_prefix(base: str, directory: str, href: str) -> str | None:
    """The root-relative href under ``base``, retaining its request suffix; off-base hrefs (PORTO-CORE-073) are None.

    Security: the result must stay below the root, because it names where crawled bytes are written.
    """
    parsed = split_href(href)
    if parsed is None or not _has_url_form(href):
        return None
    if parsed.scheme or href.startswith("/"):
        if not is_https_href(href) or not href.startswith(base):
            return None
        candidate = containment_href(href[len(base) :])
    else:
        candidate = posixpath.join(directory, containment_href(href))
    path = safe_crawl_path(candidate)
    return path + href_suffix(href) if path is not None else None


def safe_crawl_path(candidate: str) -> str | None:
    """``candidate`` normalized as a path strictly below the root, or None.

    Rejects the root, climbs, absolute paths, backslashes, and empty or dots-only segments.
    """
    if not candidate or "\\" in candidate or "\x00" in candidate:
        return None
    rel = posixpath.normpath(candidate)
    if rel in (".", "..") or rel.startswith(("../", "/")):
        return None
    if any(part in ("", ".", "..") for part in rel.split("/")):
        return None  # pragma: no cover - normpath leaves none; belt and braces
    return rel


def crawl_mirror_path(href: str) -> str | None:
    """Keep encoded mirror names; reject separators that hide STAC filenames."""
    path = safe_crawl_path(containment_href(href))
    return path if path is not None and not _ENCODED_SLASH.search(path) else None


def normalize_live_base(base_url: str) -> str:
    """Validate and normalize a publish base URL to https with one trailing slash.

    Security: https only, because hostile hrefs join onto it. Probes are anonymous: no credentials.
    """
    parsed = split_href(base_url)
    plain = _has_url_form(base_url) and not (set("?#") & set(base_url)) and is_https_href(base_url)
    hosted = parsed is not None and is_iri_reference(f"https://{parsed.netloc}/")
    if parsed is None or not (plain and hosted and parsed.hostname and location_key(base_url)):
        raise ValueError(
            f"live base_url must be an https URL without a query or fragment, got: {shown_url(base_url)!r}"
        )
    return shown_url(base_url).rstrip("/") + "/"


def canonical_url(url: str) -> str:
    """An absolute https ``url`` without its fragment, and with one spelling of its host and port."""
    # A URL parser drops these characters too.
    parsed = re.sub(r"[\t\r\n]", "", url.lstrip(_CONTROLS_AND_SPACE))
    rest = _ORIGIN.sub("", parsed, count=1)
    return f"https://{href_host(url)}{rest.partition('#')[0]}"


def live_host_href(directory: str, href: str, base: str | None) -> str | None:
    """Live policy: HTTPS on the publish authority, at any path on that host, without credentials.

    wire_url encodes the resulting candidate's path for probing.
    """
    parsed = split_href(href)
    publish = split_href(base) if base is not None else None
    if parsed is None or not _has_url_form(href) or (base is not None and publish is None):
        return None
    if has_credentials(href):  # urllib cannot send it, which says nothing about the host
        return None
    if is_https_href(href) and parsed.netloc:
        if publish is not None and href_host(href) != href_host(str(base)):
            return None
        return href
    named = containment_href(href)
    if base is None or not named or request_target(directory, href) is None:
        return None  # An empty path names the document itself.
    path = _resolved_path(directory, named)
    return base + path + href_suffix(href) if path else None


def _resolved_path(directory: str, path: str) -> str | None:
    """RFC 3986 section 5.2.4: no dot segments, but each empty segment and the last slash stay."""
    parts = [part for part in directory.split("/") if part != "."]
    steps = path.split("/")
    for step in steps:
        if step == "..":
            if not parts:
                return None
            parts.pop()
        elif step != ".":
            parts.append(step)
    if steps[-1] in (".", "..") and parts:
        parts.append("")
    return posixpath.sep.join(parts)


def resolve_live_base(
    explicit: str | None, crawled: str | None, claimed: str | None
) -> tuple[str | None, bool]:
    """Explicit base wins over crawl base, then a fetchable root self base.

    The boolean tells caller-provided locations from self claims.
    """
    named = explicit if explicit is not None else crawled
    if named is not None:
        return normalize_live_base(named), True
    if claimed is not None and is_catalog_url(claimed) and _has_url_form(claimed):
        try:
            return normalize_live_base(claimed), False
        except ValueError:  # a self link with a bad port places the catalog nowhere
            return None, False
    return None, False


def location_key(url: str) -> tuple[str, str, str] | None:
    parsed = split_href(url)
    if parsed is None:
        return None
    scheme = parsed.scheme.lower()
    try:
        _ = parsed.port
    except ValueError:
        return None
    netloc = url_authority(parsed)
    path = posixpath.normpath(parsed.path or "/")
    return scheme, netloc, path.rstrip("/") + "/"


# RFC 3986 sections 2 and 3: unreserved, sub-delims, and pct-encoded.
_URI_ATOM = r"(?:[A-Za-z0-9._~!$&'()*+,;=-]|%[A-Fa-f0-9]{2})"
# RFC 3987 section 2.2: ucschar extends unreserved everywhere; iprivate only in the query.
# Section 4.1 forbids bidi formatting characters U+200E, U+200F, U+202A-U+202E: ranges skip them.
_UCSCHAR = (
    r"\u00a0-\u200d\u2010-\u2029\u202f-\ud7ff\uf900-\ufdcf\ufdf0-\uffef"
    + "".join(rf"\U{plane:04x}0000-\U{plane:04x}fffd" for plane in range(1, 14))
    + r"\U000e1000-\U000efffd"
)
_IPRIVATE = r"\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd"


def _reference_grammar(ucschar: str = "", iprivate: str = "") -> Callable[[str], bool]:
    """A syntax check for RFC 3986 references, or RFC 3987 ones given its ranges."""
    atom = rf"(?:[A-Za-z0-9._~!$&'()*+,;={ucschar}-]|%[A-Fa-f0-9]{{2}})"
    path = re.compile(rf"(?:{atom}|[:@/])*")
    query = re.compile(rf"(?:{atom}|[:@/?{iprivate}])*")
    fragment = re.compile(rf"(?:{atom}|[:@/?])*")
    # An IP literal stays ASCII in an IRI too.
    authority = re.compile(rf"(?:(?:{atom}|:)*@)?(?:{atom}*|\[(?:{_URI_ATOM}|:)+\])(?::[0-9]*)?")

    def check(href: str) -> bool:
        # urlsplit strips some whitespace and controls; reject them before parsing.
        if any(char <= " " or char == "\x7f" for char in href):
            return False
        parsed = split_href(href)
        if parsed is None:
            return False
        if not parsed.scheme and not href.startswith("/") and ":" in parsed.path.split("/", 1)[0]:
            return False
        return bool(
            path.fullmatch(parsed.path)
            and query.fullmatch(parsed.query)
            and fragment.fullmatch(parsed.fragment)
            and authority.fullmatch(parsed.netloc)
        )

    return check


_is_uri_reference = _reference_grammar()
_is_iri_reference = _reference_grammar(_UCSCHAR, _IPRIVATE)


def is_uri_reference(href: str) -> bool:
    """RFC 3986 URI-reference syntax, without resolving or decoding the href."""
    return _is_uri_reference(href)


def is_iri_reference(href: str) -> bool:
    """RFC 3987 IRI-reference syntax, without resolving or decoding the href.

    STAC 1.1 types every ``href`` as ``iri-reference``, so a raw ``./東京.parquet`` is valid.
    """
    return _is_iri_reference(href)


_NON_ASCII = re.compile(r"[^\x00-\x7f]+")
# RFC 3986 appendix B: the scheme and authority at the start of a reference.
_ORIGIN = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]*:)?(?://[^/?#]*)?")


def iri_to_uri(iri: str) -> str:
    """RFC 3987 section 3.1: percent-encode each non-ASCII character as UTF-8, keeping escapes.

    Only the part after the authority is mapped; the transport converts an IDN host itself.
    """
    origin = _ORIGIN.match(iri)
    head = origin[0] if origin is not None else ""
    return head + _escape_non_ascii(iri[len(head) :])


def _escape_unsendable(text: str) -> str:
    """``text`` with each space, control, and non-ASCII character escaped, as a request has it."""
    return re.sub(r"[^!-~]+", lambda run: quote(run[0], safe=""), text)


def _escape_non_ascii(text: str) -> str:
    return _NON_ASCII.sub(lambda run: quote(run[0], safe=""), text)


def sendable_url(url: str) -> str:
    """``url`` as a browser sends it: no tab or line break, and each space or control escaped.

    http.client refuses them, and that error would count against the host.
    """
    plain = re.sub(r"[\t\r\n]", "", iri_to_uri(url).strip(_CONTROLS_AND_SPACE))
    return re.sub(r"[\x00-\x20\x7f]", lambda char: quote(char[0]), plain)


_MAX_LABEL = 63  # the longest part of a DNS name between two dots
_HOST_NAME = re.compile(r"[a-z0-9._-]+")
_PORT = re.compile(r":[0-9]*$")
_ENCODED_SLASH = re.compile(r"%2f", re.IGNORECASE)


def _lower(host: str) -> str:
    """``host`` in lowercase as a browser maps it: a sigma at the end of a word stays a sigma."""
    return host.lower() if host.isascii() else "".join(map(str.lower, host))


def _ascii_host(host: str) -> str:
    """``host`` with its international labels in punycode, as a browser sends them."""
    if host.isascii():
        return host
    mapped = ".".join(
        label
        if label.isascii() or len(label) > _MAX_LABEL
        else "xn--" + label.encode("punycode").decode()
        for label in _lower(normalize("NFKC", host)).replace("。", ".").split(".")
    )
    return mapped if _HOST_NAME.fullmatch(mapped) else host


def url_authority(parsed: SplitResult) -> str:
    """Case-insensitive authority with one spelling of its host and port, omitting a default port."""
    authority = _lower(parsed.netloc)
    default = {"http": 80, "https": 443}.get(parsed.scheme.lower())
    try:
        port = parsed.port
    except ValueError:
        return authority  # Malformed ports are reported elsewhere.
    user, at, host = _PORT.sub("", authority).rpartition("@")
    bare = f"{user}{at}{_ascii_host(host)}"
    return bare if port in (None, default) else f"{bare}:{port}"


def store_path(parsed: SplitResult) -> str | None:
    """The decoded object path, or None when transport must preserve the URL."""
    if parsed.query or _ENCODED_SLASH.search(parsed.path):
        return None
    path = unquote(parsed.path).lstrip("/")
    if not path or any(part in ("", ".", "..") for part in path.split("/")):
        return None
    return path


def object_location(url: str, *, base: str | None = None) -> tuple[str, str, str, str] | None:
    """Identify objects by the path transport requests.

    obstore uses the decoded store path and urllib the URL path; only file URLs normalize paths.
    """
    try:
        resolved = urljoin(base, url) if base is not None else url
    except ValueError:
        return None
    parsed = split_href(resolved)
    if parsed is None or not _has_url_form(resolved.partition("#")[0]):
        return None
    if parsed.scheme == "file":
        path = posixpath.normpath(unquote(parsed.path))
    else:
        stored = store_path(parsed)
        path = _escape_unsendable(parsed.path) if stored is None else stored
    return parsed.scheme.lower(), url_authority(parsed), path, _escape_unsendable(parsed.query)


def wire_url(base: str, rel: str) -> str:
    """The URL for a path under the base: percent-encoded, existing escapes kept, IRIs mapped.

    The one place an href becomes a request URL, so the crawl, live pass, and data reader agree.
    """
    path = containment_href(str(rel))
    parsed = split_href(path)
    origin = ""
    if parsed is not None and parsed.scheme and parsed.netloc:
        origin = path[: len(path) - len(parsed.path)] if parsed.path else path
        path = parsed.path
    encoded = quote(path, safe="/%:@!$&'()*+,;=")
    return f"{base}{origin}{encoded}{iri_to_uri(href_suffix(str(rel)))}"


# Schemes whose globs a client can list anonymously (formats.md, Partitioned Collections):
# S3 or S3-compatible, Google Cloud Storage, and Azure Blob Storage.
BUCKET_SCHEMES = ("s3", "gs", "az")


def bucket_glob(glob: str) -> tuple[str, str, str] | None:
    """``(scheme, bucket, key pattern)`` for a listable ``s3``, ``gs``, or ``az`` glob, else None.

    Split by hand, not as a URL: ``?`` is a wildcard and ``#`` a key character.
    """
    match = _BUCKET_GLOB.fullmatch(glob.strip())
    if match is None or match["scheme"].lower() not in BUCKET_SCHEMES:
        return None
    return match["scheme"].lower(), match["bucket"], match["key"]


# A bucket or container name has no user, port, or path: letters, digits,
# dots, dashes, and underscores, as S3, GCS, and Azure allow.
_BUCKET_GLOB = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*)://(?P<bucket>[A-Za-z0-9][A-Za-z0-9._-]*)/(?P<key>.+)",
    re.DOTALL,
)
