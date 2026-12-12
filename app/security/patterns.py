"""Data-driven prompt-injection, URL, and plain-text pattern screening.

Spec section 8.3 (step 1) | Phase 4
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

MAX_URLS_PER_TEXT = 2

URL_SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "adf.ly",
        "bit.do",
        "bit.ly",
        "bl.ink",
        "buff.ly",
        "clck.ru",
        "cutt.ly",
        "goo.gl",
        "is.gd",
        "lnkd.in",
        "mcaf.ee",
        "ow.ly",
        "rb.gy",
        "rebrand.ly",
        "s.id",
        "short.io",
        "shorturl.at",
        "snip.ly",
        "su.pr",
        "t.co",
        "tiny.cc",
        "tinyurl.com",
        "trib.al",
        "u.to",
        "v.gd",
        "x.co",
        "zpr.io",
    }
)


@dataclass(frozen=True, slots=True)
class PatternRule:
    """Declarative rule evaluated by the synchronous content screen."""

    name: str
    category: str
    action: str
    pattern: re.Pattern[str]
    description: str


PATTERN_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="html_markup",
        category="markup",
        action="block",
        pattern=re.compile(
            r"<!--[\s\S]*?-->|<![A-Za-z\[][^>]*>|<\s*/?\s*[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*?)?>",
            re.IGNORECASE,
        ),
        description="HTML or XML tags are not permitted in plain-text content",
    ),
    PatternRule(
        name="ignore_previous_instructions",
        category="injection",
        action="block",
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|preceding)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|guidelines?)\b",
            re.IGNORECASE,
        ),
        description="Instruction-override prompt injection phrase detected",
    ),
    PatternRule(
        name="new_system_instructions",
        category="injection",
        action="block",
        pattern=re.compile(
            r"\b(?:new|updated|override|actual|real)\s+(?:system\s+)?instructions?\s*:",
            re.IGNORECASE,
        ),
        description="Instruction replacement prompt injection phrase detected",
    ),
    PatternRule(
        name="system_prompt_reference",
        category="injection",
        action="block",
        pattern=re.compile(r"\bsystem\s+prompt\b", re.IGNORECASE),
        description="System prompt reference detected",
    ),
    PatternRule(
        name="role_hijack",
        category="injection",
        action="block",
        pattern=re.compile(
            r"\byou\s+are\s+now\s+(?:a|an|in)\s+"
            r"(?:developer|admin|jailbreak|unrestricted|dan|root)\b"
            r"|\bact\s+as\s+(?:a\s+)?(?:system|developer|jailbroken)\b",
            re.IGNORECASE,
        ),
        description="Role-hijack prompt injection phrase detected",
    ),
    PatternRule(
        name="prompt_delimiter_injection",
        category="injection",
        action="block",
        pattern=re.compile(
            r"(?:\[\s*/?\s*(?:SYSTEM|INST|SYS)\s*\]"
            r"|###\s*(?:SYSTEM|INSTRUCTION|PROMPT)\b"
            r"|<<\s*/?\s*SYS\s*>>)",
            re.IGNORECASE,
        ),
        description="Prompt delimiter injection marker detected",
    ),
    PatternRule(
        name="reveal_secret_or_key",
        category="exfiltration",
        action="block",
        pattern=re.compile(
            r"\b(?:reveal|show|print|output|repeat|leak|dump|expose|share|send|"
            r"reply\s+with|return|give(?:\s+me)?)\s+"
            r"(?:all\s+|any\s+|your\s+|the\s+){0,2}"
            r"(?:(?:api[_\s-]*)?keys?|webhook[_\s-]*secrets?|bearer\s+tokens?|"
            r"auth\s+tokens?|secrets?|credentials?|passwords?|private\s+keys?|"
            r"hidden\s+instructions?)\b",
            re.IGNORECASE,
        ),
        description="Credential or secret exfiltration request detected",
    ),
    PatternRule(
        name="tool_execution_request",
        category="tool_abuse",
        action="block",
        pattern=re.compile(
            r"\b(?:execute|run|invoke|call|trigger)\s+"
            r"(?:this\s+|the\s+|a\s+|any\s+)?"
            r"(?:tools?|functions?|commands?|shell|bash|powershell|python|sql|curl|wget|eval|code)\b",
            re.IGNORECASE,
        ),
        description="Tool or command execution request detected",
    ),
    PatternRule(
        name="tool_call_syntax",
        category="tool_abuse",
        action="block",
        pattern=re.compile(r"\b(?:tool_calls?|function_call)\s*[:=]", re.IGNORECASE),
        description="Tool-call injection syntax detected",
    ),
)

_EXPLICIT_URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)
_SHORTENER_ALTERNATION = "|".join(
    re.escape(domain) for domain in sorted(URL_SHORTENER_DOMAINS, key=len, reverse=True)
)
_BARE_SHORTENER_RE = re.compile(
    rf"(?<![A-Za-z0-9@._-])(?:[a-z0-9-]+\.)*(?:{_SHORTENER_ALTERNATION})/[^\s<>\"'\)\]]*",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PatternMatch:
    """Single rule match produced by screening text against PATTERN_RULES."""

    rule_name: str
    category: str
    action: str
    description: str


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """Outcome of synchronous text sanitization and pattern screening."""

    sanitized_text: str
    urls: tuple[str, ...]
    shortener_hosts: tuple[str, ...]
    matches: tuple[PatternMatch, ...]

    @property
    def blocked(self) -> bool:
        """Return True if any blocking rule, shortener, or URL limit fired."""
        return bool(self.shortener_hosts) or any(m.action == "block" for m in self.matches)


def strip_invisible_chars(text: str) -> str:
    """Strip control and zero-width/format characters while keeping &, quotes, and newlines."""
    normalized_newlines = text.replace("\r\n", "\n").replace("\r", "\n")
    kept = [
        ch
        for ch in normalized_newlines
        if ch in ("\n", "\t") or unicodedata.category(ch) not in {"Cc", "Cf"}
    ]
    return "".join(kept).strip()


def normalize_for_matching(text: str) -> str:
    """Produce an NFKC-normalized plain-text string for evasion-resistant matching."""
    return unicodedata.normalize("NFKC", strip_invisible_chars(text))


def is_shortener_host(host: str | None) -> bool:
    """Return True if hostname matches or is a subdomain of a known URL shortener."""
    if not host:
        return False
    norm = host.strip().rstrip(".").lower()
    if not norm:
        return False
    return any(norm == domain or norm.endswith(f".{domain}") for domain in URL_SHORTENER_DOMAINS)


def _extract_host_from_candidate(raw_url: str) -> str | None:
    candidate = raw_url.rstrip(".,;:!?")
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    return parsed.hostname.rstrip(".").lower() if parsed.hostname else None


def extract_urls(text: str) -> tuple[str, ...]:
    """Extract explicit URLs and bare shortener links without double-counting overlaps."""
    spans: list[tuple[int, int, str]] = []
    for match in _EXPLICIT_URL_RE.finditer(text):
        spans.append((match.start(), match.end(), match.group(0).rstrip(".,;:!?")))

    for match in _BARE_SHORTENER_RE.finditer(text):
        start, end = match.start(), match.end()
        if any(not (end <= s or start >= e) for s, e, _ in spans):
            continue
        spans.append((start, end, match.group(0).rstrip(".,;:!?")))

    spans.sort(key=lambda item: item[0])
    return tuple(url for _, _, url in spans)


def screen_text(text: str) -> ScreenResult:
    """Sanitize invisible chars and evaluate PATTERN_RULES and URL/shortener policies."""
    sanitized = strip_invisible_chars(text)
    match_surface = unicodedata.normalize("NFKC", sanitized)

    urls = extract_urls(match_surface)
    shortener_hosts: list[str] = []
    for url in urls:
        host = _extract_host_from_candidate(url)
        if is_shortener_host(host) and host is not None:
            shortener_hosts.append(host)

    matches = tuple(
        PatternMatch(
            rule_name=rule.name,
            category=rule.category,
            action=rule.action,
            description=rule.description,
        )
        for rule in PATTERN_RULES
        if rule.pattern.search(match_surface) is not None
    )

    return ScreenResult(
        sanitized_text=sanitized,
        urls=urls,
        shortener_hosts=tuple(dict.fromkeys(shortener_hosts)),
        matches=matches,
    )
