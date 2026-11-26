"""Text cleaning for Reddit units: demote junk to structural stubs, and
produce an aggressive `text_clean` for embedding / tagging alongside a lightly
cleaned `text` for display.

Nothing here deletes a node. A unit that fails a rule becomes a stub: kept in
the corpus so its children stay attached, excluded from the index and from
tagging. The rule that fired is recorded in `stub_reason` so the decision is
auditable later.
"""
import html
import re

KNOWN_BOTS = {
    "AutoModerator", "RemindMeBot", "sneakpeekbot", "WikiTextBot", "TotesMessenger",
    "RemindMeBot", "autotldr", "SaveVideo", "savevideobot", "VredditDownloader",
    "Reddit-Book-Bot", "GoodBot_BadBot", "B0tRank", "LimbRetrieval-Bot", "WikiSummarizerBot",
    "AmputatorBot", "sub_doesnt_exist_bot", "haikusbot", "alphabet_order_bot", "Anti-ThisBot-IB",
    "same_post_bot", "RepostSleuthBot", "timee_bot", "ClickableLinkBot", "video_descriptionbot",
}
BOT_FOOTER = re.compile(r"(?i)\b(i am a bot|this action was performed automatically|beep boop|\^\(?i'?m a bot)")
DEAD_BODIES = {"", "[deleted]", "[removed]", "[ Removed by Reddit ]", "[deleted by user]", "deleted", "removed"}

ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
URL = re.compile(r"https?://\S+|www\.\S+")
MD_LINK = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.)[^)]*\)")   # [text](url) -> text
QUOTE_LINE = re.compile(r"(?m)^\s*(?:&gt;|>)\s?.*$")
FOOTER = re.compile(r"(?s)\n\s*(?:-{3,}|\*{3,}|_{3,})\s*\n.*$")       # everything after a rule
EDIT_TRAILER = re.compile(r"(?is)\n\s*(?:edit|eta|e)\s*\d*\s*[:\-–].*$")
MD_SYNTAX = re.compile(r"[*_~`#^\\|]+")
MD_TABLE_SEP = re.compile(r"(?m)^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
MULTI_WS = re.compile(r"[ \t]+")
MULTI_NL = re.compile(r"\n{3,}")
REPEAT_CHAR = re.compile(r"(.)\1{9,}")
WORD3 = re.compile(r"[A-Za-z]{3,}")

MIN_CLEAN_CHARS = 25
MIN_WORDS = 4


def is_bot_author(author: str | None) -> bool:
    if not author:
        return False
    a = author.strip()
    return a in KNOWN_BOTS or a.lower().endswith("bot") or a.lower().endswith("_bot")


def light_clean(text: str) -> str:
    """Display text: readable, links kept, entities decoded, junk chars gone."""
    t = html.unescape(text or "")
    t = ZERO_WIDTH.sub("", t)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = MULTI_WS.sub(" ", t)
    t = MULTI_NL.sub("\n\n", t)
    return t.strip()


def deep_clean(text: str) -> str:
    """Embedding/tagging text: no quotes, no URLs, no markdown, no footers."""
    t = light_clean(text)
    t = FOOTER.sub("", t)
    t = EDIT_TRAILER.sub("", t)
    t = QUOTE_LINE.sub("", t)
    t = MD_LINK.sub(r"\1", t)
    t = URL.sub("", t)
    t = MD_TABLE_SEP.sub("", t)
    t = MD_SYNTAX.sub("", t)
    t = REPEAT_CHAR.sub(lambda m: m.group(1) * 3, t)   # "soooooooo" -> "sooo"
    t = MULTI_WS.sub(" ", t)
    t = MULTI_NL.sub("\n\n", t)
    return t.strip()


def gibberish_reason(t: str) -> str | None:
    if len(t) < MIN_CLEAN_CHARS:
        return "too_short"
    if len(WORD3.findall(t)) < MIN_WORDS:
        return "too_few_words"
    letters = sum(c.isalpha() for c in t)
    if letters / max(len(t), 1) < 0.5:
        return "low_alpha_ratio"
    toks = t.lower().split()
    if len(toks) >= 6:
        top = max(toks.count(x) for x in set(toks))
        if top / len(toks) > 0.6:
            return "repeated_tokens"
    return None


def clean_unit(body: str, author: str | None, unit_type: str = "comment") -> tuple[str, str, str | None]:
    """Returns (text_display, text_clean, stub_reason). stub_reason None = keep."""
    raw = (body or "").strip()
    if raw in DEAD_BODIES:
        return "", "", "dead"
    if is_bot_author(author):
        return light_clean(raw), "", "bot_author"
    if BOT_FOOTER.search(raw):
        return light_clean(raw), "", "bot_footer"
    display = light_clean(raw)
    clean = deep_clean(raw)
    # Submissions: a bare title is legitimate; judge only comments on length/gibberish.
    if unit_type == "comment":
        why = gibberish_reason(clean)
        if why:
            return display, clean, why
    return display, clean, None
