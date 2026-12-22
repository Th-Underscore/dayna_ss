import re

from .console import _HILITE, _RESET
from .log import log

# --- LLM response parsing ---
patterns = (
    r'^[ \t]*(?:```(?:\S*)?|""")(.*?)(?:```|""")',  # Multi-line JSON object with code blocks
    r"^(?![\s\t])(?:.*?})({.*})",  # Single-line JSON object
    r"({.*?^})",  # Multi-line JSON object without code blocks
)
# json_regex = re.compile(patterns, flags=(re.MULTILINE + re.DOTALL))
log.info(f"{_HILITE}JSON regex: {_RESET}{patterns}")


def strip_json_response(output: str) -> str:
    """Remove any markdown formatting or extra text from a JSON response."""
    for pattern in patterns:
        match = re.search(pattern, output, flags=(re.MULTILINE + re.DOTALL))
        if match:
            return match.group(1)
    return output


_THINK_OPEN = re.compile(r"<(?P<name>(?:[A-Za-z0-9_-]+:)?think(?:ing)?)(?:\s[^<>]*)?>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</\s*(?P<name>(?:[A-Za-z0-9_-]+:)?think(?:ing)?)\s*>", re.IGNORECASE)

# A model occasionally emits its analysis inside a <details> block instead of using its native reasoning channel
_DETAILS_THINKING = re.compile(
    r"<details\s*>\s*(?:<type\s*>\s*thinking\s*</type\s*>\s*)?<content\s*>.*?</content\s*>\s*</details\s*>",
    flags=(re.MULTILINE + re.DOTALL),
)


def strip_thinking(output: str) -> str:
    """
    Exclude the reasoning-tag block and its content from a response.
    If the opening tag is present but the closing tag is not, returns an empty string.
    If the closing tag is present but the opening tag is not, returns everything after the first closing tag.

    Compatible with the Seed-OSS prefixed form and the '<think' + 'ing' variant (matched by name,
    not by a greedy suffix: the tag name is read from the opening tag and the matching close tag is
    the same name).
    """
    output = _DETAILS_THINKING.sub("", output)
    start = _THINK_OPEN.search(output)
    if start:
        after = output[start.end():]
        end = (re.search(rf"</\s*{re.escape(start.group('name'))}\s*>", after, flags=re.IGNORECASE)
               or _THINK_CLOSE.search(after))
        if not end:
            return ""
        return after[end.end():].lstrip()
    end = _THINK_CLOSE.search(output)
    if end:
        return output[end.end():].lstrip()
    return output


def strip_response(output: str) -> str:
    """Remove the response section from a response."""
    return strip_json_response(strip_thinking(output))


def strip_output_wrappers(text: str, name: str | None = None) -> str:
    """Remove scaffolding a writer model wraps around its ENTIRE reply.

    Measured: a Qwen4 writer wrapped 7 of 12 replies in a literal triple-quote
    fence, copied from the fence the harness then used to present the user turn.
    The fence is gone from the prompt, but this is defence-in-depth, and a no-op
    when absent.

    Only a wrapper enclosing the WHOLE reply is removed, so quoted dialogue inside
    the prose survives untouched — and a `Name:` reply prefix is dropped when a
    name is given, which `strip_prefix` did in production but the soak never did.
    """
    if not text:
        return text
    t = text.strip()
    for opener in ('"""', "```"):
        if len(t) > len(opener) * 2 and t.startswith(opener) and t.endswith(opener):
            inner = t[len(opener):-len(opener)].strip()
            if inner:
                t = inner
            break
    if name:
        prefix = f"{name}:"
        if t.startswith(prefix):
            t = t[len(prefix):].lstrip()
    return t.strip()


def extract_meaningful_paragraphs(text: str) -> str:
    """
    Extracts meaningful paragraphs from text, attempting to strip out common
    LLM-generated conversational filler, titles, and formatting.
    """
    if not text:
        return ""

    # 1. Strip leading/trailing quotes that might wrap the whole response
    processed_text = text.strip()
    if processed_text.startswith('"') and processed_text.endswith('"'):
        processed_text = processed_text[1:-1].strip()

    # 2. Remove common conversational intros
    intro_patterns = [  # TODO: Make these patterns configurable in the UI, including placeholders
        r"^(Here's|Here is) my response as \"\w+\":\s*\n*",
        r"^(Of course|Certainly|Here is the response|Here's the story|Here is your story), as requested:\s*\n*",
    ]
    for pattern in intro_patterns:
        processed_text = re.sub(pattern, "", processed_text, flags=re.IGNORECASE)

    # 3. Split into blocks and process each one
    blocks = re.split(r"\n\s*\n+", processed_text.strip())
    meaningful_blocks = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # 4. Strip list markers and bolded titles (e.g., "* **Tactical Movement**:")
        # This handles cases where the title is on the same line as the paragraph start.
        block = re.sub(r"^\s*[\*\-]\s*\*\*(.*?)\*\*:\s*", "", block)

        # 5. Identify and discard standalone titles/headings
        is_likely_title = False
        if block.startswith("**") and block.endswith("**"):
            content_inside = block[2:-2].strip()
            if len(content_inside.split()) < 8 or content_inside.endswith(":"):
                is_likely_title = True

        if not is_likely_title and len(block.split()) < 8 and block.endswith(":"):
            is_likely_title = True

        if not is_likely_title:
            meaningful_blocks.append(block)

    return "\n\n".join(meaningful_blocks)
