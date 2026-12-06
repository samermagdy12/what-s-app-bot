import re


_PROTECTED = re.compile(
    r"```[\s\S]*?```"
    r"|https?://[^\s<>]+"
    r"|www\.[^\s<>]+"
    r"|(?<![\w@])(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s<>]*)?"
    r'|"(?:\\.|[^"\\])*"'
    r"|'(?:\\.|[^'\\])*'"
    r"|“[^”]*”"
    r"|‘[^’]*’"
    r"|«[^»]*»",
    re.IGNORECASE,
)
_SENTENCE_PERIOD = re.compile(r"\.(?P<spaces>[ \t]+)(?=\S)")
_TRAILING_PERIOD = re.compile(r"(?<!\.)\.(?!\.)$")
_REPEATED_MARKS = re.compile(r"([!?؟])\1+")
_ABBREVIATIONS = {
    "approx",
    "capt",
    "dept",
    "dr",
    "e.g",
    "etc",
    "i.e",
    "jr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "sr",
    "vs",
}


def _is_abbreviation_before(text: str, position: int) -> bool:
    match = re.search(r"([A-Za-z]+(?:\.[A-Za-z]+)*)$", text[:position])
    if match is None:
        return False
    token = match.group(1)
    return (
        token.casefold() in _ABBREVIATIONS
        or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", token) is not None
        or (len(token) == 1 and token.isupper())
    )


def _transform_unprotected(text: str) -> str:
    pieces: list[str] = []
    cursor = 0
    for match in _SENTENCE_PERIOD.finditer(text):
        if _is_abbreviation_before(text, match.start()):
            continue
        pieces.append(text[cursor : match.start()])
        pieces.append("\n")
        cursor = match.end("spaces")
    pieces.append(text[cursor:])
    text = "".join(pieces)

    text = _REPEATED_MARKS.sub(
        lambda match: match.group(1) if len(match.group(0)) == 2 else match.group(0),
        text,
    )
    lines = text.splitlines(keepends=True)
    cleaned_lines: list[str] = []
    for line in lines:
        line_ending = "\n" if line.endswith("\n") else ""
        content = line[:-1] if line_ending else line
        stripped = content.rstrip()
        if (
            stripped
            and _TRAILING_PERIOD.search(stripped)
            and not _is_abbreviation_before(stripped, len(stripped) - 1)
        ):
            dot_index = len(stripped) - 1
            content = content[:dot_index] + content[dot_index + 1 :]
        cleaned_lines.append(content + line_ending)
    return "".join(cleaned_lines)


def clean_punctuation(
    text: str,
    *,
    strip_trailing_mark: bool = False,
) -> str:
    protected_values: list[str] = []

    def preserve(match: re.Match[str]) -> str:
        protected_values.append(match.group(0))
        return f"\ue000{len(protected_values) - 1}\ue001"

    result = _PROTECTED.sub(preserve, text)
    result = _transform_unprotected(result)
    if strip_trailing_mark:
        stripped = result.rstrip()
        if stripped and stripped[-1] in "!?؟":
            result = stripped[:-1] + result[len(stripped) :]

    for index, value in enumerate(protected_values):
        result = result.replace(f"\ue000{index}\ue001", value)
    return result
