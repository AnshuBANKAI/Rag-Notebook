import re
import tiktoken

_enc = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")


def _token_len(text: str) -> int:
    return len(_enc.encode(text))


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    tokens = _enc.encode(text)
    if len(tokens) <= overlap_tokens:
        return text
    return _enc.decode(tokens[-overlap_tokens:]).strip()


def _split_long_block(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    tokens = _enc.encode(text)
    parts: list[str] = []
    step = max(1, max_tokens - overlap_tokens)
    for start in range(0, len(tokens), step):
        piece = _enc.decode(tokens[start : start + max_tokens]).strip()
        if piece:
            parts.append(piece)
        if start + max_tokens >= len(tokens):
            break
    return parts


def chunk_pages(
    pages: list[dict],
    max_tokens: int = 500,
    overlap_tokens: int = 100,
) -> list[dict]:
    chunks: list[dict] = []
    current_heading: str | None = None

    for page in pages:
        raw_text = page["text"].strip()
        if not raw_text:
            continue

        page_num = page["page_number"]
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw_text) if b.strip()]

        buffer = ""
        for block in blocks:
            heading_match = _HEADING_RE.match(block.splitlines()[0].strip())
            if heading_match:
                current_heading = heading_match.group(2).strip()

            if _token_len(block) > max_tokens:
                if buffer:
                    chunks.append(
                        {
                            "page_number": page_num,
                            "heading": current_heading,
                            "content": buffer,
                        }
                    )
                    buffer = ""
                for part in _split_long_block(block, max_tokens, overlap_tokens):
                    chunks.append(
                        {
                            "page_number": page_num,
                            "heading": current_heading,
                            "content": part,
                        }
                    )
                continue

            candidate = f"{buffer}\n\n{block}".strip() if buffer else block
            if _token_len(candidate) <= max_tokens:
                buffer = candidate
            else:
                chunks.append(
                    {
                        "page_number": page_num,
                        "heading": current_heading,
                        "content": buffer,
                    }
                )
                overlap = _tail_overlap(buffer, overlap_tokens)
                buffer = f"{overlap}\n\n{block}".strip()

        if buffer:
            chunks.append(
                {
                    "page_number": page_num,
                    "heading": current_heading,
                    "content": buffer,
                }
            )

    return chunks