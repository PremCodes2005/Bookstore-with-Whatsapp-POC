import base64
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
import httpx

from config import settings

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 30 * 60
MAX_HISTORY_TURNS = 8
SESSION_DB_PATH = Path(__file__).resolve().parent / "sessions.db"

_DB_LOCK = threading.Lock()

_SECRET_PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"eyJ[A-Za-z0-9_\-]+\.eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\",;]+"),
]


def normalize_sender(sender: str) -> str:
    """Normalize a WhatsApp sender ID to digits only (e.g. '917708612319')."""
    digits = re.sub(r"\D+", "", sender or "")
    return digits or (sender or "").strip()


def _init_db() -> None:
    with sqlite3.connect(SESSION_DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                sender TEXT PRIMARY KEY,
                extracted_text TEXT NOT NULL DEFAULT '',
                book_id INTEGER,
                diagnostics_json TEXT,
                history_json TEXT NOT NULL DEFAULT '[]',
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS image_cache (
                sha256 TEXT PRIMARY KEY,
                reply TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS error_cache (
                error_key TEXT PRIMARY KEY,
                reply TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()


def normalize_error_key(text: str) -> str:
    """Build a canonical key from an Error: line so different camera angles match."""
    if not text:
        return ""
    match = re.search(r"(?im)^Error:\s*(.+)$", text)
    raw = match.group(1) if match else text.splitlines()[0]
    cleaned = re.sub(r"[^a-z0-9]+", " ", raw.lower()).strip()
    return cleaned[:120]


def get_cached_error_reply(error_key: str) -> str | None:
    if not error_key:
        return None
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        row = conn.execute("SELECT reply FROM error_cache WHERE error_key = ?", (error_key,)).fetchone()
        return row[0] if row else None


def save_cached_error_reply(error_key: str, reply: str) -> None:
    if not error_key or not reply:
        return
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO error_cache (error_key, reply, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(error_key) DO UPDATE SET reply = excluded.reply, created_at = excluded.created_at
            """,
            (error_key, reply, time.time()),
        )
        conn.commit()


def get_cached_image_reply(digest: str) -> str | None:
    if not digest:
        return None
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        row = conn.execute("SELECT reply FROM image_cache WHERE sha256 = ?", (digest,)).fetchone()
        return row[0] if row else None


def save_cached_image_reply(digest: str, reply: str) -> None:
    if not digest or not reply:
        return
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO image_cache (sha256, reply, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET reply = excluded.reply, created_at = excluded.created_at
            """,
            (digest, reply, time.time()),
        )
        conn.commit()


_init_db()


@dataclass
class UserSession:
    """Per-sender conversation state persisted in SQLite for multi-turn WhatsApp follow-ups."""

    extracted_text: str = ""
    book_id: int | None = None
    diagnostics: dict | None = None
    history: list[dict[str, str]] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)

    def add_turn(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        if len(self.history) > MAX_HISTORY_TURNS:
            self.history = self.history[-MAX_HISTORY_TURNS:]
        self.updated_at = time.time()


def get_session(sender: str) -> UserSession | None:
    key = normalize_sender(sender)
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        row = conn.execute(
            "SELECT extracted_text, book_id, diagnostics_json, history_json, updated_at "
            "FROM sessions WHERE sender = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        extracted_text, book_id, diagnostics_json, history_json, updated_at = row
        if time.time() - updated_at > SESSION_TTL_SECONDS:
            conn.execute("DELETE FROM sessions WHERE sender = ?", (key,))
            conn.commit()
            return None
        diagnostics = json.loads(diagnostics_json) if diagnostics_json else None
        history = json.loads(history_json) if history_json else []
        return UserSession(
            extracted_text=extracted_text,
            book_id=book_id,
            diagnostics=diagnostics,
            history=history,
            updated_at=updated_at,
        )


def save_session(sender: str, session: UserSession) -> None:
    key = normalize_sender(sender)
    session.updated_at = time.time()
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO sessions (sender, extracted_text, book_id, diagnostics_json, history_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(sender) DO UPDATE SET
                extracted_text = excluded.extracted_text,
                book_id = excluded.book_id,
                diagnostics_json = excluded.diagnostics_json,
                history_json = excluded.history_json,
                updated_at = excluded.updated_at
            """,
            (
                key,
                session.extracted_text,
                session.book_id,
                json.dumps(session.diagnostics) if session.diagnostics is not None else None,
                json.dumps(session.history[-MAX_HISTORY_TURNS:]),
                session.updated_at,
            ),
        )
        conn.commit()


def clear_session(sender: str) -> None:
    key = normalize_sender(sender)
    with _DB_LOCK, sqlite3.connect(SESSION_DB_PATH) as conn:
        conn.execute("DELETE FROM sessions WHERE sender = ?", (key,))
        conn.commit()


def _get_or_create_session(sender: str) -> UserSession:
    return get_session(sender) or UserSession()


def redact_sensitive(text: str) -> str:
    """Redact JWTs, Bearer tokens, and obvious secret assignments from outbound replies."""
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def enforce_short_reply(text: str, max_lines: int = 4) -> str:
    """Strip markdown clutter and clamp replies to at most 4 short, crisp lines."""
    lines: list[str] = []
    for raw in redact_sensitive(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        line = re.sub(r"^(?:[#>\-*•]+\s+|\d+[.)]\s+)", "", line).strip()
        if line:
            lines.append(line)
        if len(lines) >= max_lines:
            break
    return "\n".join(lines).strip()


def load_bookstore_context(max_chars: int = 1800) -> str:
    path = Path(settings.bookstore_context_path)
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    marker = "## 4. Error-to-Layman Mapping"
    if marker in text:
        text = text[text.index(marker):]
    return text[:max_chars].strip()


def extract_book_id(text: str) -> int | None:
    """Extract a likely BookStore bookId from transcribed text or caption."""
    match = re.search(r"(?i)(?:book\s*id|book|/api/books/)\s*[:#]?\s*(\d+)", text)
    if match:
        return int(match.group(1))
    return None


async def fetch_book_diagnostics(book_id: int) -> dict | None:
    """Optional read-only diagnostic lookup against BookStore Spring Boot API."""
    token = (settings.bookstore_admin_jwt or "").strip().strip('"').strip("'")
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not settings.bookstore_api_base_url or not token:
        return None
    url = f"{settings.bookstore_api_base_url.rstrip('/')}/api/admin/diagnostics/books/{book_id}"
    headers = {"Authorization": f"Bearer {token}"}
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code == 200:
                return resp.json()
            logger.info("BookStore diagnostics returned %s for bookId=%s", resp.status_code, book_id)
    except Exception as exc:
        logger.warning("BookStore diagnostics lookup failed for bookId=%s: %s", book_id, exc)
    return None


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BRIEF_THINK_SYSTEM = (
    "Think briefly and directly in 2-4 short sentences—focus only on the error/question "
    "and the matching BookStore rule, then output the final answer immediately."
)


def strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> blocks so only the final answer reaches WhatsApp."""
    return _THINK_TAG_RE.sub("", text or "").strip()


_HTTP_CLIENT: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
    """Reuse a single persistent httpx.AsyncClient across Ollama/API requests."""
    global _HTTP_CLIENT
    if _HTTP_CLIENT is None or _HTTP_CLIENT.is_closed:
        _HTTP_CLIENT = httpx.AsyncClient(timeout=300.0)
    return _HTTP_CLIENT


def _extract_from_thinking(thinking: str, max_lines: int = 3) -> str:
    """Fallback extractor when qwen3-vl spends num_predict inside message.thinking."""
    if not thinking:
        return ""
    cleaned = strip_think_tags(thinking)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE).strip()
    # Prefer explicit Error:/Reason: lines if the model already drafted them
    err_lines = re.findall(r"(?im)^(Error:\s*.+|Reason:\s*.+)$", cleaned)
    if err_lines:
        return "\n".join(err_lines[:max_lines]).strip()
    # Otherwise take the last non-empty sentences cleanly
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if len(s.strip()) > 12]
    if not sentences:
        return ""
    return "\n".join(sentences[-max_lines:]).strip()


async def _call_chat_completions(
    messages: list[dict],
    max_tokens: int = 1024,
    node_name: str = "default",
) -> str:
    if not settings.qwen_api_key:
        raise RuntimeError("QWEN_API_KEY is not configured.")

    # Prepend bounded-thinking instruction unless a system message already exists
    if not any(m.get("role") == "system" for m in messages):
        messages = [{"role": "system", "content": _BRIEF_THINK_SYSTEM}, *messages]

    base_url = settings.qwen_base_url.rstrip("/")
    if "11434" in base_url:
        native_url = base_url.removesuffix("/v1") + "/api/chat"
        ollama_messages: list[dict] = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts: list[str] = []
                images: list[str] = []
                for part in content:
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        img_url = part.get("image_url", {}).get("url", "")
                        if "," in img_url:
                            images.append(img_url.split(",", 1)[1])
                entry: dict = {"role": msg.get("role", "user"), "content": "\n".join(text_parts)}
                if images:
                    entry["images"] = images
                ollama_messages.append(entry)
            else:
                ollama_messages.append({"role": msg.get("role", "user"), "content": str(content)})

        async def _post_ollama(msgs: list[dict], num_predict: int, think: bool | None = None) -> tuple[str, dict, float]:
            payload: dict = {
                "model": settings.qwen_model,
                "messages": msgs,
                "stream": False,
                "options": {"num_predict": num_predict, "num_ctx": 4096, "temperature": 0.2},
            }
            if think is not None:
                payload["think"] = think
            t0 = time.perf_counter()
            client = _get_http_client()
            response = await client.post(native_url, json=payload)
            if response.is_error:
                logger.error("Ollama API error %s: %s", response.status_code, response.text)
            response.raise_for_status()
            data = response.json()
            elapsed = time.perf_counter() - t0
            msg_obj = data.get("message", {})
            raw_content = strip_think_tags(msg_obj.get("content") or "")
            thinking_chars = len(msg_obj.get("thinking") or "")
            logger.info(
                "[OLLAMA] node=%s elapsed=%.2fs done_reason=%s thinking_chars=%d content_chars=%d",
                node_name,
                elapsed,
                data.get("done_reason"),
                thinking_chars,
                len(raw_content),
            )
            return raw_content, data, elapsed

        content, data, _ = await _post_ollama(ollama_messages, max_tokens)
        if not content:
            thinking = data.get("message", {}).get("thinking") or ""
            extracted = _extract_from_thinking(thinking, max_lines=3)
            if extracted:
                logger.info(
                    "[OLLAMA] node=%s recovered final answer from thinking (%d chars -> %d chars)",
                    node_name,
                    len(thinking),
                    len(extracted),
                )
                return extracted
            raise RuntimeError(
                f"Ollama returned empty content (done_reason={data.get('done_reason')})"
            )
        return content

    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.qwen_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": settings.qwen_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=300.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        if response.is_error:
            logger.error("Qwen API error %s: %s", response.status_code, response.text)
        response.raise_for_status()
        data = response.json()
    elapsed = time.perf_counter() - t0

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"Unexpected Qwen-VL response: {data}")

    message = choices[0].get("message", {})
    content = strip_think_tags(message.get("content") or "")
    logger.info(
        "[OLLAMA] node=%s elapsed=%.2fs done_reason=%s thinking_chars=0 content_chars=%d",
        node_name,
        elapsed,
        choices[0].get("finish_reason"),
        len(content),
    )
    if not content:
        raise RuntimeError(f"Qwen-VL returned empty content: {data}")
    return content


async def describe_image(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    user_prompt: str | None = None,
    sender: str | None = None,
) -> str:
    """Transcribe error screenshot via Qwen-VL and reply in 2-4 crisp lines with session continuity."""
    prior_session = get_session(sender) if sender else None
    has_prior = bool(prior_session and prior_session.extracted_text)

    if sender:
        logger.info(
            "[SESSION] sender=%s turns=%d has_context=%s type=image",
            normalize_sender(sender),
            len(prior_session.history) if prior_session else 0,
            has_prior,
        )

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_uri = f"data:{mime_type};base64,{b64_image}"

    system_context = load_bookstore_context(max_chars=1200)
    prior_block = ""
    if has_prior and prior_session is not None:
        history_text = "\n".join(
            f"{t['role']}: {t['text']}" for t in prior_session.history[-MAX_HISTORY_TURNS:]
        )
        prior_block = (
            f"\nPrevious error: {prior_session.extracted_text[:300]}\n"
            f"Recent chat:\n{history_text}\n"
        )

    single_prompt = (
        "Read the error in this BookStore screenshot. Do NOT describe the image, colors, or layout.\n"
        "If the image is too blurry/glary to read, reply:\n"
        "Error: Photo is too blurry to read.\n"
        "Reason: Please send a clearer, closer screenshot.\n\n"
        "Otherwise output EXACTLY 2 short lines in plain English:\n"
        "Error: <what the error is in one short line>\n"
        "Reason: <why it is happening in one short line>\n"
        "No extra lines, no bullets, no markdown, no fixes, no stack traces, no secrets.\n\n"
        f"BookStore rules:\n{system_context}\n"
        f"{prior_block}"
    )
    if user_prompt and user_prompt.strip():
        single_prompt += f"\nUser caption: {user_prompt.strip()}"

    raw_reply = await _call_chat_completions(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": single_prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        max_tokens=2048,
    )
    reply = enforce_short_reply(raw_reply, max_lines=3)
    book_id = extract_book_id(f"{user_prompt or ''}\n{reply}")
    diagnostics = await fetch_book_diagnostics(book_id) if book_id is not None else None

    if sender:
        session = prior_session or UserSession()
        session.extracted_text = reply
        session.book_id = book_id
        session.diagnostics = diagnostics
        summary = f"[Image error: {reply[:180]}]"
        session.add_turn("user", f"{user_prompt} {summary}".strip() if user_prompt else summary)
        session.add_turn("assistant", reply)
        save_session(sender, session)

    return reply


async def answer_followup(sender: str, question: str) -> str:
    """Answer a text follow-up using the sender's persisted SQLite session context."""
    session = get_session(sender)
    has_context = bool(session and session.extracted_text)
    logger.info(
        "[SESSION] sender=%s turns=%d has_context=%s type=text",
        normalize_sender(sender),
        len(session.history) if session else 0,
        has_context,
    )
    if session is None or not session.extracted_text:
        return "Please send a photo of the BookStore error first so I can explain it and answer follow-ups."

    system_context = load_bookstore_context()
    history_text = "\n".join(f"{t['role']}: {t['text']}" for t in session.history[-MAX_HISTORY_TURNS:])

    followup_prompt = (
        "You are a friendly, conversational support chatbot helping a BookStore admin on WhatsApp.\n"
        "Keep it natural, short, and helpful in 2 to 4 crisp lines MAX. Plain text only.\n"
        "Directly answer ONLY what the user just asked using the active error context below.\n"
        "Do NOT repeat the full original error, do NOT use a 'What/Why' template, and do NOT dump technical jargon, bullet lists, markdown, stack traces, secrets, or raw SQL.\n\n"
        f"--- BOOKSTORE SYSTEM CONTEXT ---\n{system_context}\n\n"
        f"--- ACTIVE ERROR SCREENSHOT TEXT ---\n{session.extracted_text}\n\n"
        f"--- LIVE READ-ONLY DIAGNOSTICS ---\n{session.diagnostics or 'None'}\n\n"
        f"--- RECENT CHAT ---\n{history_text}\n\n"
        f"User message: {question.strip()}"
    )

    raw_reply = await _call_chat_completions(
        [{"role": "user", "content": followup_prompt}],
        max_tokens=1536,
    )
    reply = enforce_short_reply(raw_reply, max_lines=4)

    session.add_turn("user", question.strip())
    session.add_turn("assistant", reply)
    save_session(sender, session)
    return reply
