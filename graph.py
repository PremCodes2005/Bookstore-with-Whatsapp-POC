"""Pure-Python LangGraph-style stateful workflow (zero orjson / Smart App Control safe)."""

from __future__ import annotations

import base64
from contextlib import closing
import hashlib
import json
import logging
from pathlib import Path
import re
import sqlite3
import threading
import time
from typing import Any, Awaitable, Callable, Literal, TypedDict

from config import settings
from issue_client import investigate_issue, log_support_issue, search_books
from qwen import (
    _call_chat_completions,
    enforce_short_reply,
    extract_book_id,
    fetch_book_diagnostics,
    get_cached_error_reply,
    normalize_error_key,
    normalize_sender,
    save_cached_error_reply,
)

logger = logging.getLogger(__name__)

SESSION_DB_PATH = Path(__file__).resolve().parent / "sessions.db"
MAX_HISTORY_TURNS = 8
_END = "__end__"

_GREETING_RE = re.compile(
    r"^(?:hi+|hey+|hello+|yo+|sup|hola|namaste|good\s+(?:morning|afternoon|evening))(?:\s+there|\s+bot|\s+team)?$",
    re.IGNORECASE,
)

_CLOSING_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|great|cool|perfect|fine|sure|yep|yeah)\s+)*"
    r"(?:thank\s*you(?:\s+(?:so\s+much|very\s+much))?|thanks(?:\s+a\s+lot)?|thx|ty|"
    r"got\s+it|understood|done|all\s+good|no\s+more\s+questions|that'?s\s+(?:all|it)|"
    r"good\s*bye|bye(?:\s+bye)?|see\s+you|reset|clear)$",
    re.IGNORECASE,
)


def is_greeting(text: str | None) -> bool:
    if not text:
        return False
    cleaned = re.sub(r"[^a-zA-Z0-9\s']", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) > 30:
        return False
    return bool(_GREETING_RE.match(cleaned))


class GraphState(TypedDict, total=False):
    thread_id: str
    sender_id: str
    message_type: Literal["image", "text"]
    incoming_text: str | None
    image_bytes_or_path: str | None
    mime_type: str | None
    active_error_context: dict | None
    messages: list[dict[str, str]]
    is_closed: bool
    route: str
    reply: str


class PureSqliteCheckpointer:
    """Pure-Python SQLite checkpointer using stdlib sqlite3 + json (no orjson/Rust DLLs)."""

    def __init__(self, db_path: Path | str = SESSION_DB_PATH) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with closing(sqlite3.connect(self.db_path, check_same_thread=False)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_checkpoints (
                    thread_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def load(self, thread_id: str) -> dict[str, Any]:
        with self._lock, closing(sqlite3.connect(self.db_path, check_same_thread=False)) as conn:
            row = conn.execute(
                "SELECT state_json FROM graph_checkpoints WHERE thread_id = ?",
                (thread_id,),
            ).fetchone()
            return json.loads(row[0]) if row else {}

    def save(self, thread_id: str, state: dict[str, Any]) -> None:
        # Never persist base64 image payloads in checkpoints
        persisted = {k: v for k, v in state.items() if k != "image_bytes_or_path"}
        with self._lock, closing(sqlite3.connect(self.db_path, check_same_thread=False)) as conn:
            conn.execute(
                """
                INSERT INTO graph_checkpoints (thread_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (thread_id, json.dumps(persisted), time.time()),
            )
            conn.commit()


class CompiledStateGraph:
    """Lightweight async StateGraph runner with LangGraph-compatible ainvoke(state, config)."""

    def __init__(
        self,
        nodes: dict[str, Callable[[GraphState], Any]],
        entry_point: str,
        router_fn: Callable[[GraphState], str],
        route_map: dict[str, str],
        checkpointer: PureSqliteCheckpointer,
    ) -> None:
        self._nodes = nodes
        self._entry_point = entry_point
        self._router_fn = router_fn
        self._route_map = route_map
        self._checkpointer = checkpointer

    async def ainvoke(
        self,
        input_state: GraphState,
        config: dict[str, Any] | None = None,
    ) -> GraphState:
        thread_id = (
            (config or {}).get("configurable", {}).get("thread_id")
            or input_state.get("thread_id")
            or "default"
        )
        state: GraphState = {**self._checkpointer.load(thread_id), **input_state, "thread_id": thread_id}
        t0 = time.perf_counter()

        entry_fn = self._nodes[self._entry_point]
        update = entry_fn(state)
        if isinstance(update, Awaitable):
            update = await update
        if update:
            state.update(update)

        next_key = self._router_fn(state)
        next_node = self._route_map.get(next_key, _END)
        if next_node != _END:
            node_fn = self._nodes[next_node]
            update = node_fn(state)
            if isinstance(update, Awaitable):
                update = await update
            if update:
                state.update(update)

        self._checkpointer.save(thread_id, state)
        elapsed = time.perf_counter() - t0
        logger.info(
            "[TURN] thread_id=%s route=%s cache=%s elapsed=%.2fs has_context=%s closed=%s",
            thread_id,
            state.get("route", ""),
            state.get("cache_status", "NONE"),
            elapsed,
            bool(state.get("active_error_context")),
            bool(state.get("is_closed")),
        )
        return state


def make_thread_id(sender_id: str) -> str:
    """Deterministic per-sender thread_id: wa_<sha256_prefix>."""
    norm = normalize_sender(sender_id)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    return f"wa_{digest}"


def is_closing_or_reset(text: str | None) -> bool:
    if not text:
        return False
    cleaned = re.sub(r"[^a-zA-Z0-9\s']", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) > 40:
        return False
    return bool(_CLOSING_RE.match(cleaned))


def retrieve_relevant_rules(query: str) -> str:
    """Lightweight keyword retriever over BOOKSTORE_SYSTEM_CONTEXT.md."""
    path = Path(settings.bookstore_context_path)
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"(?=^###?\s+|\n\d+\.\s+\*\*)", text, flags=re.MULTILINE)
    q_words = {w for w in re.findall(r"[a-z0-9]{3,}", (query or "").lower())}
    if not q_words:
        marker = "## 4. Error-to-Layman Mapping"
        return (text[text.index(marker):] if marker in text else text)[:1400].strip()

    scored: list[tuple[int, str]] = []
    for sec in sections:
        s = sec.strip()
        if not s:
            continue
        s_lower = s.lower()
        score = sum(1 for w in q_words if w in s_lower)
        if score > 0:
            scored.append((score, s))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        marker = "## 4. Error-to-Layman Mapping"
        return (text[text.index(marker):] if marker in text else text)[:1200].strip()

    return "\n\n".join(s for _, s in scored[:3])[:1400].strip()


def _append_turns(history: list[dict[str, str]] | None, user_text: str, reply: str) -> list[dict[str, str]]:
    updated = list(history or [])
    updated.append({"role": "user", "content": user_text})
    updated.append({"role": "assistant", "content": reply})
    return updated[-MAX_HISTORY_TURNS:]


def router_node(state: GraphState) -> dict:
    msg_type = state.get("message_type", "text")
    incoming_text = state.get("incoming_text") or ""
    has_context = bool(state.get("active_error_context"))
    is_closed = bool(state.get("is_closed"))

    if msg_type == "text" and is_closing_or_reset(incoming_text):
        route = "close_node"
    elif msg_type == "text" and is_greeting(incoming_text):
        route = "greeting_node"
    elif msg_type == "image":
        route = "image_analysis_node"
    elif has_context and not is_closed:
        route = "followup_chat_node"
    else:
        route = "followup_chat_node"

    logger.info(
        "[GRAPH] thread_id=%s sender=%s route=%s has_context=%s closed=%s",
        state.get("thread_id", ""),
        state.get("sender_id", ""),
        route,
        has_context,
        is_closed,
    )
    return {"route": route, "cache_status": "NONE"}


def greeting_node(state: GraphState) -> dict:
    """Instant friendly greeting with zero LLM calls."""
    return {
        "reply": "Hey! Send a photo of the BookStore error you're seeing and I'll explain what happened.",
        "cache_status": "SKIP",
    }


def _select_route(state: GraphState) -> str:
    return state.get("route", "prompt_for_image_node")


def close_node(state: GraphState) -> dict:
    """Close session politely without calling Qwen-VL or re-analyzing errors."""
    return {
        "reply": "You're welcome! Send another screenshot anytime if you need help.",
        "active_error_context": None,
        "messages": [],
        "is_closed": True,
        "image_bytes_or_path": None,
    }


def prompt_for_image_node(state: GraphState) -> dict:
    return {
        "reply": "Please send a photo of the BookStore error first.\nOnce I see it, I can explain what happened and answer follow-ups.",
    }


async def image_analysis_node(state: GraphState) -> dict:
    """Analyze the phone screenshot with Qwen-VL grounded in retrieved BookStore rules."""
    img_ref = state.get("image_bytes_or_path") or ""
    mime_type = state.get("mime_type") or "image/jpeg"
    caption = (state.get("incoming_text") or "").strip()

    if img_ref.startswith("data:"):
        data_uri = img_ref
    else:
        img_bytes = Path(img_ref).read_bytes()
        data_uri = f"data:{mime_type};base64,{base64.b64encode(img_bytes).decode('utf-8')}"

    rules = retrieve_relevant_rules(caption or "error invalid login delete rental isbn jwt report")
    prompt = (
        "Read the error in this BookStore screenshot. Do NOT describe the image, colors, or layout.\n"
        "If the photo is too blurry, glary, or cropped to read, output:\n"
        "Error: Photo is too blurry to read.\n"
        "Reason: Please send a clearer, closer shot without glare.\n\n"
        "Otherwise output EXACTLY 2 short lines in plain English (What + Why only):\n"
        "Error: <what the error is in one short line>\n"
        "Reason: <why it is happening in one short line>\n"
        "No fix steps, no bullets, no markdown, no stack traces, no secrets.\n\n"
        f"BookStore rules:\n{rules}"
    )
    if caption:
        prompt += f"\nAdmin caption: {caption}"

    raw_reply = await _call_chat_completions(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_uri}},
                ],
            }
        ],
        max_tokens=1024,
        node_name="image_analysis_node",
    )
    reply = enforce_short_reply(raw_reply, max_lines=4)
    error_key = normalize_error_key(reply)
    cache_status = "MISS"
    if error_key:
        cached_err = get_cached_error_reply(error_key)
        if cached_err:
            logger.info("[CACHE HIT - SEMANTIC] key=%r", error_key)
            reply = cached_err
            cache_status = "SEMANTIC"
        else:
            logger.info("[CACHE MISS] key=%r", error_key)
            save_cached_error_reply(error_key, reply)
    book_id = extract_book_id(f"{caption}\n{reply}")
    diagnostics = await fetch_book_diagnostics(book_id) if book_id is not None else None
    matched_books = await search_books(caption or reply, limit=5) if book_id is None else []

    # Run read-only DB + codebase investigation and log the triaged ticket to the dashboard
    combined_text = f"{caption}\n{reply}"
    investigation = await investigate_issue(
        combined_text,
        book_id=book_id,
    )
    likely_category = (investigation or {}).get("likelyCategory") or "NON_CLARIFICATION"
    root_summary = (investigation or {}).get("rootCauseSummary") or reply.replace("\n", " ")
    evidence_list = (investigation or {}).get("evidence") or []
    snapshot = "\n".join(evidence_list) if evidence_list else (json.dumps(diagnostics) if diagnostics else None)

    title_line = reply.splitlines()[0].replace("Error:", "").strip() if reply else "WhatsApp Error Report"
    await log_support_issue(
        reporter_id=state.get("sender_id") or "whatsapp-user",
        title=(title_line or "WhatsApp Error Report")[:200],
        category=likely_category,
        overall_summary=root_summary[:600],
        source="WHATSAPP",
        related_entity_type="BOOK" if book_id is not None else None,
        related_entity_id=str(book_id) if book_id is not None else None,
        diagnostic_snapshot=snapshot,
    )
    if likely_category == "ESCALATION":
        reply = enforce_short_reply(
            f"{reply}\nLogged to Issues Dashboard as Escalation for backend review.",
            max_lines=5,
        )

    active_ctx = {
        "extracted_text": reply,
        "book_id": book_id,
        "diagnostics": diagnostics,
        "matched_books": matched_books,
        "investigation": investigation,
        "matched_rule": rules[:300],
    }
    user_label = caption or "[Sent error screenshot]"
    return {
        "reply": reply,
        "active_error_context": active_ctx,
        "is_closed": False,
        "cache_status": cache_status,
        "image_bytes_or_path": None,
        "messages": _append_turns(state.get("messages"), user_label, reply),
    }


async def followup_chat_node(state: GraphState) -> dict:
    """Answer any BookStore text query or follow-up using live catalogue data, diagnostics, and docs."""
    question = (state.get("incoming_text") or "").strip()
    ctx = state.get("active_error_context") or {}
    rules = retrieve_relevant_rules(f"{question} {ctx.get('extracted_text', '')}")
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in (state.get("messages") or [])[-6:]
    )

    book_id = extract_book_id(question) or ctx.get("book_id")
    diagnostics = await fetch_book_diagnostics(book_id) if book_id is not None else ctx.get("diagnostics")
    live_books = await search_books(question, limit=8)
    books_summary = (
        "; ".join(
            f"ID {b.get('id')}: \"{b.get('title')}\" by {b.get('author')} "
            f"(qty={b.get('quantity')}, price=₹{b.get('price')}, isbn={b.get('isbn')})"
            for b in live_books
        )
        if live_books
        else "No matching books found in the live BookStore catalogue."
    )

    prompt = (
        "You are a concise, factual BookStore assistant on WhatsApp.\n"
        "Answer ONLY what the user asked in 2 to 4 short, crisp lines MAX. Plain text only.\n"
        "Ground every fact strictly in the Live BookStore catalogue, Live diagnostics, and BookStore rules below.\n"
        "If a book is not in the live catalogue, say it is NOT in the catalogue. NEVER guess or claim active rentals unless diagnostics confirm it.\n"
        "Do NOT repeat templates, bullets, markdown, internal reasoning, or secrets.\n\n"
        f"Live BookStore catalogue matches: {books_summary}\n"
        f"Live diagnostics: {diagnostics or 'None'}\n"
        f"Active error context: {ctx.get('extracted_text') or 'None'}\n"
        f"BookStore rules:\n{rules}\n"
        f"Recent chat:\n{history_text}\n\n"
        f"User question: {question}"
    )
    raw_reply = await _call_chat_completions(
        [{"role": "user", "content": prompt}],
        max_tokens=1024,
        node_name="followup_chat_node",
    )
    reply = enforce_short_reply(raw_reply, max_lines=4)

    # Log escalations, clarifications, and follow-up issue updates to the BookStore Issues API (Swagger: POST /api/admin/issues)
    q_lower = question.lower()
    should_log = any(
        kw in q_lower
        for kw in (
            "escalat", "clarif", "follow up", "followup", "follow-up",
            "issue", "error", "bug", "ticket", "report", "delete", "cannot", "can't", "failed",
        )
    )
    if should_log:
        investigation = await investigate_issue(
            f"{question}\n{reply}",
            book_id=book_id,
        )
        category = (investigation or {}).get("likelyCategory") or (
            "ESCALATION" if "escalat" in q_lower else "CLARIFICATION"
        )
        if "escalat" in q_lower:
            category = "ESCALATION"
        summary = (investigation or {}).get("rootCauseSummary") or reply.replace("\n", " ")
        evidence = (investigation or {}).get("evidence") or []
        await log_support_issue(
            reporter_id=state.get("sender_id") or "whatsapp-user",
            title=question[:200],
            category=category,
            overall_summary=summary[:600],
            source="WHATSAPP",
            related_entity_type="BOOK" if book_id is not None else None,
            related_entity_id=str(book_id) if book_id is not None else None,
            diagnostic_snapshot="\n".join(evidence) if evidence else None,
        )

    return {
        "reply": reply,
        "messages": _append_turns(state.get("messages"), question, reply),
    }


def build_graph(db_path: Path | str = SESSION_DB_PATH) -> CompiledStateGraph:
    """Compile the pure-Python StateGraph with durable SQLite checkpointing."""
    checkpointer = PureSqliteCheckpointer(db_path)
    return CompiledStateGraph(
        nodes={
            "router_node": router_node,
            "greeting_node": greeting_node,
            "close_node": close_node,
            "image_analysis_node": image_analysis_node,
            "followup_chat_node": followup_chat_node,
            "prompt_for_image_node": prompt_for_image_node,
        },
        entry_point="router_node",
        router_fn=_select_route,
        route_map={
            "greeting_node": "greeting_node",
            "close_node": "close_node",
            "image_analysis_node": "image_analysis_node",
            "followup_chat_node": "followup_chat_node",
            "prompt_for_image_node": "prompt_for_image_node",
        },
        checkpointer=checkpointer,
    )


bookstore_graph = build_graph()
