"""Client helper to call BookStore read-only diagnostics and log support issues."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from config import settings

logger = logging.getLogger(__name__)


def _auth_headers() -> dict[str, str]:
    token = (getattr(settings, "bookstore_admin_jwt", "") or "").strip().strip('"').strip("'")
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    if not token:
        return {"Content-Type": "application/json"}
    return {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }


def _base_url() -> str:
    return (getattr(settings, "bookstore_api_base_url", "http://localhost:8080") or "http://localhost:8080").rstrip("/")


async def investigate_issue(
    description: str,
    *,
    http_method: str | None = None,
    route: str | None = None,
    http_status: int | None = None,
    error_code: str | None = None,
    exception_class: str | None = None,
    book_id: int | None = None,
    rental_id: int | None = None,
    invoice_id: int | None = None,
) -> dict[str, Any] | None:
    """Call POST /api/admin/diagnostics/investigate (read-only DB + codebase check)."""
    url = f"{_base_url()}/api/admin/diagnostics/investigate"
    payload = {
        "description": description,
        "httpMethod": http_method,
        "route": route,
        "httpStatus": http_status,
        "errorCode": error_code,
        "exceptionClass": exception_class,
        "bookId": book_id,
        "rentalId": rental_id,
        "invoiceId": invoice_id,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(url, json=payload, headers=_auth_headers())
            if resp.status_code == 200:
                return resp.json()
            logger.warning("Diagnostics investigate returned %s: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        logger.warning("Diagnostics investigate failed: %s", exc)
    return None


async def search_books(query: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    """Call public read-only GET /api/books to check live BookStore catalogue state."""
    url = f"{_base_url()}/api/books"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                logger.warning("GET /api/books returned %s", resp.status_code)
                return []
            books = resp.json()
            if not isinstance(books, list):
                return []
            if not query or not query.strip():
                return books[:limit]
            q = query.strip().lower()
            words = [w for w in q.split() if len(w) >= 2]
            exact = [
                b for b in books
                if q in str(b.get("title") or "").lower()
                or q in str(b.get("author") or "").lower()
                or q in str(b.get("isbn") or "").lower()
            ]
            if exact:
                return exact[:limit]
            if words:
                scored: list[tuple[int, dict[str, Any]]] = []
                for b in books:
                    hay = f"{b.get('title') or ''} {b.get('author') or ''} {b.get('isbn') or ''}".lower()
                    score = sum(1 for w in words if w in hay)
                    if score > 0:
                        scored.append((score, b))
                scored.sort(key=lambda item: item[0], reverse=True)
                return [b for _, b in scored[:limit]]
            return []
    except Exception as exc:
        logger.warning("GET /api/books failed: %s", exc)
    return []


async def log_support_issue(
    *,
    reporter_id: str,
    title: str,
    category: str,
    overall_summary: str,
    source: str = "WHATSAPP",
    http_status: int | None = None,
    error_code: str | None = None,
    related_entity_type: str | None = None,
    related_entity_id: str | None = None,
    diagnostic_snapshot: str | None = None,
    external_message_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any] | None:
    """Call POST /api/admin/issues to persist a triaged issue in PostgreSQL (idempotent by externalMessageId)."""
    url = f"{_base_url()}/api/admin/issues"
    payload = {
        "source": source,
        "reporterId": reporter_id,
        "title": title[:200],
        "category": category,
        "status": "OPEN",
        "overallSummary": overall_summary[:600],
        "httpStatus": http_status,
        "errorCode": error_code,
        "relatedEntityType": related_entity_type,
        "relatedEntityId": related_entity_id,
        "diagnosticSnapshot": diagnostic_snapshot,
        "externalMessageId": external_message_id[:160] if external_message_id else None,
        "sessionId": session_id[:120] if session_id else None,
    }
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(url, json=payload, headers=_auth_headers())
                if resp.status_code in (200, 201):
                    return resp.json()
                logger.warning("Log support issue returned %s: %s", resp.status_code, resp.text[:200])
                if resp.status_code < 500:
                    return None
        except Exception as exc:
            logger.warning("Log support issue attempt %d failed: %s", attempt + 1, exc)
    return None


async def get_support_issue(issue_id: int) -> dict[str, Any] | None:
    """Call GET /api/admin/issues/{id} to inspect the live status of an existing issue."""
    url = f"{_base_url()}/api/admin/issues/{issue_id}"
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(url, headers=_auth_headers())
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Get support issue %s returned %s", issue_id, resp.status_code)
                if resp.status_code < 500:
                    return None
        except Exception as exc:
            logger.warning("Get support issue %s attempt %d failed: %s", issue_id, attempt + 1, exc)
    return None


async def update_support_issue(
    issue_id: int,
    *,
    overall_summary: str | None = None,
    category: str | None = None,
    status: str | None = None,
) -> dict[str, Any] | None:
    """Call PATCH /api/admin/issues/{id} to append follow-up context or update category/status."""
    url = f"{_base_url()}/api/admin/issues/{issue_id}"
    payload: dict[str, Any] = {}
    if overall_summary:
        payload["overallSummary"] = overall_summary[:600]
    if category:
        payload["category"] = category
    if status:
        payload["status"] = status
    if not payload:
        return None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.patch(url, json=payload, headers=_auth_headers())
                if resp.status_code == 200:
                    return resp.json()
                logger.warning("Update support issue %s returned %s: %s", issue_id, resp.status_code, resp.text[:200])
                if resp.status_code < 500:
                    return None
        except Exception as exc:
            logger.warning("Update support issue %s attempt %d failed: %s", issue_id, attempt + 1, exc)
    return None
