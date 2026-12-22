from collections import OrderedDict
import hashlib
import logging
import re
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response

from config import settings
from qwen import (
    answer_followup,
    clear_session,
    describe_image,
    get_cached_image_reply,
    normalize_sender,
    save_cached_image_reply,
)
from whatsapp import download_media, send_text_message, verify_webhook_signature

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Qwen-VL BookStore WhatsApp Explainer")

# Bounded in-memory caches for message ID and image SHA-256 deduplication (images only)
_PROCESSED_IDS: OrderedDict[str, None] = OrderedDict()
_PROCESSED_SHA256: OrderedDict[str, str] = OrderedDict()
_MAX_CACHE_SIZE = 1000
_RESET_COMMANDS = {"reset", "clear"}
_CLOSING_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|alright|great|cool|perfect|fine|sure|yep|yeah)\s+)*"
    r"(?:thank\s*you(?:\s+(?:so\s+much|very\s+much))?|thanks(?:\s+a\s+lot)?|thx|ty|"
    r"got\s+it|understood|done|all\s+good|no\s+more\s+questions|that'?s\s+(?:all|it)|"
    r"good\s*bye|bye(?:\s+bye)?|see\s+you)$",
    re.IGNORECASE,
)


def is_closing_message(text: str) -> bool:
    """Detect short, natural closing/ending messages (case-insensitive, punctuation-tolerant)."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s']", " ", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned) > 40:
        return False
    return bool(_CLOSING_RE.match(cleaned))


def _is_duplicate_id(message_id: str) -> bool:
    if message_id in _PROCESSED_IDS:
        return True
    _PROCESSED_IDS[message_id] = None
    if len(_PROCESSED_IDS) > _MAX_CACHE_SIZE:
        _PROCESSED_IDS.popitem(last=False)
    return False


def _record_sha256(digest: str, reply: str) -> None:
    _PROCESSED_SHA256[digest] = reply
    if len(_PROCESSED_SHA256) > _MAX_CACHE_SIZE:
        _PROCESSED_SHA256.popitem(last=False)


async def _safe_send(sender: str, text: str) -> None:
    """Send a WhatsApp reply without crashing background tasks on Graph API errors (e.g. #131030)."""
    try:
        await send_text_message(sender, text)
    except Exception as exc:
        logger.error("Failed sending WhatsApp reply to %s: %s", sender, exc)


async def _process_image_message(
    sender: str,
    media_id: str,
    caption: str | None,
    payload_sha256: str | None = None,
) -> None:
    """Download image from WhatsApp, deduplicate by persistent SQLite SHA-256 cache, explain, and reply."""
    norm_sender = normalize_sender(sender)
    try:
        cached = _PROCESSED_SHA256.get(payload_sha256) if payload_sha256 else None
        if not cached and payload_sha256:
            cached = get_cached_image_reply(payload_sha256)
        if cached:
            logger.info("[CACHE HIT] sender=%s sha256=%s", norm_sender, payload_sha256[:12])
            await _safe_send(norm_sender, cached)
            return

        image_bytes, mime_type = await download_media(media_id)
        digest = payload_sha256 or hashlib.sha256(image_bytes).hexdigest()

        cached = _PROCESSED_SHA256.get(digest) or get_cached_image_reply(digest)
        if cached:
            logger.info("[CACHE HIT] sender=%s sha256=%s", norm_sender, digest[:12])
            await _safe_send(norm_sender, cached)
            return

        explanation = await describe_image(image_bytes, mime_type, caption, sender=norm_sender)
        _record_sha256(digest, explanation)
        save_cached_image_reply(digest, explanation)
        await _safe_send(norm_sender, explanation)
        logger.info("Replied to %s with short BookStore explanation.", norm_sender)
    except Exception as exc:
        logger.exception("Failed processing image %s from %s: %s", media_id, norm_sender, exc)
        await _safe_send(
            norm_sender,
            "Sorry, I could not process your image right now. Please try again later.",
        )


async def _process_text_message(sender: str, text: str) -> None:
    """Handle reset/closing commands or answer a follow-up question using persisted per-sender session memory."""
    norm_sender = normalize_sender(sender)
    try:
        if text.strip().lower() in _RESET_COMMANDS:
            clear_session(norm_sender)
            logger.info("[SESSION] sender=%s cleared=True type=text", norm_sender)
            await _safe_send(norm_sender, "Session cleared. Send a new error screenshot whenever you're ready.")
            return

        if is_closing_message(text):
            clear_session(norm_sender)
            logger.info("[SESSION] sender=%s closed=True type=text", norm_sender)
            await _safe_send(norm_sender, "You're welcome! Send another screenshot anytime if you need help.")
            return

        reply = await answer_followup(norm_sender, text)
        await _safe_send(norm_sender, reply)
        logger.info("Replied to %s follow-up question.", norm_sender)
    except Exception as exc:
        logger.exception("Failed processing text follow-up from %s: %s", norm_sender, exc)
        await _safe_send(
            norm_sender,
            "Sorry, I could not answer your question right now. Please try again.",
        )


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    if hub_mode == "subscribe" and hub_verify_token == settings.whatsapp_verify_token:
        return Response(content=hub_challenge or "", media_type="text/plain")
    raise HTTPException(status_code=403, detail="Webhook verification failed")


@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks) -> dict[str, str]:
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_webhook_signature(raw_body, signature):
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    payload = await request.json()
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for message in value.get("messages", []):
                msg_id = message.get("id")
                raw_sender = message.get("from")
                msg_type = message.get("type")

                if not msg_id or not raw_sender or _is_duplicate_id(msg_id):
                    continue

                sender = normalize_sender(raw_sender)
                if not settings.is_admin_allowed(sender):
                    logger.warning("Unauthorized sender blocked: %s", sender)
                    background_tasks.add_task(
                        _safe_send,
                        sender,
                        "Access denied: your WhatsApp number is not authorized for BookStore admin diagnostics.",
                    )
                    continue

                if msg_type == "image":
                    image_info = message.get("image", {})
                    media_id = image_info.get("id")
                    caption = image_info.get("caption")
                    sha256_hash = image_info.get("sha256")
                    if media_id:
                        background_tasks.add_task(
                            _process_image_message, sender, media_id, caption, sha256_hash
                        )
                elif msg_type == "text":
                    body = message.get("text", {}).get("body", "").strip()
                    if body:
                        background_tasks.add_task(_process_text_message, sender, body)

    return {"status": "ok"}
