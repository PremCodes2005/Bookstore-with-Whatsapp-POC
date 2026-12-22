import hashlib
import hmac
import logging
import httpx

from config import settings

logger = logging.getLogger(__name__)


def verify_webhook_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Validate Meta X-Hub-Signature-256 header if WHATSAPP_APP_SECRET is set."""
    if not settings.whatsapp_app_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(
        settings.whatsapp_app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    received = signature_header.removeprefix("sha256=")
    return hmac.compare_digest(expected, received)


async def download_media(media_id: str) -> tuple[bytes, str]:
    """Fetch media URL from Meta Graph API and download the binary content."""
    if not settings.whatsapp_access_token:
        raise RuntimeError("WHATSAPP_ACCESS_TOKEN is not configured.")

    headers = {"Authorization": f"Bearer {settings.whatsapp_access_token}"}
    meta_url = f"https://graph.facebook.com/{settings.whatsapp_api_version}/{media_id}"

    async with httpx.AsyncClient(timeout=30.0) as client:
        meta_resp = await client.get(meta_url, headers=headers)
        meta_resp.raise_for_status()
        meta_data = meta_resp.json()

        download_url = meta_data.get("url")
        mime_type = meta_data.get("mime_type", "image/jpeg")
        if not download_url:
            raise RuntimeError(f"No download URL in media metadata: {meta_data}")

        file_resp = await client.get(download_url, headers=headers)
        file_resp.raise_for_status()
        return file_resp.content, mime_type


async def send_text_message(to_number: str, text: str) -> dict:
    """Send a text message back to a WhatsApp user via Meta Cloud API."""
    if not settings.whatsapp_access_token or not settings.whatsapp_phone_number_id:
        raise RuntimeError("WhatsApp credentials are not configured.")

    url = (
        f"https://graph.facebook.com/{settings.whatsapp_api_version}/"
        f"{settings.whatsapp_phone_number_id}/messages"
    )
    headers = {
        "Authorization": f"Bearer {settings.whatsapp_access_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to_number,
        "type": "text",
        "text": {"body": text[:4096]},
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.is_error:
            logger.error("WhatsApp API error %s: %s", resp.status_code, resp.text)
        resp.raise_for_status()
        return resp.json()
