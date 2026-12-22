"""Verification suite for SQLite-backed multi-turn WhatsApp BookStore assistant."""

import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

import main
import qwen
from config import settings


def _image_payload(msg_id: str, sender: str, media_id: str, sha256: str, caption: str = "") -> dict:
    image = {"id": media_id, "mime_type": "image/jpeg", "sha256": sha256}
    if caption:
        image["caption"] = caption
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "waba-test",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {"id": msg_id, "from": sender, "type": "image", "image": image}
                            ]
                        },
                    }
                ],
            }
        ],
    }


def _text_payload(msg_id: str, sender: str, body: str) -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "waba-test",
                "changes": [
                    {
                        "field": "messages",
                        "value": {
                            "messages": [
                                {"id": msg_id, "from": sender, "type": "text", "text": {"body": body}}
                            ]
                        },
                    }
                ],
            }
        ],
    }


class TestMultiTurnSQLiteFlow(unittest.TestCase):
    def setUp(self) -> None:
        main._PROCESSED_IDS.clear()
        main._PROCESSED_SHA256.clear()
        qwen.clear_session("917708612319")
        qwen.clear_session("919999999999")
        settings.whatsapp_app_secret = ""
        settings.whatsapp_admin_allowlist = ""
        self.client = TestClient(main.app)

    def test_five_turn_continuity_and_isolation(self) -> None:
        with (
            patch.object(main, "download_media", new=AsyncMock(return_value=(b"img", "image/jpeg"))),
            patch.object(
                qwen,
                "_call_chat_completions",
                new=AsyncMock(
                    side_effect=[
                        # Turn 1 image: OCR + explanation
                        "DELETE /api/books/1 -> active rental exists",
                        "Deleting Book 1 failed because it is currently rented.\nPostgreSQL blocks deletion while active rentals exist.",
                        # Turn 2 text follow-up
                        "Wait for the borrower to return Book 1 and clear any pending rent.",
                        # Turn 3 second image: OCR + explanation
                        "Zoomed view: Rental #9 status ACTIVE for Book 1",
                        "This is the same Book 1 issue showing active Rental 9.\nClear Rental 9 first before deleting Book 1.",
                    ]
                ),
            ) as mock_llm,
            patch.object(main, "send_text_message", new=AsyncMock(return_value={})) as mock_send,
        ):
            # Turn 1: First image
            r1 = self.client.post("/webhook", json=_image_payload("m1", "917708612319", "med1", "sha-1"))
            self.assertEqual(r1.status_code, 200)
            reply1 = mock_send.await_args_list[0].args[1]
            self.assertLessEqual(len(reply1.splitlines()), 4)
            self.assertIsNotNone(qwen.get_session("917708612319"))

            # Turn 2: Follow-up text
            r2 = self.client.post(
                "/webhook", json=_text_payload("t1", "917708612319", "so what do I have to wait for?")
            )
            self.assertEqual(r2.status_code, 200)
            reply2 = mock_send.await_args_list[1].args[1]
            self.assertLessEqual(len(reply2.splitlines()), 4)
            self.assertIn("active rental exists", mock_llm.await_args_list[2].args[0][0]["content"])

            # Turn 3: Second image (follow-up screen) receives previous context
            r3 = self.client.post("/webhook", json=_image_payload("m2", "917708612319", "med2", "sha-2"))
            self.assertEqual(r3.status_code, 200)
            reply3 = mock_send.await_args_list[2].args[1]
            self.assertLessEqual(len(reply3.splitlines()), 4)
            self.assertIn("PREVIOUS ERROR CONTEXT", mock_llm.await_args_list[4].args[0][0]["content"])

            # Turn 4: Second sender is completely isolated
            r4 = self.client.post("/webhook", json=_text_payload("t2", "919999999999", "What happened?"))
            self.assertEqual(r4.status_code, 200)
            reply4 = mock_send.await_args_list[3].args[1]
            self.assertIn("send a photo", reply4.lower())
            self.assertNotIn("Book 1", reply4)

            # Turn 5: Sender 1 sends closing message -> skips LLM, clears active context
            llm_calls_before_close = mock_llm.await_count
            r5 = self.client.post("/webhook", json=_text_payload("t3", "917708612319", "ok thank you!"))
            self.assertEqual(r5.status_code, 200)
            self.assertEqual(mock_llm.await_count, llm_calls_before_close)
            self.assertIn("welcome", mock_send.await_args_list[4].args[1].lower())
            self.assertIsNone(qwen.get_session("917708612319"))

            # Turn 6: Subsequent text after closing does not leak closed error
            r6 = self.client.post("/webhook", json=_text_payload("t4", "917708612319", "What happened?"))
            self.assertEqual(r6.status_code, 200)
            self.assertIn("send a photo", mock_send.await_args_list[5].args[1].lower())
            self.assertNotIn("Book 1", mock_send.await_args_list[5].args[1])


if __name__ == "__main__":
    unittest.main()
