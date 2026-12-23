"""Verification suite for the LangGraph + SqliteSaver BookStore WhatsApp assistant."""

import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import graph


class TestLangGraphWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_sessions.db"
        self.g = graph.build_graph(self.db_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_full_multiturn_isolation_close_and_restart(self) -> None:
        s1_thread = graph.make_thread_id("917708612319")
        s2_thread = graph.make_thread_id("919999999999")
        self.assertNotEqual(s1_thread, s2_thread)

        with patch.object(
            graph,
            "_call_chat_completions",
            new=AsyncMock(
                side_effect=[
                    "Error: Book 1 cannot be deleted.\nReason: Active rental exists in PostgreSQL.",
                    "You need to wait for the borrower to return Book 1 and clear any pending rent.",
                ]
            ),
        ) as mock_llm:
            # 0. Greeting fast-path -> instant reply, zero LLM calls
            r0 = asyncio.run(
                self.g.ainvoke(
                    {
                        "thread_id": s1_thread,
                        "sender_id": "917708612319",
                        "message_type": "text",
                        "incoming_text": "hey!",
                    },
                    config={"configurable": {"thread_id": s1_thread}},
                )
            )
            self.assertEqual(mock_llm.await_count, 0)
            self.assertIn("send a photo", r0["reply"].lower())

            # 1. First image -> What + Why in <= 4 lines, thread_id persisted
            r1 = asyncio.run(
                self.g.ainvoke(
                    {
                        "thread_id": s1_thread,
                        "sender_id": "917708612319",
                        "message_type": "image",
                        "incoming_text": None,
                        "image_bytes_or_path": "data:image/jpeg;base64,AAAA",
                        "mime_type": "image/jpeg",
                    },
                    config={"configurable": {"thread_id": s1_thread}},
                )
            )
            self.assertLessEqual(len(r1["reply"].splitlines()), 4)
            self.assertIn("active rental", r1["reply"].lower())

            # 2. Restart check: rebuild graph from the same SQLite file
            restarted_graph = graph.build_graph(self.db_path)
            r2 = asyncio.run(
                restarted_graph.ainvoke(
                    {
                        "thread_id": s1_thread,
                        "sender_id": "917708612319",
                        "message_type": "text",
                        "incoming_text": "what do I have to wait for?",
                    },
                    config={"configurable": {"thread_id": s1_thread}},
                )
            )
            self.assertIn("return book 1", r2["reply"].lower())
            self.assertLessEqual(len(r2["reply"].splitlines()), 4)

            # 3. Second sender is completely isolated (no LLM call, prompts for photo)
            calls_before_s2 = mock_llm.await_count
            r3 = asyncio.run(
                restarted_graph.ainvoke(
                    {
                        "thread_id": s2_thread,
                        "sender_id": "919999999999",
                        "message_type": "text",
                        "incoming_text": "What happened?",
                    },
                    config={"configurable": {"thread_id": s2_thread}},
                )
            )
            self.assertEqual(mock_llm.await_count, calls_before_s2)
            self.assertIn("send a photo", r3["reply"].lower())

            # 4. Closing message hits close_node, skips LLM, clears active_error_context
            calls_before_close = mock_llm.await_count
            r4 = asyncio.run(
                restarted_graph.ainvoke(
                    {
                        "thread_id": s1_thread,
                        "sender_id": "917708612319",
                        "message_type": "text",
                        "incoming_text": "ok thank you",
                    },
                    config={"configurable": {"thread_id": s1_thread}},
                )
            )
            self.assertEqual(mock_llm.await_count, calls_before_close)
            self.assertIsNone(r4["active_error_context"])
            self.assertTrue(r4["is_closed"])


if __name__ == "__main__":
    unittest.main()
