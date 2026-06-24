import json
import tempfile
import unittest
from pathlib import Path

import extract_codex_prompts as extractor


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class ExtractCodexPromptsTests(unittest.TestCase):
    def test_extracts_event_user_messages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "2026/06/24/rollout-test.jsonl"
            write_jsonl(
                session,
                [
                    {
                        "timestamp": "2026-06-24T10:00:00Z",
                        "type": "session_meta",
                        "payload": {"id": "session-1", "cwd": "/work"},
                    },
                    {
                        "timestamp": "2026-06-24T10:01:00Z",
                        "type": "event_msg",
                        "payload": {
                            "type": "user_message",
                            "message": "Build a GNN demo",
                            "images": [],
                            "local_images": ["plot.png"],
                            "text_elements": [],
                        },
                    },
                    {
                        "timestamp": "2026-06-24T10:01:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Build a GNN demo"}],
                        },
                    },
                ],
            )

            records = extractor.extract_prompts(root, record_source="auto")

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].prompt, "Build a GNN demo")
            self.assertEqual(records[0].source, "event_msg/user_message")
            self.assertEqual(records[0].local_image_count, 1)

    def test_falls_back_to_response_item_when_events_are_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "2026/06/24/rollout-test.jsonl"
            write_jsonl(
                session,
                [
                    {
                        "timestamp": "2026-06-24T10:01:01Z",
                        "type": "response_item",
                        "payload": {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Only response format"}],
                        },
                    },
                ],
            )

            records = extractor.extract_prompts(root, record_source="auto")

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].prompt, "Only response format")
            self.assertEqual(records[0].source, "response_item/message/user")

    def test_time_filter_is_inclusive(self) -> None:
        records = [
            extractor.PromptRecord(None, "a.jsonl", 1, "2026-06-23T23:59:59Z", 1, "event", None, "old"),
            extractor.PromptRecord(None, "a.jsonl", 2, "2026-06-24T00:00:00Z", 2, "event", None, "start"),
            extractor.PromptRecord(None, "a.jsonl", 3, "2026-06-24T23:59:59Z", 3, "event", None, "end"),
            extractor.PromptRecord(None, "a.jsonl", 4, "2026-06-25T00:00:00Z", 4, "event", None, "new"),
        ]

        filtered = extractor.apply_filters(
            records,
            since=extractor.parse_bound("2026-06-24", end_of_day=False),
            until=extractor.parse_bound("2026-06-24", end_of_day=True),
            topic_patterns=[],
            match_mode="any",
            topic_scope="prompt",
        )

        self.assertEqual([record.prompt for record in filtered], ["start", "end"])

    def test_topic_filter_prompt_scope(self) -> None:
        records = [
            extractor.PromptRecord(None, "a.jsonl", 1, "2026-06-24T10:00:00Z", 1, "event", None, "GNN notes"),
            extractor.PromptRecord(None, "a.jsonl", 2, "2026-06-24T10:01:00Z", 2, "event", None, "unrelated"),
        ]
        patterns = extractor.compile_topic_patterns(["gnn"], regex=False, ignore_case=True)

        filtered = extractor.apply_filters(
            records,
            since=None,
            until=None,
            topic_patterns=patterns,
            match_mode="any",
            topic_scope="prompt",
        )

        self.assertEqual([record.prompt for record in filtered], ["GNN notes"])

    def test_topic_filter_session_scope(self) -> None:
        records = [
            extractor.PromptRecord(None, "a.jsonl", 1, "2026-06-24T10:00:00Z", 1, "event", None, "GNN notes"),
            extractor.PromptRecord(None, "a.jsonl", 2, "2026-06-24T10:01:00Z", 2, "event", None, "follow-up"),
            extractor.PromptRecord(None, "b.jsonl", 1, "2026-06-24T10:02:00Z", 1, "event", None, "other"),
        ]
        patterns = extractor.compile_topic_patterns(["gnn"], regex=False, ignore_case=True)

        filtered = extractor.apply_filters(
            records,
            since=None,
            until=None,
            topic_patterns=patterns,
            match_mode="any",
            topic_scope="session",
        )

        self.assertEqual([record.prompt for record in filtered], ["GNN notes", "follow-up"])


if __name__ == "__main__":
    unittest.main()
