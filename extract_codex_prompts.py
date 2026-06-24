#!/usr/bin/env python3
"""Extract raw user prompts from Codex session JSONL files.

The extractor is deterministic: it reads local session logs, sorts records by
file path and line number, and applies only explicit timestamp and lexical
topic filters. It does not call an LLM or remote service.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Iterable, Iterator, Sequence


DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class PromptRecord:
    session_id: str | None
    session_file: str
    line_number: int
    timestamp: str | None
    prompt_index: int
    source: str
    cwd: str | None
    prompt: str
    image_count: int = 0
    local_image_count: int = 0
    text_element_count: int = 0


def parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_bound(value: str | None, *, end_of_day: bool) -> datetime | None:
    if value is None:
        return None
    cleaned = value.strip()
    if DATE_ONLY_RE.match(cleaned):
        day = date.fromisoformat(cleaned)
        clock = time.max if end_of_day else time.min
        return datetime.combine(day, clock, tzinfo=timezone.utc)
    parsed = parse_timestamp(cleaned)
    if parsed is None:
        raise ValueError(f"Could not parse timestamp bound: {value!r}")
    return parsed


def iter_session_files(session_root: Path) -> Iterator[Path]:
    if session_root.is_file():
        yield session_root
        return
    yield from sorted(session_root.rglob("*.jsonl"))


def text_from_response_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            item_type = item.get("type")
            text = item.get("text")
            if item_type in {"input_text", "text"} and isinstance(text, str):
                parts.append(text)
    return "\n".join(part for part in parts if part)


def read_jsonl(path: Path) -> Iterator[tuple[int, dict]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSONL: {exc}") from exc
            if isinstance(value, dict):
                yield line_number, value


def extract_from_file(path: Path, *, record_source: str) -> list[PromptRecord]:
    session_id: str | None = None
    cwd: str | None = None
    event_records: list[PromptRecord] = []
    response_records: list[PromptRecord] = []

    for line_number, obj in read_jsonl(path):
        payload = obj.get("payload")
        if not isinstance(payload, dict):
            continue

        if obj.get("type") == "session_meta":
            session_id = payload.get("id") if isinstance(payload.get("id"), str) else session_id
            cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else cwd
            continue

        timestamp = obj.get("timestamp")
        if not isinstance(timestamp, str):
            timestamp = payload.get("timestamp") if isinstance(payload.get("timestamp"), str) else None

        if obj.get("type") == "event_msg" and payload.get("type") == "user_message":
            message = payload.get("message")
            if isinstance(message, str):
                event_records.append(
                    PromptRecord(
                        session_id=session_id,
                        session_file=str(path),
                        line_number=line_number,
                        timestamp=timestamp,
                        prompt_index=len(event_records) + 1,
                        source="event_msg/user_message",
                        cwd=cwd,
                        prompt=message,
                        image_count=len(payload.get("images") or []),
                        local_image_count=len(payload.get("local_images") or []),
                        text_element_count=len(payload.get("text_elements") or []),
                    )
                )
            continue

        if (
            obj.get("type") == "response_item"
            and payload.get("type") == "message"
            and payload.get("role") == "user"
        ):
            message = text_from_response_content(payload.get("content"))
            if message:
                response_records.append(
                    PromptRecord(
                        session_id=session_id,
                        session_file=str(path),
                        line_number=line_number,
                        timestamp=timestamp,
                        prompt_index=len(response_records) + 1,
                        source="response_item/message/user",
                        cwd=cwd,
                        prompt=message,
                    )
                )

    if record_source == "event":
        return event_records
    if record_source == "response":
        return response_records
    if record_source == "auto":
        return event_records or response_records
    raise ValueError(f"Unsupported record source: {record_source}")


def extract_prompts(session_root: Path, *, record_source: str) -> list[PromptRecord]:
    records: list[PromptRecord] = []
    for path in iter_session_files(session_root.expanduser()):
        records.extend(extract_from_file(path, record_source=record_source))
    records.sort(key=lambda item: (item.timestamp or "", item.session_file, item.line_number))
    return records


def compile_topic_patterns(topics: Sequence[str], *, regex: bool, ignore_case: bool) -> list[re.Pattern[str]]:
    flags = re.IGNORECASE if ignore_case else 0
    patterns: list[re.Pattern[str]] = []
    for topic in topics:
        if not topic:
            continue
        pattern = topic if regex else re.escape(topic)
        patterns.append(re.compile(pattern, flags))
    return patterns


def prompt_matches(prompt: str, patterns: Sequence[re.Pattern[str]], *, match_mode: str) -> bool:
    if not patterns:
        return True
    matches = [pattern.search(prompt) is not None for pattern in patterns]
    if match_mode == "all":
        return all(matches)
    return any(matches)


def apply_filters(
    records: list[PromptRecord],
    *,
    since: datetime | None,
    until: datetime | None,
    topic_patterns: Sequence[re.Pattern[str]],
    match_mode: str,
    topic_scope: str,
) -> list[PromptRecord]:
    time_filtered: list[PromptRecord] = []
    for record in records:
        parsed = parse_timestamp(record.timestamp)
        if since and (parsed is None or parsed < since):
            continue
        if until and (parsed is None or parsed > until):
            continue
        time_filtered.append(record)

    if not topic_patterns:
        return time_filtered

    if topic_scope == "prompt":
        return [
            record
            for record in time_filtered
            if prompt_matches(record.prompt, topic_patterns, match_mode=match_mode)
        ]

    matching_sessions = {
        record.session_file
        for record in time_filtered
        if prompt_matches(record.prompt, topic_patterns, match_mode=match_mode)
    }
    return [record for record in time_filtered if record.session_file in matching_sessions]


def write_jsonl(records: Sequence[PromptRecord], output) -> None:
    for record in records:
        output.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")


def write_json(records: Sequence[PromptRecord], output) -> None:
    json.dump([asdict(record) for record in records], output, ensure_ascii=False, indent=2, sort_keys=True)
    output.write("\n")


def write_text(records: Sequence[PromptRecord], output) -> None:
    for index, record in enumerate(records, start=1):
        output.write(f"[{index}] {record.timestamp or 'unknown time'} {record.session_file}:{record.line_number}\n")
        output.write(record.prompt.rstrip() + "\n\n")


def write_markdown(records: Sequence[PromptRecord], output) -> None:
    for index, record in enumerate(records, start=1):
        output.write(f"## Prompt {index}\n\n")
        output.write(f"- Timestamp: `{record.timestamp or 'unknown'}`\n")
        output.write(f"- Session: `{record.session_file}`\n")
        output.write(f"- Line: `{record.line_number}`\n")
        output.write(f"- Source: `{record.source}`\n\n")
        output.write("```text\n")
        output.write(record.prompt.rstrip())
        output.write("\n```\n\n")


def write_records(records: Sequence[PromptRecord], *, output_format: str, output_path: Path | None) -> None:
    handle = output_path.open("w", encoding="utf-8") if output_path else sys.stdout
    try:
        if output_format == "jsonl":
            write_jsonl(records, handle)
        elif output_format == "json":
            write_json(records, handle)
        elif output_format == "text":
            write_text(records, handle)
        elif output_format == "markdown":
            write_markdown(records, handle)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")
    finally:
        if output_path:
            handle.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract user prompts from Codex ~/.codex/sessions JSONL files."
    )
    parser.add_argument(
        "--session-root",
        type=Path,
        default=Path("~/.codex/sessions"),
        help="Session directory or single .jsonl file. Default: ~/.codex/sessions",
    )
    parser.add_argument("--since", help="Include prompts at or after this UTC timestamp or YYYY-MM-DD.")
    parser.add_argument("--until", help="Include prompts at or before this UTC timestamp or YYYY-MM-DD.")
    parser.add_argument(
        "--topic",
        action="append",
        default=[],
        help="Lexical topic filter. Repeat for multiple topics, e.g. --topic GNN --topic graph.",
    )
    parser.add_argument(
        "--regex",
        action="store_true",
        help="Treat --topic values as regular expressions instead of literal text.",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Make topic matching case-sensitive. Default is case-insensitive.",
    )
    parser.add_argument(
        "--match-mode",
        choices=("any", "all"),
        default="any",
        help="When multiple topics are provided, require any or all to match. Default: any.",
    )
    parser.add_argument(
        "--topic-scope",
        choices=("prompt", "session"),
        default="prompt",
        help="Return only matching prompts, or all prompts in matching sessions. Default: prompt.",
    )
    parser.add_argument(
        "--record-source",
        choices=("auto", "event", "response"),
        default="auto",
        help=(
            "Which session records to extract. auto uses raw event_msg/user_message records "
            "when present and falls back to response_item user messages. Default: auto."
        ),
    )
    parser.add_argument(
        "--format",
        choices=("jsonl", "json", "text", "markdown"),
        default="jsonl",
        help="Output format. Default: jsonl.",
    )
    parser.add_argument("--output", type=Path, help="Write output to this file instead of stdout.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        since = parse_bound(args.since, end_of_day=False)
        until = parse_bound(args.until, end_of_day=True)
        topic_patterns = compile_topic_patterns(
            args.topic,
            regex=args.regex,
            ignore_case=not args.case_sensitive,
        )
        records = extract_prompts(args.session_root, record_source=args.record_source)
        records = apply_filters(
            records,
            since=since,
            until=until,
            topic_patterns=topic_patterns,
            match_mode=args.match_mode,
            topic_scope=args.topic_scope,
        )
        write_records(records, output_format=args.format, output_path=args.output)
    except (OSError, ValueError, re.error) as exc:
        parser.exit(status=2, message=f"error: {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
