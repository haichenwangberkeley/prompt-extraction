# Codex Prompt Extraction

Deterministically extract user prompts from Codex session logs under
`~/.codex/sessions`.

The tool is a single stdlib-only Python CLI:

```bash
python3 extract_codex_prompts.py --format markdown --output prompts.md
```

## What It Extracts

Codex session logs are JSONL files. This tool prefers raw
`event_msg/user_message` records, which represent the user's submitted prompts.
If a session file does not contain those records, `--record-source auto` falls
back to `response_item/message/user` records for compatibility with alternate or
older formats.

Output records include:

- `timestamp`
- `session_file`
- `line_number`
- `session_id`
- `cwd`
- `prompt`
- image/text-element counts when present in raw user-message events

## Examples

Extract all prompts as JSONL:

```bash
python3 extract_codex_prompts.py
```

Extract prompts from a date range:

```bash
python3 extract_codex_prompts.py \
  --since 2026-06-01 \
  --until 2026-06-24 \
  --format markdown \
  --output june-prompts.md
```

Date-only bounds are interpreted as UTC calendar days. Full ISO timestamps are
also accepted:

```bash
python3 extract_codex_prompts.py \
  --since 2026-06-24T12:00:00-07:00 \
  --until 2026-06-24T18:00:00-07:00
```

Extract prompts that mention a topic:

```bash
python3 extract_codex_prompts.py --topic GNN --format text
```

Return every prompt from sessions where at least one prompt mentions the topic:

```bash
python3 extract_codex_prompts.py \
  --since 2026-06-01 \
  --until 2026-06-30 \
  --topic GNN \
  --topic-scope session \
  --format markdown \
  --output gnn-june-2026-sessions.md
```

Require all topics to match:

```bash
python3 extract_codex_prompts.py --topic GNN --topic PyTorch --match-mode all
```

Use a deterministic regular expression:

```bash
python3 extract_codex_prompts.py --regex --topic '\\bGNNs?\\b|graph neural'
```

Read from a copied session directory or a single JSONL file:

```bash
python3 extract_codex_prompts.py --session-root /path/to/sessions-copy
python3 extract_codex_prompts.py --session-root /path/to/rollout.jsonl
```

## Topic Filtering

The topic feature is deterministic lexical matching:

- Literal case-insensitive matching by default.
- Optional regex matching with `--regex`.
- Multiple topics can use `--match-mode any` or `--match-mode all`.
- `--topic-scope prompt` returns only matching prompts.
- `--topic-scope session` returns all prompts in sessions where one prompt
  matches.

This can reliably find prompts containing terms like `GNN`, `graph neural`, or
`PyTorch Geometric`. It cannot deterministically infer broader semantic
relatedness, such as a prompt about message passing that never mentions GNN or
graph neural networks. For that, you would need a separate semantic index or
embedding/model-based classifier, which would no longer be a purely
deterministic script.

## Development

Run tests with:

```bash
python3 -m unittest discover -s tests
```
