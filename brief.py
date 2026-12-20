"""What the advisor reads: the tail of the rendered transcript."""

from __future__ import annotations

from typing import Any, List

from . import history


def render_transcript(messages: List[Any], limit: int) -> str:
    lines: List[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "?")
        if role == "system":
            continue
        body = history.text(m.get("content"))
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                calls.append(f"{fn.get('name', '?')}({str(fn.get('arguments', ''))[:400]})")
            body = (body + "\n" if body else "") + "[tool calls] " + "; ".join(calls)
        if role == "tool" and len(body) > 2000:
            body = body[:1000] + "\n...[truncated]...\n" + body[-800:]
        if body.strip():
            lines.append(f"### {role.upper()}\n{body.strip()}")
    text = "\n\n".join(lines)
    if len(text) > limit:
        text = "...[earlier conversation omitted]...\n" + text[-limit:]
    return text
