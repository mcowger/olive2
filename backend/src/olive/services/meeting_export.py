"""Markdown export of a meeting.

The export is a pure function of the meeting aggregate returned by
``services.meetings.get_meeting``: front matter, summaries, and the primary
transcript as timestamped speaker turns. Nothing here touches the database
or the disk.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, tzinfo
from typing import Any
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..layout import meeting_folder_name
from ..plaud.sdk import format_display_timestamp
from ..schemas import MeetingDetailAggregate
from ..speaker_labels import is_generic_speaker_label

_UNSAFE_HEADER_CHARS = re.compile(r"[^A-Za-z0-9._ ()-]")


def resolve_export_timezone(name: str | None) -> tzinfo:
    """Resolve an IANA zone name (e.g. ``America/Chicago``); unknown or missing names mean UTC."""
    key = (name or "").strip()
    if not key:
        return UTC
    try:
        return ZoneInfo(key)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return UTC


def meeting_export_filename(detail: MeetingDetailAggregate) -> str:
    """``<meeting folder name>.md``, so a download matches the meeting's folder on disk."""
    meeting = detail.meeting
    return f"{meeting_folder_name(meeting.startTime, meeting.title, meeting.id)}.md"


def attachment_content_disposition(filename: str) -> str:
    """``Content-Disposition`` value with an ASCII fallback and an RFC 5987 ``filename*``."""
    fallback = _UNSAFE_HEADER_CHARS.sub("_", filename)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(filename, safe='')}"


def _transcript_segments(raw: str | None) -> tuple[list[dict[str, Any]], str]:
    """Return ``(segments, plain_text)`` for a primary transcript artifact.

    Transcripts are stored as ``{"segments": [...]}``, as a bare list (Plaud's
    ``{start_time, end_time, speaker, content}`` items), or as plain text.
    """
    if not raw or not raw.strip():
        return [], ""
    try:
        parsed = json.loads(raw)
    except ValueError:
        return [], raw.strip()
    if isinstance(parsed, dict):
        segments = parsed.get("segments")
    elif isinstance(parsed, list):
        segments = parsed
    else:
        return [], raw.strip()
    if not isinstance(segments, list):
        return [], ""
    return [seg for seg in segments if isinstance(seg, dict)], ""


def _segment_start_ms(segment: dict[str, Any]) -> float:
    value = segment.get("startMs")
    if value is None:
        value = segment.get("start_time")
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _speaker_turns(segments: list[dict[str, Any]]) -> list[tuple[float, str, str]]:
    """Merge consecutive segments from one speaker into ``(start_ms, speaker, text)`` turns."""
    turns: list[tuple[float, str, list[str]]] = []
    for segment in segments:
        text = str(segment.get("text") or segment.get("content") or "").strip()
        if not text:
            continue
        speaker = str(segment.get("speaker") or segment.get("name") or "").strip() or "Unknown"
        if turns and turns[-1][1] == speaker:
            turns[-1][2].append(text)
        else:
            turns.append((_segment_start_ms(segment), speaker, [text]))
    return [(start_ms, speaker, " ".join(parts)) for start_ms, speaker, parts in turns]


def _clock(moment: datetime) -> str:
    return f"{moment.hour % 12 or 12}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def render_meeting_markdown(detail: MeetingDetailAggregate, tz: tzinfo = UTC) -> str:
    """Render one meeting as a Markdown document with YAML front matter."""
    meeting = detail.meeting
    title = meeting.title or "Untitled"
    start = datetime.fromtimestamp(meeting.startTime / 1000, tz=tz)
    end = datetime.fromtimestamp(meeting.endTime / 1000, tz=tz)
    minutes = max(0, round((meeting.endTime - meeting.startTime) / 60_000))

    segments, plain_transcript = _transcript_segments(detail.transcriptContent)
    turns = _speaker_turns(segments)

    # People named in the transcript, in order of first appearance. Generic
    # labels ("Speaker 1") stay on their turns but are not listed as people.
    speakers: list[str] = []
    for _, speaker, _ in turns:
        if speaker not in speakers and not is_generic_speaker_label(speaker):
            speakers.append(speaker)
    if not speakers:
        speakers = [s.name for s in detail.speakers if not is_generic_speaker_label(s.name)]

    lines = [
        "---",
        f"title: {json.dumps(title, ensure_ascii=False)}",
        f"date: {start.isoformat(timespec='seconds')}",
        f"duration_minutes: {minutes}",
        f"source: {meeting.source}",
        f"tags: {json.dumps(meeting.tags, ensure_ascii=False)}",
        f"speakers: {json.dumps(speakers, ensure_ascii=False)}",
        f"olive_id: {meeting.id}",
        "---",
        "",
        f"# {title}",
        "",
        f"{start:%A, %B} {start.day}, {start.year}, "
        f"{_clock(start)} to {_clock(end)} {start.tzname()} ({minutes} min)",
        "",
    ]
    if meeting.tags:
        lines += [f"**Tags:** {', '.join(meeting.tags)}", ""]
    if speakers:
        lines += [f"**Speakers:** {', '.join(speakers)}", ""]

    # Primary summary first, then any others (already newest first).
    summaries = sorted(detail.summaries, key=lambda summary: not summary.isPrimary)
    if summaries:
        for index, summary in enumerate(summaries):
            heading = "## Summary" if index == 0 else f"## Additional summary ({summary.provider})"
            lines += [heading, "", summary.content.strip(), ""]
    elif detail.summaryContent and detail.summaryContent.strip():
        lines += ["## Summary", "", detail.summaryContent.strip(), ""]
    else:
        lines += ["## Summary", "", "_No summary yet._", ""]

    lines += ["## Transcript", ""]
    if turns:
        for start_ms, speaker, text in turns:
            lines += [f"**[{format_display_timestamp(start_ms)}] {speaker}:** {text}", ""]
    elif plain_transcript:
        lines += [plain_transcript, ""]
    else:
        lines += ["_No transcript yet._", ""]

    return "\n".join(lines).rstrip() + "\n"
