"""Meeting Markdown export tests: renderer shapes plus the HTTP route."""

from __future__ import annotations

import json
from datetime import UTC
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.engine import Engine

from olive.app import create_app
from olive.db import create_db
from olive.layout import ensure_meeting_folder, meeting_folder_name, meeting_paths
from olive.services.meeting_export import (
    attachment_content_disposition,
    meeting_export_filename,
    render_meeting_markdown,
    resolve_export_timezone,
)
from olive.services.meetings import get_meeting

# 2026-12-10 14:33:12 UTC (08:33:12 in America/Chicago, CST).
START_MS = 1_796_913_192_000
DURATION_MS = 61 * 60_000

JSON_SEGMENTS = [
    {"startMs": 0, "endMs": 4_000, "speaker": "Priya Shah", "text": "Morning all."},
    {"startMs": 4_000, "endMs": 9_000, "speaker": "Priya Shah", "text": " Let's start. "},
    {"startMs": 9_100, "endMs": 15_000, "speaker": "Speaker 2", "text": "Sounds good."},
    {"startMs": 15_000, "endMs": 16_000, "speaker": "Speaker 2", "text": "   "},
    {"startMs": 16_000, "endMs": 20_000, "speaker": "", "text": "Who is this?"},
    {"startMs": 3_723_000, "endMs": 3_726_000, "speaker": "Sam Ortiz", "text": "An hour in."},
]


def _seed_meeting(
    engine: Engine,
    meetings_dir: str,
    *,
    meeting_id: str = "11111111-2222-3333-4444-555555555555",
    title: str = "Design Review",
    tags: list[str] | None = None,
    transcript: str | None = None,
    transcript_format: str = "json",
    summaries: list[tuple[str, str, str, bool]] | None = None,
) -> None:
    """Insert a meeting with an optional primary transcript and ``(id, provider, content, primary)`` summaries."""
    paths = ensure_meeting_folder(meeting_paths(meetings_dir, START_MS, title, meeting_id))
    folder = Path(paths.folder)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO meetings (
                  id, title, start_time, end_time, source, status, tags,
                  primary_transcript_artifact_id, primary_summary_artifact_id,
                  last_error, created_at, updated_at
                ) VALUES (
                  :id, :title, :start, :end, 'upload', 'ready', :tags,
                  NULL, NULL, NULL, :start, :start
                )
                """
            ),
            {
                "id": meeting_id,
                "title": title,
                "start": START_MS,
                "end": START_MS + DURATION_MS,
                "tags": json.dumps(tags or []),
            },
        )

        def add_artifact(artifact_id: str, kind: str, provider: str, fmt: str, rel: str, created: int) -> None:
            conn.execute(
                text(
                    """
                    INSERT INTO artifacts (
                      id, meeting_id, recording_id, kind, provider, format, path, created_at
                    ) VALUES (:id, :mid, NULL, :kind, :provider, :format, :path, :created)
                    """
                ),
                {
                    "id": artifact_id,
                    "mid": meeting_id,
                    "kind": kind,
                    "provider": provider,
                    "format": fmt,
                    "path": rel,
                    "created": created,
                },
            )

        if transcript is not None:
            rel = f"transcripts/fixture.{transcript_format}"
            (folder / rel).write_text(transcript, encoding="utf-8")
            add_artifact(f"{meeting_id}-t", "transcript", "fixture", transcript_format, rel, START_MS)
            conn.execute(
                text("UPDATE meetings SET primary_transcript_artifact_id = :aid WHERE id = :mid"),
                {"aid": f"{meeting_id}-t", "mid": meeting_id},
            )

        for index, (summary_id, provider, content, is_primary) in enumerate(summaries or []):
            rel = f"summaries/{summary_id}.md"
            (folder / rel).write_text(content, encoding="utf-8")
            add_artifact(summary_id, "summary", provider, "md", rel, START_MS + index)
            if is_primary:
                conn.execute(
                    text("UPDATE meetings SET primary_summary_artifact_id = :aid WHERE id = :mid"),
                    {"aid": summary_id, "mid": meeting_id},
                )


def _render(engine: Engine, meetings_dir: str, meeting_id: str, tz_name: str | None = None) -> str:
    detail = get_meeting(engine, meeting_id, meetings_dir, {"includeVoiceprints": False})
    assert detail is not None
    return render_meeting_markdown(detail, resolve_export_timezone(tz_name))


def test_render_full_meeting(tmp_path: Path) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    _seed_meeting(
        handle.engine,
        meetings_dir,
        tags=["acme", "q3"],
        transcript=json.dumps({"segments": JSON_SEGMENTS}),
        # The non-primary summary is the newest, so only the primary flag puts the other one first.
        summaries=[
            ("sum-primary", "anthropic", "\n## Key points\n\n- One\n- Two\n", True),
            ("sum-newer", "plaud", "Plaud notes.\n", False),
        ],
    )

    assert _render(handle.engine, meetings_dir, meeting_id, "America/Chicago") == (
        "---\n"
        'title: "Design Review"\n'
        "date: 2026-12-10T08:33:12-06:00\n"
        "duration_minutes: 61\n"
        "source: upload\n"
        'tags: ["acme", "q3"]\n'
        'speakers: ["Priya Shah", "Sam Ortiz"]\n'
        f"olive_id: {meeting_id}\n"
        "---\n"
        "\n"
        "# Design Review\n"
        "\n"
        "Thursday, December 10, 2026, 8:33 AM to 9:34 AM CST (61 min)\n"
        "\n"
        "**Tags:** acme, q3\n"
        "\n"
        "**Speakers:** Priya Shah, Sam Ortiz\n"
        "\n"
        "## Summary\n"
        "\n"
        "## Key points\n"
        "\n"
        "- One\n"
        "- Two\n"
        "\n"
        "## Additional summary (plaud)\n"
        "\n"
        "Plaud notes.\n"
        "\n"
        "## Transcript\n"
        "\n"
        "**[00:00] Priya Shah:** Morning all. Let's start.\n"
        "\n"
        "**[00:09] Speaker 2:** Sounds good.\n"
        "\n"
        "**[00:16] Unknown:** Who is this?\n"
        "\n"
        "**[01:02:03] Sam Ortiz:** An hour in.\n"
    )

    handle.engine.dispose()


def test_render_defaults_to_utc_and_ignores_unknown_timezones(tmp_path: Path) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    _seed_meeting(handle.engine, meetings_dir)

    for tz_name in (None, "", "Not/AZone", "America", "../etc/passwd"):
        markdown = _render(handle.engine, meetings_dir, meeting_id, tz_name)
        assert "date: 2026-12-10T14:33:12+00:00\n" in markdown
        assert "Thursday, December 10, 2026, 2:33 PM to 3:34 PM UTC (61 min)\n" in markdown

    assert resolve_export_timezone(None) is UTC
    assert resolve_export_timezone("America/Chicago") == ZoneInfo("America/Chicago")

    handle.engine.dispose()


def test_render_without_transcript_or_summary(tmp_path: Path) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    _seed_meeting(handle.engine, meetings_dir)

    markdown = _render(handle.engine, meetings_dir, meeting_id)
    assert "tags: []\nspeakers: []\n" in markdown
    assert "**Tags:**" not in markdown
    assert "**Speakers:**" not in markdown
    assert markdown.endswith("## Summary\n\n_No summary yet._\n\n## Transcript\n\n_No transcript yet._\n")

    handle.engine.dispose()


@pytest.mark.parametrize(
    ("transcript", "transcript_format", "expected"),
    [
        # Plaud's own transcript: a bare list of {start_time, end_time, speaker, content}.
        (
            json.dumps(
                [
                    {"start_time": 0, "end_time": 4_000, "speaker": "Priya Shah", "content": "Hi there."},
                    {"start_time": 4_100.0, "end_time": 9_000, "speaker": "Priya Shah", "content": "Second."},
                    {"start_time": 65_000, "end_time": 66_000, "speaker": "Speaker 1", "content": "Later."},
                    "not a segment",
                ]
            ),
            "json",
            "## Transcript\n\n**[00:00] Priya Shah:** Hi there. Second.\n\n**[01:05] Speaker 1:** Later.\n",
        ),
        # Plain-text transcripts are exported as they are.
        (
            "\nPriya: hello there\nSam: hi, this is plain text\n\n",
            "txt",
            "## Transcript\n\nPriya: hello there\nSam: hi, this is plain text\n",
        ),
        # Valid JSON that carries no segments is not a transcript.
        ('{"segments": "nope"}', "json", "## Transcript\n\n_No transcript yet._\n"),
        ('{"segments": [{"speaker": "Priya Shah", "text": ""}]}', "json", "## Transcript\n\n_No transcript yet._\n"),
    ],
)
def test_render_transcript_shapes(tmp_path: Path, transcript: str, transcript_format: str, expected: str) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    _seed_meeting(handle.engine, meetings_dir, transcript=transcript, transcript_format=transcript_format)

    assert _render(handle.engine, meetings_dir, meeting_id).endswith(expected)

    handle.engine.dispose()


def test_filename_matches_meeting_folder_and_header_is_safe(tmp_path: Path) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    title = 'Café "sync" / Q3; plan'
    _seed_meeting(handle.engine, meetings_dir, title=title)

    detail = get_meeting(handle.engine, meeting_id, meetings_dir, {"includeVoiceprints": False})
    assert detail is not None
    filename = meeting_export_filename(detail)
    assert filename == f"{meeting_folder_name(START_MS, title, meeting_id)}.md"
    assert filename == "2026-12-10_Café_sync_Q3;_plan__11111111.md"

    header = attachment_content_disposition(filename)
    assert header == (
        'attachment; filename="2026-12-10_Caf__sync_Q3__plan__11111111.md"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )
    header.encode("latin-1")

    handle.engine.dispose()


def test_export_route(tmp_path: Path) -> None:
    handle = create_db(":memory:")
    meetings_dir = str(tmp_path / "meetings")
    meeting_id = "11111111-2222-3333-4444-555555555555"
    _seed_meeting(
        handle.engine,
        meetings_dir,
        transcript=json.dumps({"segments": JSON_SEGMENTS}),
        summaries=[("sum-primary", "anthropic", "All good.", True)],
    )
    app = create_app(
        {
            "db": handle.engine,
            "configDir": str(tmp_path / "config"),
            "meetingsDir": meetings_dir,
            "backupsDir": str(tmp_path / "backups"),
        }
    )
    client = TestClient(app)

    res = client.get(f"/api/meetings/{meeting_id}/export")
    assert res.status_code == 200
    assert res.headers["content-type"] == "text/markdown; charset=utf-8"
    assert "content-disposition" not in res.headers
    assert res.text == _render(handle.engine, meetings_dir, meeting_id)
    assert "date: 2026-12-10T14:33:12+00:00\n" in res.text

    download = client.get(f"/api/meetings/{meeting_id}/export", params={"download": "1", "tz": "America/Chicago"})
    assert download.status_code == 200
    assert download.text == _render(handle.engine, meetings_dir, meeting_id, "America/Chicago")
    assert "date: 2026-12-10T08:33:12-06:00\n" in download.text
    assert download.headers["content-disposition"] == attachment_content_disposition(
        "2026-12-10_Design_Review__11111111.md"
    )

    missing = client.get("/api/meetings/missing/export")
    assert missing.status_code == 404
    assert missing.json() == {"error": "Meeting not found"}

    handle.engine.dispose()
