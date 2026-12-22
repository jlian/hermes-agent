import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig


def _ensure_discord_mock():
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return

    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(View=object, button=lambda *a, **k: (lambda fn: fn), Button=object)
    discord_mod.ButtonStyle = SimpleNamespace(success=1, primary=2, secondary=2, danger=3, green=1, grey=2, blurple=2, red=3)
    discord_mod.Color = SimpleNamespace(orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5)
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn),
        choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs),
    )

    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod

    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

from plugins.platforms.discord.adapter import DiscordAdapter


@pytest.mark.asyncio
async def test_send_rejects_whitespace_and_records_failed_final_reply(
    caplog, monkeypatch, tmp_path
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("DISCORD_MISSED_MESSAGE_BACKFILL", "true")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    channel = SimpleNamespace(send=AsyncMock())
    get_channel = MagicMock(return_value=channel)
    adapter._client = SimpleNamespace(
        get_channel=get_channel,
        fetch_channel=AsyncMock(),
    )
    with caplog.at_level("WARNING"):
        result = await adapter.send(
            "555",
            "  \n\t ",
            reply_to="123",
            metadata={"notify": True},
        )

    assert result.success is False
    assert result.error == "Refusing to send empty message"
    get_channel.assert_not_called()
    channel.send.assert_not_awaited()
    row = adapter._with_discord_recovery_db(
        lambda conn: conn.execute(
            "SELECT status, replied, outage_response, response_message_id "
            "FROM discord_messages WHERE message_id='123'"
        ).fetchone()
    )
    assert tuple(row) == ("failed", 0, 0, None)
    assert "Dropped empty message to chat=555" in caplog.text


def _voice_adapter(reference_obj, *, native_result=None, native_error=None):
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    ref_msg = SimpleNamespace(id=99, to_reference=MagicMock(return_value=reference_obj))
    channel = SimpleNamespace(
        id=555,
        fetch_message=AsyncMock(return_value=ref_msg),
        send=AsyncMock(return_value=SimpleNamespace(id=888)),
    )
    request = AsyncMock(return_value=native_result or {"id": "777"})
    if native_error is not None:
        request.side_effect = native_error
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: channel,
        fetch_channel=AsyncMock(),
        http=SimpleNamespace(request=request),
    )
    return adapter, channel, request


def _native_voice_payload(request):
    form = request.await_args.kwargs["form"]
    payload = next(part["value"] for part in form if part["name"] == "payload_json")
    return json.loads(payload)


@pytest.mark.asyncio
async def test_send_retries_without_reference_when_reply_target_is_deleted():
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))

    reference_obj = object()
    ref_msg = SimpleNamespace(id=99, to_reference=MagicMock(return_value=reference_obj))
    sent_msgs = [SimpleNamespace(id=1001), SimpleNamespace(id=1002)]
    send_calls = []

    async def fake_send(*, content, reference=None):
        send_calls.append({"content": content, "reference": reference})
        if len(send_calls) == 1:
            raise RuntimeError(
                "400 Bad Request (error code: 10008): Unknown Message"
            )
        return sent_msgs[len(send_calls) - 2]

    channel = SimpleNamespace(
        fetch_message=AsyncMock(return_value=ref_msg),
        send=AsyncMock(side_effect=fake_send),
    )
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: channel,
        fetch_channel=AsyncMock(),
    )

    long_text = "A" * (adapter.MAX_MESSAGE_LENGTH + 50)
    result = await adapter.send("555", long_text, reply_to="99")

    assert result.success is True
    assert result.message_id == "1001"
    # ids-only reference: the fetch is gone entirely — the retry happens
    # on the send-side 10008, not a fetch failure
    assert channel.fetch_message.await_count == 0
    assert channel.send.await_count == 3
    # the reference is constructed from ids, not fetched + to_reference()
    _discord_mod.MessageReference.assert_any_call(
        message_id=99, channel_id=None, guild_id=None,
        fail_if_not_exists=False)
    assert send_calls[0]["reference"] is _discord_mod.MessageReference.return_value
    assert send_calls[1]["reference"] is None
    assert send_calls[2]["reference"] is None


# ---------------------------------------------------------------------------
# Forum channel tests
# ---------------------------------------------------------------------------

import discord as _discord_mod




# ---------------------------------------------------------------------------
# Forum follow-up chunk failure reporting + media on forum paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forum_post_file_creates_thread_with_attachment():
    """_forum_post_file routes file-bearing sends to create_thread with file kwarg."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))

    thread_ch = SimpleNamespace(id=777, send=AsyncMock())
    thread = SimpleNamespace(
        id=777,
        message=SimpleNamespace(
            id=800,
            attachments=[SimpleNamespace(filename="photo.png")],
        ),
        thread=thread_ch,
    )
    forum_channel = _discord_mod.ForumChannel()
    forum_channel.id = 999
    forum_channel.name = "ideas"
    forum_channel.create_thread = AsyncMock(return_value=thread)

    # discord.File is a real class; build a MagicMock that looks like one
    fake_file = SimpleNamespace(filename="photo.png")

    result = await adapter._forum_post_file(
        forum_channel,
        content="here is a photo",
        file=fake_file,
    )

    assert result.success is True
    assert result.message_id == "800"
    forum_channel.create_thread.assert_awaited_once()
    call_kwargs = forum_channel.create_thread.await_args.kwargs
    assert call_kwargs["file"] is fake_file
    assert call_kwargs["content"] == "here is a photo"
    # Thread name derived from content's first line
    assert call_kwargs["name"] == "here is a photo"


@pytest.mark.asyncio
async def test_forum_post_file_fails_when_starter_has_no_attachments():
    """Forum create_thread can succeed yet return an attachmentless starter (#66797)."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))

    thread = SimpleNamespace(
        id=7,
        message=SimpleNamespace(id=8, attachments=[]),
        thread=SimpleNamespace(id=7, send=AsyncMock()),
    )
    forum_channel = _discord_mod.ForumChannel()
    forum_channel.id = 999
    forum_channel.create_thread = AsyncMock(return_value=thread)

    fake_file = SimpleNamespace(filename="clip.mp4")
    result = await adapter._forum_post_file(
        forum_channel,
        content="video clip",
        files=[fake_file],
    )

    assert result.success is False
    assert "no files" in (result.error or "").lower()
    forum_channel.create_thread.assert_awaited_once()


# ---------------------------------------------------------------------------
# Typing indicator task lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_typing_restartable_after_error():
    """After a typing error, send_typing should start a new task (not blocked by stale entry)."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._client = MagicMock()
    adapter._client.http = MagicMock()
    adapter._typing_tasks = {}

    # First call fails
    adapter._client.http.request = AsyncMock(side_effect=Exception("503"))
    await adapter.send_typing("12345")
    await asyncio.sleep(0.1)

    # Second call should work
    adapter._client.http.request = AsyncMock()
    await adapter.send_typing("12345")

    assert "12345" in adapter._typing_tasks, \
        "Should restart typing after previous failure"


@pytest.mark.asyncio
async def test_typing_refresh_waits_five_seconds(monkeypatch):
    from plugins.platforms.discord import adapter as discord_adapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))
    request = AsyncMock()
    adapter._client = SimpleNamespace(http=SimpleNamespace(request=request))
    sleeping = asyncio.Event()
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(discord_adapter, "asyncio", SimpleNamespace(
        sleep=sleep, create_task=asyncio.create_task,
        current_task=asyncio.current_task, CancelledError=asyncio.CancelledError,
    ))
    try:
        await adapter.send_typing("12345")
        await asyncio.wait_for(sleeping.wait(), timeout=5)
        request.assert_awaited_once()
        assert waits == [5]
    finally:
        await adapter.stop_typing("12345")


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_key", ["12345", ("12345", "thread")])
async def test_running_discord_typing_respects_pause_and_resume(monkeypatch, pause_key):
    from plugins.platforms.discord import adapter as discord_adapter

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))
    request = AsyncMock()
    adapter._client = SimpleNamespace(http=SimpleNamespace(request=request))
    ticks = asyncio.Queue()

    async def sleep(_seconds):
        tick = asyncio.Event()
        ticks.put_nowait(tick)
        await tick.wait()

    monkeypatch.setattr(discord_adapter, "asyncio", SimpleNamespace(
        sleep=sleep, create_task=asyncio.create_task,
        current_task=asyncio.current_task, CancelledError=asyncio.CancelledError,
    ))
    try:
        await adapter.send_typing("12345", metadata={"thread_id": "thread"})
        tick = await asyncio.wait_for(ticks.get(), timeout=5)
        request.assert_awaited_once()
        adapter.pause_typing_for_chat(pause_key)
        tick.set()
        tick = await asyncio.wait_for(ticks.get(), timeout=5)
        request.assert_awaited_once()
        adapter.resume_typing_for_chat(pause_key)
        tick.set()
        await asyncio.wait_for(ticks.get(), timeout=5)
        assert request.await_count == 2
    finally:
        await adapter.stop_typing("12345")


@pytest.mark.asyncio
async def test_typing_replacement_remains_stoppable_during_old_task_cleanup():
    """An old timer must not unregister a newer timer started while stop awaits it."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))
    old_started = asyncio.Event()
    old_cancelled = asyncio.Event()
    release_old = asyncio.Event()
    replacement_started = asyncio.Event()
    timers = []

    async def request(_route):
        timers.append(asyncio.current_task())
        if len(timers) == 1:
            old_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                old_cancelled.set()
                await release_old.wait()
                raise
        else:
            replacement_started.set()

    adapter._client = SimpleNamespace(http=SimpleNamespace(request=request))
    stop = None
    try:
        await adapter.send_typing("12345")
        await asyncio.wait_for(old_started.wait(), timeout=5)
        stop = asyncio.create_task(adapter.stop_typing("12345"))
        await asyncio.wait_for(old_cancelled.wait(), timeout=5)
        await adapter.send_typing("12345")
        await asyncio.wait_for(replacement_started.wait(), timeout=5)
        replacement = timers[-1]
        release_old.set()
        await asyncio.wait_for(stop, timeout=5)

        assert adapter._typing_tasks.get("12345") is replacement
        await adapter.stop_typing("12345")
        assert replacement.done()
        assert "12345" not in adapter._typing_tasks
    finally:
        release_old.set()
        for task in timers:
            task.cancel()
        await asyncio.gather(*timers, return_exceptions=True)
        if stop is not None:
            await asyncio.gather(stop, return_exceptions=True)


@pytest.mark.asyncio
async def test_typing_stop_is_idempotent_and_does_not_stop_other_channels():
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="test-token"))
    started = {chat_id: asyncio.Event() for chat_id in ("123", "456")}

    async def request(_route):
        task = asyncio.current_task()
        for chat_id, registered in adapter._typing_tasks.items():
            if registered is task:
                started[chat_id].set()
                return
        raise AssertionError("typing request has no registered task")

    adapter._client = SimpleNamespace(http=SimpleNamespace(request=request))
    try:
        await adapter.send_typing("123")
        await adapter.send_typing("456")
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started.values())), timeout=5)
        other = adapter._typing_tasks["456"]
        await adapter.stop_typing("123")
        await adapter.stop_typing("123")
        assert "123" not in adapter._typing_tasks
        assert adapter._typing_tasks["456"] is other and not other.done()
    finally:
        await adapter.stop_typing("123")
        await adapter.stop_typing("456")


# ---------------------------------------------------------------------------
# #66797 — outbound MEDIA video must reach channel.send as a real attachment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_send_video_uses_path_based_files_kwarg(tmp_path, monkeypatch):
    """Regression for #66797: video MEDIA delivery must use path-based
    ``discord.File`` via ``files=[...]`` (same pattern as image batching).

    The previous open-handle + singular ``file=`` form could return a successful
    message with zero attachments after an earlier image batch on the same
    channel — silent drop from the user's perspective.
    """
    import plugins.platforms.discord.adapter as discord_platform

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")

    captured = {}

    class _FakeFile:
        def __init__(self, fp, filename=None, **kwargs):
            captured["fp"] = fp
            captured["filename"] = filename

    monkeypatch.setattr(discord_platform.discord, "File", _FakeFile)

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    sent_msg = SimpleNamespace(
        id=4242,
        attachments=[SimpleNamespace(filename="clip.mp4", url="https://cdn.example/clip.mp4")],
    )
    channel = SimpleNamespace(
        send=AsyncMock(return_value=sent_msg),
        type=0,
    )
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: channel,
        fetch_channel=AsyncMock(),
    )
    monkeypatch.setattr(adapter, "_is_forum_parent", lambda _ch: False)

    result = await adapter.send_video("555", str(video))

    assert result.success is True
    assert result.message_id == "4242"
    assert captured["fp"] == str(video)
    assert captured["filename"] == "clip.mp4"
    channel.send.assert_awaited_once()
    send_kwargs = channel.send.await_args.kwargs
    assert send_kwargs.get("file") is None
    assert isinstance(send_kwargs.get("files"), list) and len(send_kwargs["files"]) == 1


@pytest.mark.asyncio
async def test_send_video_fails_loud_when_message_has_no_attachments(tmp_path, monkeypatch):
    """If Discord accepts the message but attaches nothing, fail loud (#66797)."""
    import plugins.platforms.discord.adapter as discord_platform

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-mp4")

    monkeypatch.setattr(
        discord_platform.discord,
        "File",
        lambda fp, filename=None, **kwargs: SimpleNamespace(fp=fp, filename=filename),
    )

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    # Message id present, but no attachments — the silent-drop failure mode.
    sent_msg = SimpleNamespace(id=99, attachments=[])
    channel = SimpleNamespace(send=AsyncMock(return_value=sent_msg), type=0)
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: channel,
        fetch_channel=AsyncMock(),
    )
    monkeypatch.setattr(adapter, "_is_forum_parent", lambda _ch: False)

    result = await adapter.send_video("555", str(video))

    assert result.success is False
    assert "no files" in (result.error or "").lower()
    channel.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_send_video_missing_file_fails_fast_without_touching_channel():
    """A missing MEDIA path must fail loud before any Discord I/O (#66797).

    The pre-flight ``os.path.isfile`` guard turns a would-be crash inside
    ``discord.File`` into an actionable ``File not found`` result, and must
    short-circuit before the channel is ever resolved.
    """
    def _boom(*_args, **_kwargs):
        raise AssertionError("channel must not be resolved for a missing file")

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._client = SimpleNamespace(get_channel=_boom, fetch_channel=AsyncMock(side_effect=_boom))

    result = await adapter.send_video("555", "/no/such/clip.mp4")

    assert result.success is False
    assert "not found" in (result.error or "").lower()


@pytest.mark.asyncio
async def test_send_file_attachment_forum_uses_files_kwarg(tmp_path, monkeypatch):
    """Forum-parent delivery must also route the path-based file through the
    plural ``files=[...]`` kwarg (#66797), so the create_thread starter message
    carries the attachment rather than silently dropping it."""
    import plugins.platforms.discord.adapter as discord_platform

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-mp4")

    monkeypatch.setattr(
        discord_platform.discord,
        "File",
        lambda fp, filename=None, **kwargs: SimpleNamespace(fp=fp, filename=filename),
    )

    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    created_thread = SimpleNamespace(
        id=7,
        message=SimpleNamespace(
            id=8,
            attachments=[SimpleNamespace(filename="clip.mp4")],
        ),
    )
    forum_channel = SimpleNamespace(
        id=7,
        create_thread=AsyncMock(return_value=created_thread),
    )
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: forum_channel,
        fetch_channel=AsyncMock(),
    )
    monkeypatch.setattr(adapter, "_is_forum_parent", lambda _ch: True)

    result = await adapter.send_video("555", str(video))

    assert result.success is True
    forum_channel.create_thread.assert_awaited_once()
    thread_kwargs = forum_channel.create_thread.await_args.kwargs
    assert thread_kwargs.get("file") is None
    assert isinstance(thread_kwargs.get("files"), list) and len(thread_kwargs["files"]) == 1


# ---------------------------------------------------------------------------
# Upload-size preflight (#50846 / #52698)
# ---------------------------------------------------------------------------


def _preflight_adapter(channel):
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    adapter._is_forum_parent = lambda _ch: False  # type: ignore[method-assign]
    adapter._client = SimpleNamespace(get_channel=lambda _cid: channel, fetch_channel=AsyncMock())
    return adapter


def _fake_getsize(monkeypatch, oversized: Path, size: int):
    original = os.path.getsize
    monkeypatch.setattr(
        os.path, "getsize",
        lambda path: size if str(path) == str(oversized) else original(path),
    )


def test_discord_upload_limit_uses_guild_filesize_limit():
    from plugins.platforms.discord.adapter_media import (
        _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES,
        DiscordMediaMixin,
    )

    limit_for = DiscordMediaMixin._discord_upload_limit_bytes
    boosted = SimpleNamespace(guild=SimpleNamespace(filesize_limit=50 * 1024 * 1024))
    # discord.py 2.7.1 still reports 10 MiB for unboosted guilds; the platform default is
    # 20 MiB since Sep 3 2026, so a stale library constant must never lower the preflight.
    stale = SimpleNamespace(guild=SimpleNamespace(filesize_limit=_DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES // 2))

    assert limit_for(boosted) == 50 * 1024 * 1024
    assert limit_for(stale) == _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES
    assert limit_for(SimpleNamespace(guild=None)) == _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES
    assert limit_for(SimpleNamespace(guild=SimpleNamespace(filesize_limit=0))) == _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path_kw, name", [
    ("send_video", "video_path", "clip.mp4"),
    ("send_document", "file_path", "report.pdf"),
    ("send_voice", "audio_path", "note.ogg"),
])
async def test_oversized_upload_rejected_before_send(tmp_path, monkeypatch, method, path_kw, name):
    """Oversized local files never reach channel.send(file(s)=...) (#50846): the caller gets an
    actionable error (name, size, limit), the user a notice, and the base fallback never runs."""
    from plugins.platforms.discord.adapter_media import _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES

    big = tmp_path / name
    big.write_bytes(b"x")
    _fake_getsize(monkeypatch, big, _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES + 1)

    async def base_must_not_run(*_a, **_k):
        raise AssertionError("base adapter fallback must not run for a preflight reject")

    monkeypatch.setattr(f"gateway.platforms.base.BasePlatformAdapter.{method}", base_must_not_run)
    send = AsyncMock(return_value=SimpleNamespace(id=999))
    http = SimpleNamespace(request=AsyncMock(side_effect=AssertionError("raw upload must not run")))
    adapter = _preflight_adapter(SimpleNamespace(id=555, guild=None, send=send))
    adapter._client.http = http

    result = await getattr(adapter, method)("555", **{path_kw: str(big)})

    assert result.success is False
    assert "too large" in result.error.lower()
    assert name in result.error and "20.0 MB" in result.error and "limit 20 MB" in result.error
    assert send.await_count == 1
    kwargs = send.await_args.kwargs
    assert "file" not in kwargs and "files" not in kwargs
    assert "Could not attach" in kwargs["content"] and name in kwargs["content"]


@pytest.mark.asyncio
async def test_send_video_under_guild_boost_limit_uploads(tmp_path, monkeypatch):
    """A boosted guild's higher cap is honored: a file over the default but under the guild
    limit is uploaded, not rejected."""
    from plugins.platforms.discord.adapter_media import _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES

    video = tmp_path / "ok.mp4"
    video.write_bytes(b"fake-video-bytes")
    _fake_getsize(monkeypatch, video, _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES + 1)
    sent_msg = SimpleNamespace(id=42, attachments=[SimpleNamespace(filename="ok.mp4", url="https://cdn/ok.mp4")])
    send = AsyncMock(return_value=sent_msg)
    adapter = _preflight_adapter(
        SimpleNamespace(id=777, guild=SimpleNamespace(filesize_limit=50 * 1024 * 1024), send=send))

    result = await adapter.send_video("777", str(video))

    assert result.success is True and result.message_id == "42"
    assert send.await_count == 1 and send.await_args.kwargs.get("files")


@pytest.mark.asyncio
async def test_send_multiple_images_skips_oversized_local_file(tmp_path, monkeypatch):
    """Sibling site of #50846: an oversized local image used to 413 the whole chunk and dump
    its siblings into the per-image fallback. It is skipped up front, the rest of the chunk is
    delivered with a notice appended; an all-oversized chunk still sends the notice alone."""
    from plugins.platforms.discord.adapter_media import _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES

    small = tmp_path / "small.png"
    small.write_bytes(b"ok")
    big = tmp_path / "big.png"
    big.write_bytes(b"x")
    _fake_getsize(monkeypatch, big, _DISCORD_DEFAULT_UPLOAD_LIMIT_BYTES + 1)
    send = AsyncMock(return_value=SimpleNamespace(id=7))
    adapter = _preflight_adapter(SimpleNamespace(id=9, guild=None, send=send))

    mixed = await adapter.send_multiple_images("9", [(f"file://{small}", ""), (f"file://{big}", "")])
    assert mixed.success is True
    kwargs = send.await_args.kwargs
    assert len(kwargs["files"]) == 1  # only the small image made it
    assert "big.png" in kwargs["content"] and "exceeds" in kwargs["content"]

    send.reset_mock()
    only_big = await adapter.send_multiple_images("9", [(f"file://{big}", "")])
    assert only_big.success is False
    assert send.await_count == 1
    kwargs = send.await_args.kwargs
    assert not kwargs.get("files") and "big.png" in kwargs["content"]


@pytest.mark.asyncio
async def test_handoff_direct_create_requests_public_thread(tmp_path, monkeypatch):
    """Direct handoff-thread creation must request a public thread (#95670).

    discord.py normalizes an omitted ``type`` to ``private_thread``; the
    handoff continuation must stay parent-channel-visible instead.
    """
    import discord

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***"))
    create_thread = AsyncMock(return_value=SimpleNamespace(id=9001))
    parent = SimpleNamespace(create_thread=create_thread)
    adapter._client = SimpleNamespace(
        get_channel=lambda _chat_id: parent,
        fetch_channel=AsyncMock(),
    )

    thread_id = await adapter.create_handoff_thread("555", "Hermes — report")

    assert thread_id == "9001"
    assert create_thread.await_args.kwargs["type"] is discord.ChannelType.public_thread


@pytest.mark.asyncio
async def test_notifications_important_silences_interim_and_notifies_final(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="***", extra={"notifications": "important"})
    )
    send = AsyncMock(return_value=SimpleNamespace(id=101))
    channel = SimpleNamespace(id=555, send=send)
    adapter._client = SimpleNamespace(
        get_channel=lambda _cid: channel,
        fetch_channel=AsyncMock(),
    )

    # Interim / progress message (no notify flag) -> silent=True
    res = await adapter.send("555", "Working on it...")
    assert res.success is True
    assert send.await_args.kwargs.get("silent") is True

    # Final reply (notify=True) -> normal push notification (no silent kwarg)
    send.reset_mock()
    res = await adapter.send("555", "Final answer", metadata={"notify": True})
    assert res.success is True
    assert "silent" not in send.await_args.kwargs

    # Approval prompt metadata -> normal push notification
    send.reset_mock()
    res = await adapter.send("555", "Approve?", metadata={"is_approval_prompt": True})
    assert res.success is True
    assert "silent" not in send.await_args.kwargs


@pytest.mark.asyncio
async def test_discord_streaming_notifies_only_at_actual_final(monkeypatch, tmp_path):
    from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='***', extra={'notifications': 'important'}))
    send = AsyncMock(side_effect=[SimpleNamespace(id=n) for n in (101, 102, 103)])
    preview = SimpleNamespace(edit=AsyncMock(), delete=AsyncMock())
    channel = SimpleNamespace(id=555, send=send, get_partial_message=lambda _: preview)
    adapter._client = SimpleNamespace(get_channel=lambda _: channel)
    preamble = GatewayStreamConsumer(adapter=adapter, chat_id='555', config=StreamConsumerConfig())
    assert await preamble._send_or_edit('Checking uptime now.', finalize=True, is_turn_final=False)
    answer = GatewayStreamConsumer(adapter=adapter, chat_id='555', config=StreamConsumerConfig())
    text = 'Uptime is about three days.'
    assert await answer._send_or_edit(text)
    assert await answer._finalize_edit(text)
    assert [c.kwargs.get('silent', False) for c in send.await_args_list] == [True, True, False]
    assert answer.final_content_delivered and answer.message_id == '103'
    preview.delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('final_fails', [False, True])
async def test_discord_replaces_complete_preview_without_an_intermediate_edit(monkeypatch, tmp_path, final_fails):
    from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    text = 'Uptime is about three days.'
    visible = {}
    order = []

    async def send(content, **kwargs):
        if kwargs.get('silent'):
            visible[102] = content
            return SimpleNamespace(id=102)
        assert visible[102] == text, 'Keep the preview unchanged until Discord acknowledges the final'
        assert content == text, 'The notifying post must contain the complete answer'
        order.append('final')
        if final_fails:
            raise RuntimeError('test: final was rejected')
        visible[103] = content
        return SimpleNamespace(id=103)

    async def edit(*, content):
        visible[102] = content
        order.append('edit')

    async def delete():
        assert visible[103] == text
        del visible[102]
        order.append('delete')

    preview = SimpleNamespace(edit=edit, delete=delete)
    channel = SimpleNamespace(id=555, send=send, get_partial_message=lambda _: preview)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='***', extra={'notifications': 'important'}))
    def get_channel(channel_id):
        assert channel_id == 555, 'Preview edit, final send, and cleanup must all target the thread'
        return channel

    adapter._client = SimpleNamespace(get_channel=get_channel)
    consumer = GatewayStreamConsumer(adapter=adapter, chat_id='554', metadata={'thread_id': '555'},
                                     config=StreamConsumerConfig())
    assert await consumer._send_or_edit(text)
    original_record = adapter._record_response_async

    async def record(reply_to, result, content, final, metadata=None):
        if final and result.success:
            assert 102 not in visible, 'Remove the preview before bookkeeping can delay cleanup'
        return await original_record(reply_to, result, content, final, metadata)

    monkeypatch.setattr(adapter, '_record_response_async', record)
    assert await consumer._finalize_edit(text)
    assert order == (['final'] if final_fails else ['final', 'delete'])
    assert visible == {102 if final_fails else 103: text}


@pytest.mark.asyncio
async def test_notifications_important_applies_to_forum_starter_and_continuations(monkeypatch, tmp_path):
    import discord

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = DiscordAdapter(
        PlatformConfig(enabled=True, token="***", extra={"notifications": "important"})
    )
    continuation_send = AsyncMock(return_value=SimpleNamespace(id=202))
    thread_obj = SimpleNamespace(id=200, send=continuation_send)
    starter_msg = SimpleNamespace(id=201)
    create_thread = AsyncMock(
        return_value=SimpleNamespace(thread=thread_obj, message=starter_msg)
    )
    forum_channel = discord.ForumChannel()
    forum_channel.id = 777
    forum_channel.create_thread = create_thread
    adapter._client = SimpleNamespace(
        get_channel=lambda _cid: forum_channel,
        fetch_channel=AsyncMock(),
    )

    long_text = ("a" * 1950) + "\n\n" + ("b" * 200)

    # Interim forum post -> silent=True on starter and continuation
    res = await adapter.send("777", long_text)
    assert res.success is True
    assert create_thread.await_args.kwargs.get("silent") is True
    assert continuation_send.await_args.kwargs.get("silent") is True

    # Final forum post (notify=True) -> no silent kwarg on starter or continuation
    create_thread.reset_mock()
    continuation_send.reset_mock()
    res = await adapter.send("777", long_text, metadata={"notify": True})
    assert res.success is True
    assert "silent" not in create_thread.await_args.kwargs
    assert "silent" not in continuation_send.await_args.kwargs


def test_build_adapter_resolves_discord_notifications_mode(monkeypatch, tmp_path):
    from plugins.platforms.discord.adapter import _build_adapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_DISCORD_NOTIFICATIONS", raising=False)
    (tmp_path / "config.yaml").write_text(
        "display:\n  platforms:\n    discord:\n      notifications: important\n",
        encoding="utf-8",
    )

    adapter = _build_adapter(PlatformConfig(enabled=True, token="***"))
    assert adapter._notifications_mode == "important"

    # Env var overrides config.yaml
    monkeypatch.setenv("HERMES_DISCORD_NOTIFICATIONS", "all")
    adapter_env = _build_adapter(PlatformConfig(enabled=True, token="***"))
    assert adapter_env._notifications_mode == "all"

    # Invalid value falls back to "all"
    monkeypatch.setenv("HERMES_DISCORD_NOTIFICATIONS", "bogus")
    adapter_bad = _build_adapter(PlatformConfig(enabled=True, token="***"))
    assert adapter_bad._notifications_mode == "all"
