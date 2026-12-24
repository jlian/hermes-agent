"""Quiet provider captions in the bound Discord thread."""

import asyncio
import logging
import re
from collections import deque
from dataclasses import dataclass
from uuid import uuid4

from aiohttp import ClientError

CAPTION_PREFIX = '[Voice] '
CAPTION_MIC = '🎙️'
CAPTION_ASSISTANT = '🤖'
# Matches openai/openai-live-console: GPT-Live transcript fragments follow audio
# cadence, not turns, so grouping is a display heuristic.
CAPTION_GAP_MS = 1800
CAPTION_GROUP_GAP_MS = 7000
CAPTION_EMOJI = re.compile(r'<a?:[a-zA-Z0-9_]{2,32}:[0-9]{17,20}>')
log = logging.getLogger(__name__)


def is_caption_message(message):
    text = message.content
    if text.startswith(CAPTION_PREFIX):
        return True
    flags = getattr(message, 'flags', None)
    return bool(flags and flags.suppress_notifications and flags.suppress_embeds and text.endswith('*')
                and (text.startswith(('*', f'{CAPTION_MIC} ', f'{CAPTION_ASSISTANT} ')) or CAPTION_EMOJI.match(text)))


@dataclass(eq=False)
class _Caption:
    side: str
    start_ms: int
    end_ms: int
    raw: str = ''
    seen: int = 0
    offset: int = 0
    message: object = None
    shown: str = ''
    sealed: bool = False
    dropped: bool = False
    nonce: str | None = None
    nonce_at: float = 0
    failures: int = 0
    show_avatar: bool | None = None


class LiveCaptions:
    """Publish provider fragments by speaker, independently of audio playout."""

    def __init__(self, client, guild_id, text_id, owner_id, *, config, is_current, on_post,
                 caller_emoji=None, assistant_emoji=None):
        self.client, self.guild_id, self.text_id, self.owner_id = client, guild_id, text_id, owner_id
        self.is_current, self.on_post = is_current, on_post
        self.pending = deque()
        self.active = {}
        self.avatars = {side: emoji for side, emoji in (('input', caller_emoji), ('output', assistant_emoji))
                        if isinstance(emoji, str) and CAPTION_EMOJI.fullmatch(emoji)}
        self.last_posted: _Caption | None = None
        self.interval = max(.2, config.edit_interval)
        self.threshold = max(1, config.buffer_threshold)
        self.last = float('-inf')
        self.retry_at = float('-inf')
        self.backing_off = self.disabled = False

    def append(self, side, start_ms, end_ms, delta):
        if self.disabled or not delta:
            return
        segment = self.active.get(side)
        new_phrase = segment is None or start_ms - segment.end_ms >= CAPTION_GAP_MS
        if new_phrase and any(char.isalnum() for char in delta):
            if segment is not None:
                segment.sealed = True
            segment = self.active[side] = _Caption(side, start_ms, end_ms)
            self.pending.append(segment)
        elif segment is None:
            return  # Orphan punctuation or whitespace cannot open a post.
        elif not new_phrase:
            segment.end_ms = max(end_ms, segment.end_ms)
        if segment.dropped:
            return
        # A late punctuation delta belongs to the old phrase and does not bridge the gap.
        segment.raw += delta
        if len(self.pending) > 64 or len(segment.raw) > 65_536:
            self.disabled = True
            self.pending.clear()
            self.active.clear()

    def _next(self, now):
        from gateway.stream_edit import edit_due

        elapsed = now - self.last
        if self.disabled or now < self.retry_at or (self.backing_off and elapsed < self.interval):
            return None
        for caption in self.pending:
            size = len(caption.raw) - caption.seen
            if caption.sealed or (size and (caption.message is None or (
                    elapsed >= .2 and edit_due(elapsed, size, self.interval, self.threshold,
                                              backing_off=self.backing_off)))):
                return caption
        return None

    def ready(self, now):
        return self._next(now) is not None

    def _drop(self, caption):
        if not self.disabled:
            self.pending.remove(caption)
        caption.dropped = True
        caption.raw = ''

    async def flush(self, now):
        import discord
        from agent.redact import redact_for_egress
        from gateway.platforms.base import fit_prefix, utf16_len
        from gateway.stream_consumer_redact import redact_settled
        from gateway.stream_edit import edit_backoff

        head = self._next(now)
        if head is None:
            return
        raw, sealed = head.raw, head.sealed
        editing = False
        try:
            channel = await asyncio.wait_for(
                _bound_channel(self.client, self.guild_id, self.text_id, self.is_current), 3)
            if channel is None:
                self.disabled = True
                return
            caller = _bound_caller(channel, self.owner_id, self.is_current)
            if caller is None:
                self.disabled = True
                return
            if head.show_avatar is None:
                previous = self.last_posted
                head.show_avatar = (previous is None or previous.side != head.side
                                    or head.start_ms - previous.end_ms >= CAPTION_GROUP_GAP_MS)
            prefix = ''
            if head.show_avatar and (avatar := self.avatars.get(head.side)):
                prefix = f'{avatar} '
            elif head.show_avatar and head.side == 'input':
                name = ' '.join(redact_for_egress(caller.display_name, urls=True).split())
                prefix = f'{CAPTION_MIC} {discord.utils.escape_markdown(name)}: '
            elif head.show_avatar:
                prefix = f'{CAPTION_ASSISTANT} '
            safe, end = redact_settled(raw, '', done=sealed)
            safe = redact_for_egress(safe[:end], urls=True).strip()
            escape = discord.utils.escape_markdown
            # Keep full chunks in place; only the newest chunk is editable.
            tail = safe[head.offset:]
            while tail:
                width = 2000 - utf16_len(prefix) - 2
                chunk = fit_prefix(tail, width, lambda text: utf16_len(escape(text)), suffix='')
                if not any(char.isalnum() for char in chunk):
                    break  # Never post a punctuation-only rollover.
                content = f'{prefix}*{escape(chunk.strip())}*'
                if _bound_caller(channel, self.owner_id, self.is_current) is None:
                    self.disabled = True
                    return
                if head.message is None:
                    # discord.py sets enforce_nonce for an explicit nonce. Only retry within
                    # a short window, well inside Discord's recent-nonce deduplication window.
                    if head.nonce is None:
                        head.nonce, head.nonce_at = uuid4().hex[:24], now
                    elif now - head.nonce_at >= 30:
                        self._drop(head)
                        return
                    head.message = await asyncio.wait_for(_send_quiet(channel, content, nonce=head.nonce), 3)
                    head.shown = getattr(head.message, 'content', content)
                    self.last_posted = head
                    self.on_post(head.message)
                if head.shown != content:
                    if self.disabled or _bound_caller(channel, self.owner_id, self.is_current) is None:
                        self.disabled = True
                        return
                    editing = True
                    await asyncio.wait_for(
                        head.message.edit(content=content, allowed_mentions=discord.AllowedMentions.none()), 3)
                    editing = False
                head.shown = content
                head.failures = 0
                tail = tail[len(chunk):]
                if any(char.isalnum() for char in tail):
                    head.offset += len(chunk)
                    head.message = None
                    head.nonce = None
                    head.show_avatar = False
                    prefix = ''
                else:
                    break
            head.seen = len(raw)
            if not self.disabled:
                self.pending.remove(head)
                if not sealed:
                    self.pending.append(head)
            self.last, self.backing_off = now, False
        except (discord.HTTPException, discord.RateLimited, TimeoutError, OSError, ClientError) as exc:
            status = getattr(exc, 'status', None)
            if status == 429 or isinstance(exc, discord.RateLimited):
                self.interval = edit_backoff(self.interval, getattr(exc, 'retry_after', None))
                self.last, self.backing_off = now, True
            elif editing and status == 404:
                self._drop(head)  # Do not recreate a caption deleted from Discord.
            elif (status is not None and 500 <= status < 600) or (
                    status is None and isinstance(exc, (TimeoutError, OSError, ClientError))):
                head.failures += 1
                self.retry_at = now + min(4, 2 ** (head.failures - 1))
                log.warning('Discord voice caption delivery delayed (%s; attempt %d)', status or type(exc).__name__,
                            head.failures)
                if head.failures >= 3:
                    self._drop(head)
            else:
                raise


async def send_bound_voice_text(client, guild_id, text_id, owner_id, content, *, is_current=None):
    """Quiet text to the call's original binding only, subject to current access."""
    channel = await _bound_channel(client, guild_id, text_id, is_current)
    if channel is not None and _bound_caller(channel, owner_id, is_current) is not None:
        return await _send_quiet(channel, content)
    return None


async def _bound_channel(client, guild_id, text_id, is_current):
    if client is None or not text_id or (is_current is not None and not is_current()):
        return None
    text_id = int(text_id)
    channel = client.get_channel(text_id) or await client.fetch_channel(text_id)
    guild = getattr(channel, 'guild', None)
    if guild is None or getattr(channel, 'id', None) != text_id or guild.id != guild_id:
        return None
    return channel


def _bound_caller(channel, owner_id, is_current):
    import discord
    from .azure_gpt_live import voice_history_readable

    guild = channel.guild
    caller = guild.get_member(owner_id)
    if not callable(getattr(channel, 'send', None)) or not voice_history_readable(channel, caller):
        return None
    if guild.me is None:
        return None
    perms = channel.permissions_for(guild.me)
    thread = isinstance(channel, discord.Thread)
    if not perms.view_channel or not (perms.send_messages_in_threads if thread else perms.send_messages):
        return None
    if (thread and (channel.archived or channel.locked)) or (is_current is not None and not is_current()):
        return None
    return caller


async def _send_quiet(channel, content, **kwargs):
    import discord

    return await channel.send(content, silent=True, suppress_embeds=True,
                              allowed_mentions=discord.AllowedMentions.none(), **kwargs)
