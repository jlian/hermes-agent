"""Quiet provider captions in the bound Discord thread."""

import re
from collections import deque
from dataclasses import dataclass

CAPTION_PREFIX = '[Voice] '
CAPTION_MIC = '🎙️'
CAPTION_GAP_MS = 900
CAPTION_EMOJI = re.compile(r'<a?:[a-zA-Z0-9_]{2,32}:[0-9]{17,20}>')


def is_caption_message(message):
    text = message.content
    if text.startswith(CAPTION_PREFIX):
        return True
    flags = getattr(message, 'flags', None)
    return bool(flags and flags.suppress_notifications and flags.suppress_embeds and text.endswith('*')
                and (text.startswith(('*', f'{CAPTION_MIC} ')) or CAPTION_EMOJI.match(text)))


@dataclass(eq=False)
class _Caption:
    side: str
    end_ms: int
    raw: str = ''
    seen: int = 0
    offset: int = 0
    message: object = None
    shown: str = ''
    sealed: bool = False


class LiveCaptions:
    """Publish provider fragments by speaker, independently of audio playout."""

    def __init__(self, client, guild_id, text_id, owner_id, *, config, is_current, on_post,
                 caller_emoji=None):
        self.client, self.guild_id, self.text_id, self.owner_id = client, guild_id, text_id, owner_id
        self.is_current, self.on_post = is_current, on_post
        self.pending = deque()
        self.active = {}
        self.caller_emoji = (caller_emoji if isinstance(caller_emoji, str) and CAPTION_EMOJI.fullmatch(caller_emoji)
                             else None)
        self.interval = max(.2, config.edit_interval)
        self.threshold = max(1, config.buffer_threshold)
        self.last = float('-inf')
        self.backing_off = self.disabled = False

    def append(self, side, start_ms, end_ms, delta):
        if self.disabled or not delta:
            return
        segment = self.active.get(side)
        new_phrase = segment is None or start_ms - segment.end_ms >= CAPTION_GAP_MS
        if new_phrase and any(char.isalnum() for char in delta):
            if segment is not None:
                segment.sealed = True
            segment = self.active[side] = _Caption(side, end_ms)
            self.pending.append(segment)
        elif segment is None:
            return  # Orphan punctuation or whitespace cannot open a post.
        elif not new_phrase:
            segment.end_ms = max(end_ms, segment.end_ms)
        # A late punctuation delta belongs to the old phrase and does not bridge the gap.
        segment.raw += delta
        if len(self.pending) > 64 or len(segment.raw) > 65_536:
            self.disabled = True
            self.pending.clear()
            self.active.clear()

    def _next(self, now):
        from gateway.stream_edit import edit_due

        elapsed = now - self.last
        if self.disabled or (self.backing_off and elapsed < self.interval):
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
        try:
            channel = await _bound_channel(self.client, self.guild_id, self.text_id, self.is_current)
            if channel is None:
                self.disabled = True
                return
            caller = _bound_caller(channel, self.owner_id, self.is_current)
            if caller is None:
                self.disabled = True
                return
            prefix = ''
            if head.side == 'input' and self.caller_emoji:
                prefix = f'{self.caller_emoji} '
            elif head.side == 'input':
                name = ' '.join(redact_for_egress(caller.display_name, urls=True).split())
                prefix = f'{CAPTION_MIC} {discord.utils.escape_markdown(name)}: '
            safe, end = redact_settled(raw, '', done=sealed)
            safe = redact_for_egress(safe[:end], urls=True).strip()
            escape = discord.utils.escape_markdown
            # Keep full chunks in place; only the newest chunk is editable.
            width = 2000 - utf16_len(prefix) - 2
            tail = safe[head.offset:]
            while tail:
                chunk = fit_prefix(tail, width, lambda text: utf16_len(escape(text)), suffix='')
                if not any(char.isalnum() for char in chunk):
                    break  # Never post a punctuation-only rollover.
                content = f'{prefix}*{escape(chunk.strip())}*'
                if _bound_caller(channel, self.owner_id, self.is_current) is None:
                    self.disabled = True
                    return
                if head.message is None:
                    head.message = await _send_quiet(channel, content)
                    self.on_post(head.message)
                elif head.shown != content:
                    await head.message.edit(content=content, allowed_mentions=discord.AllowedMentions.none())
                head.shown = content
                tail = tail[len(chunk):]
                if any(char.isalnum() for char in tail):
                    head.offset += len(chunk)
                    head.message = None
                else:
                    break
            head.seen = len(raw)
            if not self.disabled:
                self.pending.remove(head)
                if not sealed:
                    self.pending.append(head)
            self.last, self.backing_off = now, False
        except (discord.HTTPException, discord.RateLimited) as exc:
            if getattr(exc, 'status', None) != 429 and not isinstance(exc, discord.RateLimited):
                raise
            self.interval = edit_backoff(self.interval, getattr(exc, 'retry_after', None))
            self.last, self.backing_off = now, True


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


async def _send_quiet(channel, content):
    import discord

    return await channel.send(content, silent=True, suppress_embeds=True,
                              allowed_mentions=discord.AllowedMentions.none())
