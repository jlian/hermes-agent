"""The bounded, permission-checked Discord text that seeds a new provider session."""
from __future__ import annotations

_BRIDGE_NOTICES = ('Joined voice channel ', 'Left voice channel.', 'Voice will disconnect in about ',
                   'Voice disconnected due to inactivity.', '**Voice transcript (partial)**')


def voice_history_readable(channel, member):
    permissions_for = getattr(channel, 'permissions_for', None)
    if not callable(permissions_for) or member is None:
        return False
    perms = permissions_for(member)
    private = callable(getattr(channel, 'is_private', None)) and channel.is_private()
    return (perms.view_channel and perms.read_message_history
            and (not private or perms.manage_threads or channel.get_member(member.id) is not None))


async def seed_visible_history(channel, member, bot_id):
    """The newest visible Discord text, with the same size limits as Desktop."""
    from agent.redact import redact_for_egress
    from ..foundry_captions import is_caption_message

    if not voice_history_readable(channel, member):
        return []
    items = []
    budget = 6000
    async for msg in channel.history(limit=50):
        if (msg.is_system() or msg.webhook_id or msg.interaction_metadata or msg.components
                or (msg.author.bot and msg.author.id != bot_id)):
            continue
        if msg.author.id == bot_id and (is_caption_message(msg) or msg.content.startswith(_BRIDGE_NOTICES)):
            continue
        text = ' '.join(redact_for_egress(msg.content, urls=True).split())[:1200]
        if not text:
            continue
        if budget < len(text) or len(items) == 24:
            break
        budget -= len(text)
        assistant = msg.author.id == bot_id
        items.append({'type': 'message', 'role': 'assistant' if assistant else 'user',
                      'content': [{'type': 'output_text' if assistant else 'input_text', 'text': text}]})
    return list(reversed(items)) if voice_history_readable(channel, member) else []
