"""Conservative Foundry captions on the provider clock, verified at packet handoff."""

from collections import deque
from difflib import SequenceMatcher
from pathlib import Path
import re
import subprocess

_WORDS = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_MODEL = Path('/usr/share/pocketsphinx/model/en-us')
_MAX_PCM = 12 * 192_000
def _words(text):
    return _WORDS.findall(text.casefold().replace('’', "'"))


def readable_voice_notes(events):
    """Project non-consult dialogue; use only independently backed assistant text."""
    omitted = {(e['side'], tuple(e['fragment'])) for e in events if e['type'] == 'dialogue_omit'}
    verified = {tuple(e['fragment']) for e in events if e['type'] == 'settled_output'}
    rows = sorted((e for e in events if e['type'] in {'input', 'output'}), key=lambda e: e['fragment'][0])
    groups = []
    open_lines = {}
    for row in rows:
        side = row['type']
        part = tuple(row['fragment'])
        if (side, part) in omitted or (side == 'output' and part not in verified):
            open_lines.pop(side, None)  # Do not stitch over an unverified caption gap.
            continue
        speaker = 'Caller' if side == 'input' else 'Clawsita'
        prior = open_lines.get(side)
        if prior is not None and part[0] - prior[0] <= 900:
            line = prior[1]
            line[1] += part[2]
        else:
            line = [speaker, part[2]]
            groups.append(line)
        open_lines[side] = (part[1], line)
    return [(label, ' '.join(text.split())) for label, text in groups if text.strip()]


TRANSCRIPT_HEADING = '**Voice transcript (partial)**'


class SettledCaptionCursor:
    """Claim the next quiet exchange once, never retry an ambiguous Discord send."""

    def __init__(self):
        self._through = 0

    def take(self, events, confirmed, *, quiet, busy=False, skip_unverified=False):
        if not quiet or busy or len(events) == self._through:
            return None
        batch = events[self._through:]
        kinds = {event['type'] for event in batch}
        if not {'input', 'output'} <= kinds:
            return None
        batch += [{'type': 'settled_output', 'fragment': part} for part in confirmed]
        speakers = {speaker for speaker, _ in readable_voice_notes(batch)}
        if speakers != {'Caller', 'Clawsita'}:
            if skip_unverified:
                self._through = len(events)
            return None
        self._through = len(events)
        return batch


async def publish_voice_transcript(client, guild_id, text_id, owner_id, events, *, is_current=None):
    import discord
    from agent.redact import redact_for_egress
    from .azure_gpt_live import voice_history_readable

    if client is None or not text_id:
        return None
    rows = readable_voice_notes(events)
    if not rows:
        return None
    content = TRANSCRIPT_HEADING
    for label, text in rows:
        text = discord.utils.escape_markdown(redact_for_egress(text, urls=True), as_needed=True)
        line = f'\n**{label}:** {text}'
        if len(content) + len(line) > 1760:
            if content == TRANSCRIPT_HEADING:
                content += line[:1760 - len(content)].rstrip() + '…'
            content += '\n*Transcript shortened.*'
            break
        content += line

    text_id = int(text_id)
    channel = client.get_channel(text_id) or await client.fetch_channel(text_id)
    guild = getattr(channel, 'guild', None)
    if guild is None or getattr(channel, 'id', None) != text_id or guild.id != guild_id:
        return None
    send = getattr(channel, 'send', None)
    if not callable(send) or not voice_history_readable(channel, guild.get_member(owner_id)):
        return None
    if guild.me is None:
        return None
    perms = channel.permissions_for(guild.me)
    thread = isinstance(channel, discord.Thread)
    if not perms.view_channel or not (perms.send_messages_in_threads if thread else perms.send_messages):
        return None
    if (thread and (channel.archived or channel.locked)) or (is_current is not None and not is_current()):
        return None
    return await send(content, silent=True, suppress_embeds=True, allowed_mentions=discord.AllowedMentions.none())


def recognize_played_pcm(pcm):
    """Local only. No fallback to a cloud STT provider and no wave file."""
    if not pcm or not (_MODEL / 'en-us').is_dir():
        return ''
    try:
        result = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-threads', '1',
                                 '-f', 's16le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
                                 '-af', f'asr=rate=16000:hmm={_MODEL}/en-us:dict={_MODEL}/cmudict-en-us.dict:'
                                        f'lm={_MODEL}/en-us.lm.bin,ametadata=mode=print:key=lavfi.asr.text:file=-',
                                 '-f', 'null', '-'], input=pcm + bytes(384_000), capture_output=True, timeout=6)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    if result.returncode:
        return ''
    return ' '.join(line.removeprefix('lavfi.asr.text=') for line in result.stdout.decode(errors='replace').splitlines()
                    if line.startswith('lavfi.asr.text='))


class PlaybackCaptions:
    def __init__(self):
        self._queued = deque()
        self._sent = deque(maxlen=256)
        self._verified = deque(maxlen=128)
        self._pcm = bytearray()

    def capture(self, pcm):
        # Do not keep whole calls or replay a clipped tail as a fresh utterance.
        self._pcm.extend(pcm[:max(0, _MAX_PCM - len(self._pcm))])

    def take_pcm(self):
        pcm = bytes(self._pcm)
        self._pcm.clear()
        return pcm

    def confirm_transcript(self, fragments, local_text):
        words = _words(local_text)
        if len(words) < 2:
            return
        # Tokenize the joined stream: GPT-Live can split a word across fragments.
        # A misrecognition must not throw away surrounding independently matched words.
        chunks = []
        bounds = []
        offset = 0
        for part in fragments:
            text = part[2].casefold().replace('’', "'")
            chunks.append(text)
            bounds.append((offset, offset + len(text), part))
            offset += len(text)
        tokens = list(_WORDS.finditer(''.join(chunks)))
        flat = [match[0] for match in tokens]
        confirmed = set()
        for i, j, count in SequenceMatcher(None, flat, words, autojunk=False).get_matching_blocks():
            if count < (2 if count == len(words) else 3):
                continue
            phrase = flat[i:i + count]
            if sum(flat[k:k + count] == phrase for k in range(len(flat) - count + 1)) != 1:
                continue
            if sum(words[k:k + count] == phrase for k in range(len(words) - count + 1)) != 1:
                continue
            confirmed.update(range(i, i + count))
        for start, end, part in bounds:
            overlaps = {i for i, token in enumerate(tokens) if token.start() < end and start < token.end()}
            if overlaps and overlaps <= confirmed and part not in self._verified:
                self._verified.append(part)

    def feed(self, begin, end, start_ms, end_ms):
        # Do not extrapolate on a clock that the provider did not send. The
        # transcoder emits 192 bytes per millisecond of Discord PCM.
        if (type(start_ms) is int and type(end_ms) is int and 0 <= start_ms < end_ms
                and abs((end - begin) / 192 - (end_ms - start_ms)) <= 2):
            self._queued.append((begin, end, start_ms, end_ms))

    def discard(self):
        self._queued.clear()

    def packet(self, begin, end):
        while self._queued and self._queued[0][0] < end:
            low, high, start, stop = self._queued[0]
            if high > begin:
                left = start + (stop - start) * (max(low, begin) - low) / (high - low)
                right = start + (stop - start) * (min(high, end) - low) / (high - low)
                if self._sent and self._sent[-1][0] <= left <= self._sent[-1][1]:
                    left, right = self._sent[-1][0], max(right, self._sent[-1][1])
                    self._sent.pop()
                self._sent.append((left, right))
            if high > end:
                break
            self._queued.popleft()

    def eligible(self, fragments):
        return [part for part in fragments if part[0] < part[1]
                and (part in self._verified or any(start <= part[0] and part[1] <= end for start, end in self._sent))]
