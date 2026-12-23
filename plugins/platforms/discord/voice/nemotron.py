"""Bounded chained microphone input to the private Nemotron SSH forward."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import struct
import subprocess
import tempfile
import uuid
import wave
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from plugins.platforms.discord.ffmpeg_utils import resolve_ffmpeg_executable
from plugins.platforms.discord.voice.receiver import ChainedPCM, VoiceReceiver

logger = logging.getLogger(__name__)
PORT = 18083
_LINE_LIMIT = 16384
_AUDIO_BLOCK = 3200
_COMMIT_TIMEOUT = 3.0


class StreamFailure(Exception):
    pass


class Utterance:
    """One bounded connection and stateful FFmpeg resampler per utterance."""

    def __init__(self, current: Callable[[], bool]):
        self.current = current
        self.offset = 0
        self.queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=8)
        self.task = asyncio.create_task(self._run())

    def feed(self, frame: ChainedPCM) -> bool:
        if frame.pcm is None or not frame.exact or frame.offset != self.offset or self.task.done():
            return False
        try:
            if frame.pcm:
                self.queue.put_nowait(frame.pcm)
            self.offset += len(frame.pcm)
            if frame.clip is not None:
                self.queue.put_nowait(None)
            return True
        except asyncio.QueueFull:
            return False

    def drop_pending(self) -> None:
        while not self.queue.empty():
            self.queue.get_nowait()

    def abort(self) -> None:
        self.drop_pending()
        if not self.task.done() and not self.task.cancelling():
            self.task.cancel()

    async def _run(self) -> tuple[str, bytes]:
        writer = proc = None
        tasks = []
        try:
            async with asyncio.timeout(38):
                async with asyncio.timeout(0.75):
                    reader, writer = await asyncio.open_connection('127.0.0.1', PORT, limit=_LINE_LIMIT)
                    await self._send(writer, op='start', version=1, id=uuid.uuid4().hex)
                proc = await asyncio.create_subprocess_exec(
                    resolve_ffmpeg_executable(), '-loglevel', 'error', '-nostdin',
                    '-probesize', '32', '-analyzeduration', '0', '-f', 's16le',
                    '-ar', '48000', '-ac', '2', '-i', 'pipe:0', '-ar', '16000',
                    '-ac', '1', '-f', 's16le', '-flush_packets', '1', 'pipe:1',
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                sent_finish = asyncio.Event()
                feed = asyncio.create_task(self._feed_resampler(proc))
                audio = asyncio.create_task(self._send_audio(proc, writer, sent_finish))
                replies = asyncio.create_task(self._read_final(reader, sent_finish))
                tasks.extend((feed, audio, replies))
                await asyncio.gather(*tasks)
                return replies.result(), audio.result()
        finally:
            # Abort, rather than flushing any queued audio after capture ownership was revoked.
            self.drop_pending()
            if writer is not None:
                writer.transport.abort()
            for task in tasks:
                task.cancel()
            if proc is not None:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                # Release pipe backpressure before waiting for process exit.
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.stdout is not None and not proc.stdout.at_eof():
                    await asyncio.gather(*tasks, return_exceptions=True)
                    with suppress(OSError, TimeoutError):
                        await asyncio.wait_for(proc.stdout.read(), 0.5)
                with suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), 0.5)
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _send(self, writer: asyncio.StreamWriter, **message) -> None:
        if not self.current():
            raise StreamFailure('revoked')
        writer.write((json.dumps(message, separators=(',', ':')) + '\n').encode('utf-8'))
        await asyncio.wait_for(writer.drain(), 0.75)

    async def _feed_resampler(self, proc: asyncio.subprocess.Process) -> None:
        stdin = proc.stdin
        assert stdin is not None
        while (block := await self.queue.get()) is not None:
            if not self.current():
                raise StreamFailure('revoked')
            stdin.write(block)
            await asyncio.wait_for(stdin.drain(), 0.75)
        stdin.close()

    async def _send_audio(self, proc, writer, sent_finish) -> bytes:
        digest = hashlib.sha256()
        total = 0
        while True:
            try:
                block = await proc.stdout.readexactly(_AUDIO_BLOCK)
                eof = False
            except asyncio.IncompleteReadError as exc:
                block, eof = exc.partial, True
            if block:
                total += len(block)
                if total > 30 * 16000 * 2 or len(block) % 2:
                    raise StreamFailure('invalid PCM')
                digest.update(block)
                await self._send(writer, op='audio', pcm=base64.b64encode(block).decode('ascii'))
            if eof:
                break
        if not total or await proc.wait() != 0:
            raise StreamFailure('resampler failure')
        sent_finish.set()
        await self._send(writer, op='finish')
        return digest.digest()

    @staticmethod
    async def _read_final(reader: asyncio.StreamReader, sent_finish: asyncio.Event) -> str:
        ready = False
        # The length limiter also bounds one oversized line; the message count bounds chatter.
        for _ in range(512):
            line = await reader.readline()
            if not line.endswith(b'\n'):
                break
            message = json.loads(line.decode('utf-8'))
            if not isinstance(message, dict):
                break
            kind, text = message.get('type'), message.get('text')
            if kind == 'ready' and not ready:
                ready = True
            elif kind == 'partial' and isinstance(text, str):
                continue  # Partials never enter a callback, log, history or Discord message.
            elif kind == 'final' and sent_finish.is_set() and isinstance(text, str):
                text = text.strip()
                if text and len(text) <= 4000:
                    return text
                raise StreamFailure('empty or oversized final')
            else:  # including busy and every other backend error
                break
        raise StreamFailure('backend did not complete')


def _canonical_digest(clip: bytes) -> bytes:
    """Independently run the unchanged legacy conversion, not the speculative stream."""
    with tempfile.TemporaryDirectory(prefix='discord-canonical-') as directory:
        path = str(Path(directory) / 'capture.wav')
        VoiceReceiver.pcm_to_wav(clip, path)
        with wave.open(path, 'rb') as wav:
            return hashlib.sha256(wav.readframes(wav.getnframes())).digest()


def _audible(clip: bytes) -> bool:
    # Silence (including digital comfort noise) need not trigger retry notices. This
    # check is for notices only; it does not change the receiver endpoint or trim PCM.
    return any(abs(sample) >= 512 for (sample,) in struct.iter_unpack('<h', clip))


class ChainedInput:
    """Single flight per guild; the listener continues polling while a final is pending."""

    def __init__(self, adapter, guild_id: int, receiver: VoiceReceiver):
        self.adapter, self.guild_id, self.receiver = adapter, guild_id, receiver
        self.key = None
        self.stream: Utterance | None = None
        self.commit: asyncio.Task | None = None
        self.commit_stream: Utterance | None = None
        self.committing: Callable[[], bool] | None = None
        self.retiring: asyncio.Task | None = None
        self.notice: asyncio.Task | None = None
        self.retry_at = 0.0
        self.capture_generation = None
        self.gate_version = getattr(adapter, '_live_gate_version', None)

    async def __aenter__(self):
        self.enable_capture()
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self) -> None:
        self.receiver.set_chained_capture()
        self._abandon()
        commit_worker = self._cancel_commit()
        self.commit_stream = None
        tasks = {t for t in (self.retiring, self.commit, self.notice, commit_worker) if t is not None}
        self.retiring = self.commit = self.notice = self.committing = None
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _abandon(self) -> None:
        if self.stream is not None:
            self.stream.abort()
            self.retiring = self.stream.task
            self.stream = self.key = None

    def _capture_generation(self):
        if (self.adapter._voice_receivers.get(self.guild_id) is self.receiver
                and self.adapter.voice_realtime_session(self.guild_id) is None):
            return self.adapter.voice_call_generation(self.guild_id)
        return None

    def _speaker_allowed(self, user_id: int) -> bool:
        try:
            return self.adapter._chained_voice_speaker_allowed(self.guild_id, user_id) is True
        except Exception:
            return False  # An unavailable policy is not a grant.
        finally:
            version = getattr(self.adapter, '_live_gate_version', None)
            if version != self.gate_version:
                self.gate_version = version
                self.receiver.update_capture_grants(frozenset())

    def _cancel_commit(self) -> asyncio.Task | None:
        if self.commit is not None and not self.commit.done() and not self.commit.cancelling():
            self.commit.cancel()
        if self.commit_stream is not None:
            self.commit_stream.abort()
            return self.commit_stream.task
        return None

    def _capture_allowed(self, user_id: int) -> bool:
        generation = self._capture_generation()
        if generation is None or generation != self.capture_generation:
            self.receiver.update_capture_grants(frozenset())
            return False
        if self._speaker_allowed(user_id):
            return True
        self.receiver.revoke_capture_grant(user_id)
        return False

    def enable_capture(self) -> None:
        if not self.receiver.chained_input:
            self.receiver.set_chained_capture(True)
            self._refresh_grants()

    def _refresh_grants(self) -> None:
        generation = self._capture_generation()
        if generation != self.capture_generation:
            self.receiver.update_capture_grants(frozenset())
            self.capture_generation = generation
        grants = frozenset()
        if generation is not None:
            channel = self.adapter._voice_clients[self.guild_id].channel
            grants = frozenset(uid for uid in getattr(channel, 'voice_states', {})
                               if self._speaker_allowed(uid))
        self.receiver.update_capture_grants(grants)

    def _current(self, binding, frame: ChainedPCM) -> bool:
        generation, epoch, pause = binding
        return (generation is not None and generation == self.capture_generation
                and self._capture_allowed(frame.user_id)
                and self.receiver.stream_is_current(epoch, pause, frame.ssrc, frame.user_id))

    async def poll(self) -> None:
        self.enable_capture()
        self._refresh_grants()
        if self.committing is not None and not self.committing():
            if task := self._cancel_commit():
                self.retiring = task
            self.committing = None
        if self.commit is not None and self.commit.done():
            self.commit_stream = self.committing = None
        generation = self.capture_generation
        epoch, pause, frames = self.receiver.poll_chained_pcm()
        binding = (generation, epoch, pause)
        active = {(binding, f.ssrc, f.user_id) for f in frames}
        if self.key not in active:
            self._abandon()
        # Finish or update the owner first; another speaker must not displace it.
        for frame in sorted(frames, key=lambda f: (binding, f.ssrc, f.user_id) != self.key):
            self._poll_frame(binding, frame)

    def _poll_frame(self, binding, frame: ChainedPCM) -> None:
        key = (binding, frame.ssrc, frame.user_id)

        def current():
            return self._current(binding, frame)

        if not current():
            if self.key == key:
                self._abandon()
            return
        if ((self.commit is not None and not self.commit.done())
                or (self.retiring is not None and not self.retiring.done())
                or (self.stream is not None and self.key != key)):
            if frame.clip is not None and (self.notice is None or self.notice.done()):
                self.notice = asyncio.create_task(self._retry(frame.clip, current))
                self.notice.add_done_callback(self._consume_failure)
            return  # Never delay the capture loop or queue another utterance.
        if self.stream is None and frame.offset == 0 and frame.pcm:
            self.stream, self.key = Utterance(current), key
            self.stream.task.add_done_callback(self._consume_failure)
        stream = self.stream if self.key == key else None
        if stream is not None and not stream.feed(frame):
            self._abandon()
            stream = None
        if frame.clip is not None:
            if stream is not None:
                if stream.offset != len(frame.clip):
                    self._abandon()
                    stream = None
                else:
                    self.stream = self.key = None
            self.adapter._reset_voice_timeout(self.guild_id)
            self.commit = asyncio.create_task(self._commit(binding[0], frame, current, stream))
            self.commit_stream = stream
            self.committing = current
            self.commit.add_done_callback(self._consume_failure)

    @staticmethod
    def _consume_failure(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()

    async def _commit(self, generation: str, frame: ChainedPCM, current, stream: Utterance | None):
        from speech.voice_mode_transcript import is_whisper_hallucination

        clip = frame.clip
        assert clip is not None
        try:
            if stream is None:
                raise StreamFailure('inexact or busy')
            async with asyncio.timeout(_COMMIT_TIMEOUT):
                text, digest = await stream.task
                if not current():
                    return
                if digest != await asyncio.to_thread(_canonical_digest, clip):
                    raise StreamFailure('canonical PCM mismatch')
                if is_whisper_hallucination(text):
                    raise StreamFailure('discarded recognition')
        except (StreamFailure, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            logger.debug('Discord Nemotron utterance not committed (%s)', type(exc).__name__)
            await self._retry(clip, current)
            return
        if current() and self.adapter._voice_input_callback:
            self.committing = None  # Existing hook owns the turn; this guard only fences its admission.
            await self.adapter._voice_input_callback(
                guild_id=self.guild_id, user_id=frame.user_id, transcript=text,
                call_generation=generation, capture_is_current=current,
            )

    async def _retry(self, clip: bytes, current) -> None:
        # Check twice across the worker await; never notify an old or revoked call.
        loop = asyncio.get_running_loop()
        if loop.time() < self.retry_at or not current() or not await asyncio.to_thread(_audible, clip):
            return
        if not current():
            return
        self.retry_at = loop.time() + 30
        await self.adapter._notify_chained_voice_retry(self.guild_id, current)
