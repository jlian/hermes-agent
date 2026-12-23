"""Defensive checks: failed transport and PCM captured before an authorization grant."""
import asyncio
import socket
import threading

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.discord.voice import nemotron
from tests.plugins.test_discord_nemotron_input import capture, frames


@pytest.mark.asyncio
async def test_connect_refused_never_submits_turn(capture, monkeypatch):
    adapter, receiver, now, push, sink, notices = capture
    adapter.config = PlatformConfig(enabled=True, extra={'nemotron_streaming': True})
    batch = []
    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', lambda *a: batch.append(a))
    with socket.socket() as unlistening:
        unlistening.bind(('127.0.0.1', 0))
        monkeypatch.setattr(nemotron, 'PORT', unlistening.getsockname()[1])
        listener = asyncio.create_task(adapter._voice_listen_loop(7))
        try:
            async with asyncio.timeout(6):
                while not receiver.chained_input:
                    await asyncio.sleep(.01)
                push(frames(35))
                now[0] += 1.51
                while not notices:
                    await asyncio.sleep(.01)
                assert not sink and not batch and len(notices) == 1
                assert notices[0][1]['silent'] is True
                assert notices[0][1]['allowed_mentions'].to_dict() == {'parse': []}
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)


@pytest.mark.asyncio
async def test_pregrant_pcm_must_not_enter_transport_queue(capture, monkeypatch):
    adapter, receiver, _, push, _, _ = capture
    grants = set()
    adapter._voice_input_authorizer = lambda guild, user: (guild, user) in grants
    denied_prefix = b''.join(frames(20))
    sent_to_resampler_queue = []
    orig_feed = nemotron.Utterance.feed

    def observe(self, frame):
        sent_to_resampler_queue.append(frame.pcm)
        return orig_feed(self, frame)

    async def no_network(self):
        await asyncio.Event().wait()

    monkeypatch.setattr(nemotron.Utterance, 'feed', observe)
    monkeypatch.setattr(nemotron.Utterance, '_run', no_network)
    async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
        push([denied_prefix[i:i + 3840] for i in range(0, len(denied_prefix), 3840)])
        await chained.poll()
        assert not sent_to_resampler_queue
        grants.add((7, 42))
        push(frames(15, 20))
        await chained.poll()
    bad = b''.join(chunk for chunk in sent_to_resampler_queue if chunk)
    assert not bad, (
        f'{len(denied_prefix)} bytes captured before authorization entered the resampler queue')


@pytest.mark.asyncio
async def test_regrant_drops_queued_old_pcm_and_resets_decoder(capture, monkeypatch):
    adapter, receiver, _, push, _, _ = capture
    authorized = True
    adapter._voice_input_authorizer = lambda *_: authorized
    async def no_network(self):
        await asyncio.Event().wait()
    monkeypatch.setattr(nemotron.Utterance, '_run', no_network)
    async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
        push(frames(30))
        await chained.poll()
        old = chained.stream
        assert old and old.queue.qsize() == 1
        assert 42 in receiver._decoders
        authorized = False
        await chained.poll()
        assert old.queue.empty(), 'revoked PCM remains queued'
        assert 42 not in receiver._decoders, 'revoked decoder remains'
        authorized = True
        await chained.poll()  # a grant reaches the receiver on the loop's next capture poll
        push(frames(30, 100))
        await asyncio.gather(old.task, return_exceptions=True)
        await chained.poll()
        assert chained.stream is not None and chained.stream is not old
        assert chained.stream.queue.get_nowait() == b''.join(frames(30, 100))


@pytest.mark.asyncio
async def test_regrant_cannot_resurrect_held_final(capture, monkeypatch):
    adapter, receiver, now, push, sink, _ = capture
    authorized = True
    adapter._voice_input_authorizer = lambda *_: authorized
    release = asyncio.Event()
    async def held_final(self):
        await release.wait()
        return 'Old final must be discarded.', b'canonical'
    monkeypatch.setattr(nemotron.Utterance, '_run', held_final)
    monkeypatch.setattr(nemotron, '_canonical_digest', lambda _: b'canonical')
    async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
        push(frames(35))
        now[0] += 1.51
        await chained.poll()
        commit = chained.commit
        current = chained.committing
        assert commit and current and current()
        authorized = False
        await chained.poll()  # the next capture tick observes the denial
        authorized = True
        await chained.poll()
        release.set()
        await asyncio.gather(commit, return_exceptions=True)
        assert not current() and not sink, 'regrant resurrected a revoked final'


@pytest.mark.asyncio
async def test_unmapped_sole_speaker_pcm_never_becomes_eligible(capture, monkeypatch):
    from types import SimpleNamespace
    adapter, receiver, _, push, _, _ = capture
    receiver._vc.user = SimpleNamespace(id=999)
    receiver._vc.channel.members = [SimpleNamespace(id=42, bot=False)]
    receiver._vc.channel.voice_states.pop(43)
    real_map = receiver.map_ssrc
    monkeypatch.setattr(receiver, 'map_ssrc', lambda *_: None)
    async def no_network(self):
        await asyncio.Event().wait()
    monkeypatch.setattr(nemotron.Utterance, '_run', no_network)
    async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
        push(frames(20))
        real_map(42, 42)
        push(frames(15, 20))
        await chained.poll()
        assert chained.stream is None, 'inferred pre-SPEAKING audio entered a stream'


@pytest.mark.asyncio
async def test_udp_worker_does_not_reauthorize_or_restamp_waiting_ciphertext(capture, monkeypatch):
    adapter, receiver, _, push, _, _ = capture
    owner = threading.get_ident()
    authorized = False
    thread_ids = []
    def policy(*_):
        thread_ids.append(threading.get_ident())
        return authorized
    adapter._voice_input_authorizer = policy
    async def no_network(self):
        await asyncio.Event().wait()
    monkeypatch.setattr(nemotron.Utterance, '_run', no_network)

    def worker_push(pcm):
        # Join without yielding: the event loop cannot see queued callbacks before the grant.
        worker = threading.Thread(target=push, args=(pcm,))
        worker.start()
        worker.join(1)
        assert not worker.is_alive()

    async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
        worker_push(frames(30))
        authorized = True
        await chained.poll()
        await asyncio.sleep(0)
        await chained.poll()
        assert chained.stream is None and 42 not in receiver._decoders

        worker_push(frames(30, 100))
        authorized = False
        await chained.poll()
        authorized = True
        await chained.poll()
        await asyncio.sleep(0)
        await chained.poll()
        assert chained.stream is None and 42 not in receiver._decoders

        fresh = frames(30, 200)
        await asyncio.to_thread(push, fresh)
        await chained.poll()
        assert chained.stream is not None
        assert chained.stream.queue.get_nowait() == b''.join(fresh)
        assert set(thread_ids) == {owner}
