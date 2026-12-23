"""Mock model stream → stock presentation hooks → real Discord SDK packet writer."""
import asyncio
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.turn_tool_round import run_tool_round
from gateway.run_turn_runner import TurnRunner
from gateway.run_turn import GatewayTurnMixin
from gateway.platforms.base import SendResult
from gateway.stream_consumer import StreamConsumerConfig
from gateway.turn_context import TurnContext
from hermes_constants import get_hermes_home
from plugins.platforms.discord.adapter import _voice_mixer_module
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_discord_committed_playout import FINAL, HEAD, TAIL, setup
from tests.waiting import async_wait_until

discord = pytest.importorskip("discord")
from discord.player import AudioPlayer
from discord.voice_state import VoiceConnectionState


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["answer", "slow-tool", "early-tool", "failed-send", "late-send",
                                   "two-tools-stall", "two-tools-short-stall", "foundry-two-tools", "foundry-answer"])
async def test_spoken_packet_precedes_model_completion(setup, monkeypatch, tmp_path, mode):
    short_stall = mode == 'two-tools-short-stall'
    stalled = short_stall or mode == 'two-tools-stall'
    pre_tool = mode not in ("answer", "foundry-answer")
    (get_hermes_home() / "config.yaml").write_text(
        "discord:\n  voice_fx:\n    committed_reply_playout: true\n"
        "    spoken_turn_streaming: true\n    lead_silence_ms: 0\n"
        "auxiliary:\n  title_generation:\n    enabled: false\n"
    )
    adapter, peer, event = setup(runtime_config=True)
    vm = _voice_mixer_module()
    vc = object.__new__(vm.fenced_playout.FencedVoiceClient)
    vc.loop = asyncio.get_running_loop()
    vc.channel = peer.channel
    vc.sequence = vc.timestamp = vc._incr_nonce = 0
    if not discord.opus.is_loaded():
        try:
            discord.opus.load_opus("libopus.so.0")
        except OSError:
            pytest.skip("SDK packet regression requires native libopus")
    vc.encoder = discord.opus.Encoder()
    packets = []
    loop_thread = threading.get_ident()

    def send_to_fake_socket(packet):
        # Guarded speech is handed off on the call loop. The same SDK sender
        # emits ordinary silence on the AudioPlayer thread during gaps.
        if threading.get_ident() == loop_thread:
            packets.append((time.monotonic(), packet))

    vc._connection = SimpleNamespace(
        ws=object(), socket=SimpleNamespace(sendall=send_to_fake_socket), timeout=1,
        dave_session=None, ssrc=123, secret_key=bytes(32),
        mode="aead_xchacha20_poly1305_rtpsize", is_connected=lambda: True,
    )
    vc._connection.send_packet = lambda packet: VoiceConnectionState.send_packet(vc._connection, packet)
    adapter._voice_clients[1] = vc
    player = AudioPlayer(peer.source, vc)
    vc._player = player
    vc.is_playing = lambda: True
    player._speak = player.send_silence = lambda *_: None
    event._voice_call_generation = adapter.voice_call_generation(1)

    stall_seen = asyncio.Event()
    if stalled:
        send_frame = vc._send_fenced

        async def stall_once(frame, deadline):
            if len(packets) == 1 and not stall_seen.is_set():
                stall_seen.set()
                if short_stall:
                    await asyncio.sleep(.075)  # late enough to bunch packets, below the send deadline
                else:
                    await asyncio.Event().wait()  # the real sender times out this one frame
            await send_frame(frame, deadline)

        vc._send_fenced = stall_once

    requests = []

    async def synth(text, *_):
        requests.append(text)
        return struct.pack("<h", 2000) * (vm.FRAME_SIZE // 2 + 8)

    adapter._synthesize_committed_pcm = synth
    runner = SimpleNamespace(_delivery_adapter_for=lambda _: adapter,
                             _build_stream_consumer_config=lambda *a, **k: (StreamConsumerConfig(), None),
                             _consume_pending_turn_sidecar_notes=lambda *_: (),
                             _reply_will_be_spoken=lambda *_: True)
    ctx = TurnContext(source=event.source, user_config={}, resolve_display_setting=lambda *_: False,
                      interim_assistant_messages_enabled=pre_tool)
    ctx._hooks_ref = SimpleNamespace(loaded_hooks=False)
    turn = TurnRunner(runner, ctx)
    monkeypatch.setattr(turn, '_attach_session_title_callback', lambda *_: None)
    monkeypatch.setattr(turn, '_make_bg_review_callbacks', lambda: (None, None))
    foundry = mode.startswith('foundry-')
    speech = None
    bridge = None
    if foundry:
        from gateway.voice_realtime.mixin import GatewayVoiceRealtimeMixin
        from plugins.platforms.discord.voice.azure_gpt_live import FoundryInput

        event.voice_consult = True
        event.allow_gateway_control = False
        ctx._loop_for_step = asyncio.get_running_loop()
        event.source.user_id = '42'
        bridge = FoundryInput(adapter, 1, peer.receiver, 42, url='ws://127.0.0.1:1', deployment='test-live')
        bridge.current = lambda: True
        bridge._speaker_allowed = lambda user_id: user_id == bridge.owner
        bridge.pending_turn = (event._voice_call_generation, event.text, asyncio.get_running_loop().create_future())
        adapter._voice_receivers[1] = peer.receiver
        GatewayVoiceRealtimeMixin._voice_consult_mark_turn(runner, ctx, event.message_type, call_event=event)  # ty: ignore[invalid-argument-type]
        assert ctx.foundry_update is not None
    else:
        speech = adapter.start_spoken_turn(event, ctx._run_still_current)
        ctx.spoken_turn = speech
    consumer, delta, interim, want_interim = turn._setup_stream_consumer("discord")
    posted = []
    release_post = asyncio.Event()

    async def send(**kwargs):
        posted.append(kwargs['content'])
        if mode == 'late-send':
            await release_post.wait()
        return SendResult(success=mode != 'failed-send', message_id='1')

    if pre_tool:
        monkeypatch.setattr(adapter, 'send', send)
    consumer_task = asyncio.create_task(consumer.run()) if consumer is not None else None
    base_url = 'https://llm.tomahawk.jlian.co/v1'
    persistence = storage_handle(tmp_path / 'session')
    agent = AIAgent(api_key="test-key", base_url=base_url, model="glimmer-local", provider="custom",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
                    persistence=persistence, enabled_toolsets=[], platform='discord')
    agent.api_mode = "chat_completions"
    session_effort = {'enabled': True, 'effort': 'high'} if foundry else {}
    turn._wire_turn_agent_callbacks(agent, {}, session_effort, delta, interim, want_interim)
    if foundry:
        from agent.voice_turn_route import begin_voice_turn_route, voice_turn_note

        def unexpected_voice_route(*_):
            pytest.fail('A Foundry consult must not consult auxiliary.voice_chat')

        with monkeypatch.context() as route_check:
            route_check.setattr('agent.auxiliary_task_config._get_auxiliary_task_config', unexpected_voice_route)
            assert begin_voice_turn_route(agent, [], 'session prompt') == 'session prompt'
        assert (vars(agent)['model'], vars(agent)['reasoning_config']) == ('glimmer-local', session_effort)
        assert not voice_turn_note(agent)
        assert not vars(agent)['_gateway_turn_context_notes']
    else:
        assert vars(agent)['_spoken_reply_pending']
    release_model = threading.Event()
    tool_started, release_tool = threading.Event(), threading.Event()
    order = {}
    commentary = "Checking uptime and the current time now."
    second = "Now I'll check the time."
    captured = json.loads((Path(__file__).parents[1] / 'fixtures/discord_glimmer_ordinary_text.json').read_text())
    ordinary = ''.join(content for _, content in captured['deltas'])
    opening, tail = ordinary.split('. ', 1)
    opening += '.'
    monkeypatch.setattr(agent, "valid_tool_names", {"no_op"})

    def slow_tool(message, messages, *_):
        order["dispatch"] = time.monotonic()
        tool_started.set()
        assert release_tool.wait(8)
        order["tool_done"] = time.monotonic()
        messages.append({"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": "checked"})

    monkeypatch.setattr(agent, "_execute_tool_calls", slow_tool)

    def chunk(delta, finish=None):
        # Basalt's observed synthetic Chat Completions SSE shape: one choice,
        # separate reasoning/content/tool fields, stable id/model and [DONE].
        obj = {'id': 'chatcmpl-synthetic', 'object': 'chat.completion.chunk',
               'created': 1, 'model': 'glimmer-local', 'choices': [
                   {'index': 0, 'delta': delta, 'finish_reason': finish}]}
        return b'data: ' + json.dumps(obj).encode() + b'\n\n'

    def model_chunks(comment=commentary):
        yield chunk({'role': 'assistant', 'reasoning_content': 'Never speak hidden reasoning.'})
        if pre_tool:
            # No trailing space: a real tool acknowledgment can end at the period.
            yield chunk({'content': comment})
            if mode == "early-tool":
                yield chunk({'content': ' '})
                assert release_model.wait(8)
            yield chunk({'tool_calls': [{'index': 0, 'type': 'function', 'id': 'mock_call', 'function': {
                'name': 'no_op', 'arguments': '{"sample":"Never speak tool arguments."}'}}]}, 'tool_calls')
        else:
            observed = ''
            for _, content in captured['deltas']:
                yield chunk({'content': content})
                if not observed.startswith(opening + ' '):
                    observed += content
                    if observed.startswith(opening + ' '):
                        assert release_model.wait(8)
            yield chunk({}, 'stop')
        order['wire_done'] = time.monotonic()
        yield b'data: [DONE]\n\n'

    class Replay(httpx.SyncByteStream):
        def __init__(self, body):
            self.body = body

        def __iter__(self):
            yield from self.body

    calls = []
    def handle(request):
        assert str(request.url) == base_url + '/chat/completions'
        assert json.loads(request.content)['model'] == 'glimmer-local'
        calls.append(request)
        if len(calls) == 1:
            body = model_chunks()
        elif len(calls) == 2 and (stalled or mode == 'foundry-two-tools'):
            body = model_chunks(second)
        else:
            body = iter((chunk({'content': TAIL}, 'stop'), b'data: [DONE]\n\n'))
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=Replay(body))

    def client(**_):
        return OpenAI(api_key='synthetic', base_url=base_url, max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(agent, '_create_request_openai_client', client)
    monkeypatch.setattr(agent, '_close_request_openai_client', lambda client, **_: client.close())

    def model():
        if not pre_tool:
            result = agent.run_conversation('Synthetic replay')
            assert result['completed'] and result['final_response'] == ordinary
            rows = [row.as_wire_row() for row in persistence.messages.read_transcript(agent.session_id)]
            assert [row['content'] for row in rows if row['role'] == 'assistant'] == [ordinary]
            return result
        kwargs = {'model': 'glimmer-local', 'messages': [{'role': 'user', 'content': 'Synthetic replay'}]}
        for round_no in range(2 if stalled or mode == 'foundry-two-tools' else 1):
            response = agent._interruptible_streaming_api_call(kwargs).choices[0].message
            assert response.tool_calls[0].function.name == "no_op"
            verdict = run_tool_round(
                agent, assistant_message=response, finish_reason="tool_calls",
                messages=[{"role": "user", "content": "test"}], conversation_history=[], api_call_count=round_no + 1,
                effective_task_id="t", user_message="test", system_message="", active_system_prompt="",
                compression_attempts=0, max_compression_attempts=1, final_response=None, failed=False,
                _turn_exit_reason=None, truncated_tool_call_retries=0, current_turn_user_idx=0,
            )
            assert verdict.action == "continue"
        assert agent._interruptible_streaming_api_call(kwargs).choices[0].message.content == TAIL
        return {'final_response': TAIL, 'completed': True}

    task = asyncio.create_task(asyncio.to_thread(model))
    packet_writer = asyncio.create_task(asyncio.to_thread(player._do_run))
    try:
        if mode == 'foundry-answer':
            assert bridge is not None
            release_model.set()
            result = await asyncio.wait_for(task, 8)
            assert len(calls) == 1
            last_message = json.loads(calls[0].content)['messages'][-1]
            assert last_message == {'role': 'user', 'content': 'Synthetic replay'}
            assert bridge.complete_turn(bridge.owner, event._voice_call_generation, event.text,
                                        result['final_response'], interrupted=False)
            assert not packets and not requests
            return
        if foundry:
            assert bridge is not None and consumer is None and consumer_task is None
            await async_wait_until(lambda: bridge._turn_updates and tool_started.is_set())
            assert not posted  # The first update reaches the bridge while the first tool is blocked.
            release_tool.set()
            result = await asyncio.wait_for(task, 5)
            assert len(calls) == 3 and result['final_response'] == TAIL
            assert not posted
            assert [(kind, text) for _, kind, text in bridge._turn_updates] == [
                ('commentary', commentary), ('commentary', second),
            ]
            assert bridge.complete_turn(bridge.owner, event._voice_call_generation, event.text, TAIL, interrupted=False)
            assert not packets and not requests
            return
        assert speech is not None
        if stalled:
            await asyncio.wait_for(stall_seen.wait(), 5)
            # Let the second acknowledgment arrive while the first clip is stalled.
            release_tool.set()
            result = await asyncio.wait_for(task, 5)
            consumer.finish()
            await async_wait_until(lambda: packet_writer.done() or len(packets) >= 3)
            assert not packet_writer.done(), f"sender stopped: {packet_writer.exception()!r}"
            await GatewayTurnMixin._finish_discord_spoken_turn(speech, result, consumer_task)
            assert posted == [commentary, second]
            assert requests == [commentary, second, TAIL]
            assert len(packets) == (6 if short_stall else 5)  # only the expired frame may be dropped
            # Stock AudioPlayer catches up after a stall by bursting the remaining
            # frames. Guarded speech must resume at a steady cadence instead.
            from itertools import pairwise

            assert all(b[0] - a[0] >= 0.012 for a, b in pairwise(packets[1:]))
            assert event._spoken_turn_handled
            return
        if mode == 'late-send':
            await async_wait_until(lambda: posted and tool_started.is_set())
            release_tool.set()
            result = await asyncio.wait_for(task, 5)
            consumer.finish()
            finishing = asyncio.create_task(
                GatewayTurnMixin._finish_discord_spoken_turn(speech, result, consumer_task))
            await asyncio.sleep(0)
            release_post.set()
            await asyncio.wait_for(finishing, 5)
            assert requests == [commentary, TAIL]
            return
        if mode in {"slow-tool", "failed-send"}:
            await async_wait_until(lambda: posted and tool_started.is_set())
            assert posted == [commentary]
            if mode == 'slow-tool':
                await async_wait_until(lambda: len(packets) == 2 and speech.child.played, timeout=2)
                assert requests == [commentary]
                assert not task.done()
            else:
                await asyncio.sleep(.1)
                assert requests == []
            release_tool.set()
            result = await asyncio.wait_for(task, 5)
            await speech.finish(result)
            if mode == 'slow-tool':
                assert requests == [commentary, TAIL]
                assert order['dispatch'] < packets[0][0] < order['tool_done']
            else:
                assert requests == []
                assert not event._spoken_turn_handled
            return
        await async_wait_until(lambda: speech.child.buffered_bytes > 0 or task.done())
        if task.done():
            task.result()  # surface harness failures instead of timing out on audio
        await async_wait_until(lambda: len(packets) == 2 and speech.child.played)
        assert not task.done() and requests == [commentary if pre_tool else opening]
        assert peer.receiver._pause_depth == 1
        release_model.set()
        if pre_tool:
            await asyncio.to_thread(tool_started.wait, 5)
            await async_wait_until(lambda: not peer.receiver._paused)
            assert not task.done() and speech.child.buffered_bytes == 0
        release_tool.set()
        result = await asyncio.wait_for(task, 5)
        if pre_tool:
            assert packets[0][0] < order["dispatch"]
        else:
            assert packets[0][0] < order['wire_done']
        await speech.finish(result)
        expected = [commentary, TAIL] if pre_tool else [opening, tail]
        assert requests == expected
        assert len(packets) == 4  # both frame-aligned clips, no replay or clipped last frame
        assert event._spoken_turn_handled
        assert peer.receiver._pause_depth == 0
        assert await adapter.play_committed_tts(event, FINAL, lambda: True, lambda _: None)
        assert requests == expected
    finally:
        player.stop()
        release_model.set()
        release_tool.set()
        release_post.set()
        await asyncio.gather(task, packet_writer, return_exceptions=True)
        if consumer_task is not None:
            consumer.finish()
            await consumer_task
        if speech is not None:
            await speech.close()
        peer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("edge", ["stream-error", "stream-error-after-send", "mute-unmute"])
async def test_abandoned_early_audio_never_leaves_mixer(setup, edge):
    from gateway.run_voice import GatewayVoiceMixin
    from plugins.platforms.discord.voice.spoken_turn import SpokenTurn

    adapter, peer, event = setup()
    vm = _voice_mixer_module()
    child = vm.CommittedSpeechChild(gain=1)
    current = adapter._chained_playout_guard(1, event, lambda: True)
    speech = SpokenTurn(adapter, 1, event, current, child)

    async def synth(*_):
        return struct.pack("<h", 2000) * (vm.FRAME_SIZE // 2)

    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_delta(HEAD + " ")
        await async_wait_until(lambda: child.buffered_bytes > 0)
        frame = peer.source.read()  # may have been retained by the packet writer
        assert frame.fence.current()
        if edge.startswith("stream-error"):
            if edge.endswith("after-send"):
                frame.on_send()
            agent = AIAgent.__new__(AIAgent)
            agent.spoken_stream_failure_callback = speech.on_stream_failure
            agent._emit_stream_end(final_text="", finished=False, error="synthetic stream drop")
            await async_wait_until(lambda: not frame.fence.current())
        else:
            GatewayVoiceMixin()._set_adapter_auto_tts_disabled(adapter, "700", disabled=True)
            GatewayVoiceMixin()._set_adapter_auto_tts_enabled(adapter, "700", enabled=True)
        assert not frame.fence.current()
        await speech.finish({"final_response": FINAL, "completed": True})
        assert peer.receiver._pause_depth == 0
        assert peer.source.read() == vm.SILENCE_FRAME
        # Successful replacement may use the whole reply only if the call is
        # still owned and no previous packet was sent. /voice off revokes even
        # that fallback for the original turn.
        assert event._spoken_turn_handled is (edge != "stream-error")
    finally:
        await speech.close()


@pytest.mark.asyncio
async def test_foundry_call_hears_each_tool_start_as_quiet_context():
    from gateway.config import Platform
    from gateway.session import SessionSource

    updates = []
    ctx = TurnContext(source=SessionSource(platform=Platform.DISCORD, chat_id='1', user_id='42'),
                      user_config={}, resolve_display_setting=lambda *_: False)
    ctx.foundry_update = lambda kind, text: updates.append((kind, text))
    ctx._loop_for_step = asyncio.get_running_loop()
    turn = TurnRunner(SimpleNamespace(), ctx)
    for event in (('tool.started', 'terminal', 'uptime', {'command': 'uptime'}),
                  ('_thinking', '_thinking', 'scratch', None),
                  ('tool.completed', 'terminal', None, None)):
        await asyncio.to_thread(turn.progress_callback, *event)
    await async_wait_until(lambda: updates)
    (kind, note), = updates
    assert kind == 'thinking' and 'uptime' in note
