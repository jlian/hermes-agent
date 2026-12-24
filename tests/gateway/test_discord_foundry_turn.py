"""GPT-Live consult turn: mock model stream → stock turn wiring → Foundry bridge, never classic speech."""
import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from openai import OpenAI

from agent.turn_tool_round import run_tool_round
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_turn_runner import TurnRunner
from gateway.stream_consumer import StreamConsumerConfig
from gateway.turn_context import TurnContext
from gateway.voice_realtime.mixin import GatewayVoiceRealtimeMixin
from hermes_constants import get_hermes_home
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.azure_gpt_live import FoundryInput
from plugins.platforms.discord.voice.receiver import VoiceReceiver
from run_agent import AIAgent
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.waiting import async_wait_until

pytest.importorskip("discord")

ANSWER = "The rest of the answer."


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["two-tools", "answer"])
async def test_consult_relays_tool_commentary_to_the_bridge_and_never_posts(monkeypatch, tmp_path, mode):
    pre_tool = mode == "two-tools"
    (get_hermes_home() / "config.yaml").write_text("auxiliary:\n  title_generation:\n    enabled: false\n")
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic"))
    vc = SimpleNamespace(channel=SimpleNamespace(id=900), is_connected=lambda: True)
    receiver = VoiceReceiver(vc)
    adapter._voice_clients[1] = vc
    adapter._voice_receivers[1] = receiver
    adapter._voice_text_channels[1] = 700

    async def no_classic_speech(*_a, **_k):
        pytest.fail("A GPT-Live consult must not play classic speech")

    monkeypatch.setattr(adapter, "play_in_voice_channel", no_classic_speech)
    posted = []

    async def send(**kwargs):
        posted.append(kwargs["content"])

    monkeypatch.setattr(adapter, "send", send)
    event = MessageEvent(text="Original utterance", message_type=MessageType.TEXT,
                         source=SessionSource(platform=Platform.DISCORD, chat_id="700", guild_id="1", user_id="42"))
    event._voice_call_generation = adapter.voice_call_generation(1)
    event.voice_consult = True
    event.allow_gateway_control = False

    runner = SimpleNamespace(_delivery_adapter_for=lambda _: adapter,
                             _build_stream_consumer_config=lambda *a, **k: (StreamConsumerConfig(), None),
                             _consume_pending_turn_sidecar_notes=lambda *_: (),
                             _reply_will_be_spoken=lambda *_: True)
    ctx = TurnContext(source=event.source, user_config={}, resolve_display_setting=lambda *_: False,
                      interim_assistant_messages_enabled=pre_tool)
    ctx._hooks_ref = SimpleNamespace(loaded_hooks=False)
    ctx._loop_for_step = asyncio.get_running_loop()
    turn = TurnRunner(runner, ctx)
    monkeypatch.setattr(turn, "_attach_session_title_callback", lambda *_: None)
    monkeypatch.setattr(turn, "_make_bg_review_callbacks", lambda: (None, None))

    bridge = FoundryInput(adapter, 1, receiver, 42, url="ws://127.0.0.1:1", deployment="test-live")
    bridge.current = lambda: True
    bridge._speaker_allowed = lambda user_id: user_id == bridge.owner
    bridge.pending_turn = (event._voice_call_generation, event.text, asyncio.get_running_loop().create_future())
    GatewayVoiceRealtimeMixin._voice_consult_mark_turn(runner, ctx, event.message_type, call_event=event)  # ty: ignore[invalid-argument-type]
    assert ctx.foundry_update is not None

    consumer, delta, interim, want_interim = turn._setup_stream_consumer("discord")
    assert consumer is None
    base_url = "https://llm.example.invalid/v1"
    persistence = storage_handle(tmp_path / "session")
    agent = AIAgent(api_key="test-key", base_url=base_url, model="synthetic-model", provider="custom",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, skip_background_review=True,
                    persistence=persistence, enabled_toolsets=[], platform="discord")
    agent.api_mode = "chat_completions"
    session_effort = {"enabled": True, "effort": "high"}
    turn._wire_turn_agent_callbacks(agent, {}, session_effort, delta, interim, want_interim)

    from agent.voice_turn_route import begin_voice_turn_route, voice_turn_note

    def unexpected_voice_route(*_):
        pytest.fail("A Foundry consult must not consult auxiliary.voice_chat")

    with monkeypatch.context() as route_check:
        route_check.setattr("agent.auxiliary_task_config._get_auxiliary_task_config", unexpected_voice_route)
        assert begin_voice_turn_route(agent, [], "session prompt") == "session prompt"
    # Foundry owns speech rendering, not the backend's model, reasoning or reply style.
    assert (vars(agent)["model"], vars(agent)["reasoning_config"]) == ("synthetic-model", session_effort)
    assert not voice_turn_note(agent)
    assert not vars(agent)["_gateway_turn_context_notes"]

    commentary = "Checking uptime and the current time now."
    second = "Now I'll check the time."
    tool_started, release_tool = threading.Event(), threading.Event()
    monkeypatch.setattr(agent, "valid_tool_names", {"no_op"})

    def slow_tool(message, messages, *_):
        tool_started.set()
        assert release_tool.wait(8)
        messages.append({"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": "checked"})

    monkeypatch.setattr(agent, "_execute_tool_calls", slow_tool)

    def chunk(delta, finish=None):
        obj = {"id": "chatcmpl-synthetic", "object": "chat.completion.chunk", "created": 1,
               "model": "synthetic-model", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        return b"data: " + json.dumps(obj).encode() + b"\n\n"

    def tool_round(comment):
        yield chunk({"role": "assistant", "reasoning_content": "Never relay hidden reasoning."})
        yield chunk({"content": comment})
        yield chunk({"tool_calls": [{"index": 0, "type": "function", "id": "mock_call", "function": {
            "name": "no_op", "arguments": '{"sample":"Never relay tool arguments."}'}}]}, "tool_calls")
        yield b"data: [DONE]\n\n"

    class Replay(httpx.SyncByteStream):
        def __init__(self, body):
            self.body = body

        def __iter__(self):
            yield from self.body

    calls = []

    def handle(request):
        calls.append(request)
        if pre_tool and len(calls) <= 2:
            body = tool_round(commentary if len(calls) == 1 else second)
        else:
            body = iter((chunk({"content": ANSWER}, "stop"), b"data: [DONE]\n\n"))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Replay(body))

    def client(**_):
        return OpenAI(api_key="synthetic", base_url=base_url, max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(agent, "_create_request_openai_client", client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda client, **_: client.close())

    def model():
        if not pre_tool:
            return agent.run_conversation("Synthetic replay")
        kwargs = {"model": "synthetic-model", "messages": [{"role": "user", "content": "Synthetic replay"}]}
        for round_no in range(2):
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
        assert agent._interruptible_streaming_api_call(kwargs).choices[0].message.content == ANSWER
        return {"final_response": ANSWER, "completed": True}

    task = asyncio.create_task(asyncio.to_thread(model))
    if pre_tool:
        # The first update reaches the bridge while the first tool is still blocked.
        await async_wait_until(lambda: bridge._turn_updates and tool_started.is_set())
        release_tool.set()
    result = await asyncio.wait_for(task, 8)
    assert result["completed"] and result["final_response"] == ANSWER
    if pre_tool:
        assert len(calls) == 3
        assert [(kind, text) for _, kind, text in bridge._turn_updates] == [
            ("commentary", commentary), ("commentary", second),
        ]
    else:
        assert len(calls) == 1
        assert json.loads(calls[0].content)["messages"][-1] == {"role": "user", "content": "Synthetic replay"}
        assert not bridge._turn_updates
    assert not posted
    assert bridge.complete_turn(bridge.owner, event._voice_call_generation, event.text, ANSWER, interrupted=False)


@pytest.mark.asyncio
async def test_foundry_call_hears_each_tool_start_as_quiet_context():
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
