"""Behavior ported from Desktop's voice-live.notes.test.ts."""
from plugins.platforms.discord.voice.foundry_commentary import LiveCommentaryQueue


def test_reading_waits_for_quiet_and_keeps_the_new_request_only():
    queue = LiveCommentaryQueue()
    assert queue.say('old', 'First.', 1.0) == [('old', 'First.')]
    queue.voice_heard(1.2)
    assert queue.say('old', 'Stale tail.', 1.3) == []
    assert queue.say('new', 'One.', 1.4) == []
    assert queue.say('new', 'Two.', 1.5) == []
    queue.keep_only('new')
    assert queue.poll(1.6, utterance_pending=False) == []
    assert queue.poll(2.0, utterance_pending=True) == []
    assert queue.poll(2.1, utterance_pending=False) == [('new', 'One. Two.')]
    assert queue.poll(3.0, utterance_pending=False) == []


def test_a_reading_that_has_not_started_does_not_hold_the_next_append():
    queue = LiveCommentaryQueue()
    assert queue.say('turn', 'First.', 1.0) == [('turn', 'First.')]
    assert queue.say('turn', 'Second.', 1.1) == [('turn', 'Second.')]
    queue.poll(4.0, utterance_pending=False)
    queue.voice_heard(4.1)  # Unrelated, later voice output is not a reading.
    assert queue.say('next', 'Third.', 4.2) == [('next', 'Third.')]


def test_disposing_the_call_discards_the_queued_reply():
    queue = LiveCommentaryQueue()
    queue.say('old', 'First.', 1.0)
    queue.voice_heard(1.1)
    queue.say('old', 'Not for the next call.', 1.2)
    queue.dispose()
    assert queue.poll(5.0, utterance_pending=False) == []
