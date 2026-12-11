import pytest

from rsi_local.chat_format import content_text, prepare_messages


def roles(chat):
    return [m["role"] for m in chat.messages]


def test_system_is_folded_into_the_next_user_message_without_system_support():
    chat = prepare_messages(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], supports_system=False)
    assert chat.messages == [{"role": "user", "content": "Be brief.\n\nHi"}]
    assert chat.prefill == ""


def test_system_is_kept_with_system_support():
    chat = prepare_messages(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], supports_system=True)
    assert roles(chat) == ["system", "user"]


def test_consecutive_same_role_messages_are_joined():
    chat = prepare_messages(
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
         {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}], supports_system=False)
    assert chat.messages[0] == {"role": "user", "content": "a\n\nb"}
    assert roles(chat) == ["user", "assistant", "user"]


def test_trailing_assistant_message_becomes_prefill():
    chat = prepare_messages(
        [{"role": "user", "content": "Pick A or B."}, {"role": "assistant", "content": "Answer: ("}],
        supports_system=False)
    assert roles(chat) == ["user"]
    assert chat.prefill == "Answer: ("


def test_system_after_the_last_user_message_is_appended_to_it():
    chat = prepare_messages(
        [{"role": "user", "content": "U"}, {"role": "system", "content": "S"}], supports_system=False)
    assert chat.messages == [{"role": "user", "content": "U\n\nS"}]


def test_conversation_starting_with_assistant_gets_a_user_turn_first():
    chat = prepare_messages(
        [{"role": "assistant", "content": "earlier"}, {"role": "user", "content": "now"}], supports_system=False)
    assert roles(chat) == ["user", "assistant", "user"]


def test_system_only_conversation_becomes_a_user_message():
    chat = prepare_messages([{"role": "system", "content": "only"}], supports_system=False)
    assert chat.messages == [{"role": "user", "content": "only"}]


def test_no_user_message_is_refused():
    with pytest.raises(ValueError):
        prepare_messages([{"role": "assistant", "content": "x"}], supports_system=True)


def test_unknown_role_is_refused():
    with pytest.raises(ValueError):
        prepare_messages([{"role": "tool", "content": "x"}], supports_system=True)


def test_content_text_keeps_text_parts():
    assert content_text([{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]) == "a\nb"
    assert content_text(None) == ""
