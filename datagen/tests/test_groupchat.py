import pytest
import tempfile
import os
from src.data import Chat, Message  # Adjust import as needed


def test_add_and_get_message():
    chat = Chat()
    chat.add_message_from_string(
        role="user", content="Hello!", timestep=1, recipient="assistant"
    )
    log = chat.get_user_log("user")
    assert len(log) == 1
    assert log[0].content == "Hello!"
    assert log[0].recipient == "assistant"
    assert log[0].timestep == 1


def test_append_to_existing_message():
    chat = Chat()
    chat.add_message_from_string(
        role="user", content="Hello!", timestep=1, recipient="assistant"
    )
    # Append to the same timestep/role
    chat.add_message(
        Message(role="user", content="How are you?", timestep=1, recipient="assistant")
    )
    log = chat.get_user_log("user")
    assert len(log) == 1
    assert "Hello!" in log[0].content
    assert "How are you?" in log[0].content


def test_add_message_different_timesteps():
    chat = Chat()
    chat.add_message_from_string(role="user", content="First", timestep=1)
    chat.add_message_from_string(role="user", content="Second", timestep=2)
    log = chat.get_user_log("user")
    assert len(log) == 2
    assert log[0].timestep == 1
    assert log[1].timestep == 2


def test_order_by_timestep():
    chat = Chat()
    chat.add_message_from_string(role="user", content="Second", timestep=2)
    chat.add_message_from_string(role="user", content="First", timestep=1)
    ordered = chat.order_by_timestep(chat.get_user_log("user"))
    assert ordered[0].timestep == 1
    assert ordered[1].timestep == 2


def test_get_recipient_log_from_role():
    chat = Chat()
    chat.add_message_from_string(
        role="user", content="To all", timestep=1, recipient="all"
    )
    chat.add_message_from_string(
        role="user", content="To Bob", timestep=2, recipient="Bob"
    )
    chat.add_message_from_string(
        role="user", content="To Alice", timestep=3, recipient="Alice"
    )
    bob_msgs = chat.get_recipient_log_from_role("Bob", "user")
    assert any("To Bob" in m.content for m in bob_msgs)
    assert any("To all" in m.content for m in bob_msgs)
    assert all(m.recipient in ("Bob", "all", None) for m in bob_msgs)


def test_apply_chat_template():
    chat = Chat()
    chat.add_message_from_string(role="user", content="Hello!", timestep=1)
    chat.add_message_from_string(role="assistant", content="Hi!", timestep=2)
    template = chat.apply_chat_template()
    assert "<|user|>" in template
    assert "<|assistant|>" in template
    assert "Hello!" in template
    assert "Hi!" in template


def test_as_dict_list():
    chat = Chat()
    chat.add_message_from_string(role="user", content="Hello!", timestep=1)
    dict_list = chat.as_dict_list()
    assert isinstance(dict_list, list)
    assert dict_list[0]["role"] == "user"
    assert dict_list[0]["content"] == "Hello!"


def test_write_and_read_log(tmp_path):
    chat = Chat()
    chat.add_message_from_string(role="user", content="Hello!", timestep=1)
    log_path = tmp_path / "chat.log"
    chat.write_to_log(str(log_path))
    assert log_path.exists()
    content = log_path.read_text(encoding="utf-8")
    assert "Hello!" in content


def test_write_chat_template(tmp_path):
    chat = Chat()
    chat.add_message_from_string(role="user", content="Hello!", timestep=1)
    template_path = tmp_path / "chat_template.txt"
    chat.write_chat_template(str(template_path))
    assert template_path.exists()
    content = template_path.read_text(encoding="utf-8")
    assert "<|user|>" in content


def test_ordering_and_str():
    chat = Chat()
    chat.add_message_from_string(role="user", content="First", timestep=1)
    chat.add_message_from_string(role="assistant", content="Second", timestep=2)
    s = str(chat)
    assert "[1] user" in s
    assert "[2] assistant" in s


def test_get_role_log():
    chat = Chat()
    chat.add_message_from_string(
        role="user", content="To all", timestep=1, recipient="all"
    )
    chat.add_message_from_string(
        role="assistant", content="To user", timestep=2, recipient="user"
    )
    user_view = chat.get_role_log("user")
    assert any("To all" in m.content for m in user_view)
    assert any("To user" in m.content for m in user_view)


def test_write_to_jsonl(tmp_path):
    chat = Chat()
    chat.add_message_from_string(role="user", content="Hello!", timestep=1)
    jsonl_path = tmp_path / "chat.jsonl"
    chat.write_to_jsonl(str(jsonl_path))
    assert jsonl_path.exists()
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert any('"role": "user"' in line for line in lines)
    assert any('"content": "Hello!"' in line for line in lines)
