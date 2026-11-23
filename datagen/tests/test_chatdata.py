import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import ChatDataset, Message

import os
import tempfile
import json
import pytest


@pytest.fixture
def temp_chat_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create chat_1.jsonl
        chat1 = [
            {
                "role": "user",
                "content": "Hello!",
                "timestep": 0,
                "recipient": "assistant",
            },
            {
                "role": "assistant",
                "content": "Hi there!",
                "timestep": 1,
                "recipient": "user",
            },
        ]
        with open(os.path.join(tmpdir, "chat_1.jsonl"), "w") as f:
            for msg in chat1:
                f.write(json.dumps(msg) + "\n")

        # Create chat_2.jsonl
        chat2 = [
            {
                "role": "system",
                "content": "This is a group chat.",
                "timestep": 0,
                "recipient": "all",
            },
            {
                "role": "user",
                "content": "Who is here?",
                "timestep": 1,
                "recipient": "all",
            },
            {
                "role": "assistant",
                "content": "I am here to help.",
                "timestep": 2,
                "recipient": "all",
            },
            {
                "role": "moderator",
                "content": "Please keep the chat civil.",
                "timestep": 3,
                "recipient": "all",
            },
            {
                "role": "user",
                "content": "Of course!",
                "timestep": 4,
                "recipient": "moderator",
            },
        ]
        with open(os.path.join(tmpdir, "chat_2.jsonl"), "w") as f:
            for msg in chat2:
                f.write(json.dumps(msg) + "\n")

        yield tmpdir


def test_chat_dataset_loading(temp_chat_dir):
    dataset = ChatDataset([temp_chat_dir])
    assert len(dataset) == 2

    chat0 = dataset[0]
    chat1 = dataset[1]

    # Test chat 0 (chat_1.jsonl)
    user_msgs = [msg for msg in chat0.user_logs.get("user", [])]
    assistant_msgs = [msg for msg in chat0.user_logs.get("assistant", [])]
    assert len(user_msgs) == 1
    assert user_msgs[0].content == "Hello!"
    assert user_msgs[0].recipient == "assistant"
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].content == "Hi there!"
    assert assistant_msgs[0].recipient == "user"

    # Test chat 1 (chat_2.jsonl)
    system_msgs = [msg for msg in chat1.user_logs.get("system", [])]
    moderator_msgs = [msg for msg in chat1.user_logs.get("moderator", [])]
    user_msgs = [msg for msg in chat1.user_logs.get("user", [])]
    assistant_msgs = [msg for msg in chat1.user_logs.get("assistant", [])]
    assert len(system_msgs) == 1
    assert system_msgs[0].content == "This is a group chat."
    assert len(moderator_msgs) == 1
    assert moderator_msgs[0].content == "Please keep the chat civil."
    assert len(user_msgs) == 2
    assert user_msgs[1].recipient == "moderator"
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].content == "I am here to help."


def test_chat_dataset_varying_lengths(temp_chat_dir):
    dataset = ChatDataset([temp_chat_dir])
    chat_lengths = [
        sum(len(msgs) for msgs in chat.user_logs.values()) for chat in dataset
    ]
    assert chat_lengths == [2, 5]  # chat_1 has 2 messages, chat_2 has 5
