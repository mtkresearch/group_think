import os
import json
from typing import List, Optional

from .chat import Chat, Message


def read_file_to_string_with_newlines(file_path: str) -> str:
    with open(file_path, "r") as file:
        lines = file.readlines()
    merged_string = "".join([line.rstrip("\n") + "\n" for line in lines])
    return merged_string


def load_message_from_txt(
    filepath: str, role: str, recipient: str, timestep: int
) -> Message:
    content = read_file_to_string_with_newlines(filepath)
    return Message(role=role, recipient=recipient, timestep=timestep, content=content)


def add_messages_from_files(
    chat: Chat, filepaths: list, role: str, recipient: str, timestep: int
):
    for filepath in filepaths:
        msg = load_message_from_txt(
            filepath=filepath, role=role, recipient=recipient, timestep=timestep
        )
        chat.add_message(msg)


def load_messages_from_jsonl(
    filepath: str,
    role: Optional[str] = None,
    recipient: Optional[str] = None,
    timestep: Optional[str] = None,
) -> list:
    messages = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if role:
                data["role"] = role

            if recipient:
                data["recipient"] = recipient
            elif not data.get("recipient"):
                data["recipient"] = "all"

            # if timestep is not None:
            #     data["timestep"] = timestep
            # else:
            #     data["timestep"] = 0
            messages.append(Message(**data))
    return messages


def populate_chat_from_jsonl_directory(chat: Chat, directory: str):
    for filename in os.listdir(directory):
        if filename.endswith(".jsonl"):
            filepath = os.path.join(directory, filename)
            messages = load_messages_from_jsonl(filepath)
            for msg in messages:
                chat.add_message(
                    role=msg.role,
                    content=msg.content,
                    timestep=msg.timestep,
                    recipient=msg.recipient,
                )
