"""
Core functionality for prompt management.
"""

import json
import yaml
from dataclasses import dataclass, asdict
from collections import Counter
from pathlib import Path

from typing import List, Dict, Optional, Any


@dataclass
class Message:
    role: str  # e.g., 'user', 'assistant', 'LLM1', etc.
    content: str  # the actual message
    recipient: Optional[str] = "all"  # e.g., 'LLM2', 'all', etc.
    timestep: Optional[int] = 0  # e.g., message order or timestamp
    reasoning: Optional[str] = ""
    in_tokens: Optional[int] = 0
    out_tokens: Optional[int] = 0
    cost: Optional[int] = 0
    time_taken: Optional[int] = 0

    @property
    def stats(self):
        return {
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
            "cost": self.cost,
            "time_taken": self.time_taken,
        }

    def __add__(self, other: Any):
        if (
            self.timestep == other.timestep
            and self.role == other.role
            and self.recipient == other.recipient
        ):
            self.content += "\n" + other.content
            self.reasoning += "\n" + other.reasoning
            self.in_tokens += other.in_tokens
            self.out_tokens += other.out_tokens
            self.cost += other.cost
            self.time_taken += other.time_taken
            return self
        else:
            raise NotImplementedError(
                "Cannot add messages across different roles, recipients or timesteps"
            )


class Chat:
    def __init__(
        self,
        template_file: Optional[str] = None,
        log_order: Optional[List[str]] = None,
        concatenate_workspace: Optional[bool] = False,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        thinker_init_content: str = None,
        orchestrator_init_content: str = None
    ):
        self.user_logs: Dict[str, List[Message]] = {}
        self.template = "<|{role}|>\n{content}"  # Default template
        if template_file:
            self.load_template(template_file)
        self.log_order = log_order
        self.concatenate_workspace = concatenate_workspace
        self.hide_past_feedback = hide_past_feedback

        # Used for the workspace
        #  e.g.  I am orchestrator and here is my response:
        self.thinker_init_content = thinker_init_content
        self.orchestrator_init_content = orchestrator_init_content

        self._num_thinkers = num_thinkers

    def load_template(self, file_path: str):
        if file_path.endswith(".yaml") or file_path.endswith(".yml"):
            with open(file_path, "r") as file:
                templates = yaml.safe_load(file)
        elif file_path.endswith(".json"):
            with open(file_path, "r") as file:
                templates = json.load(file)
        else:
            raise ValueError("Unsupported file format. Use YAML or JSON.")

        # Assuming the file contains a single template string
        self.template = templates.get("template", self.template)

    def format_message(self, message: Message) -> str:
        return self.template.format(role=message.role, content=message.content)

    def add_message(self, msg: Message | List[Message]):
        if isinstance(msg, Message):
            msg = [msg]

        for item in msg:
            if item.role not in self.user_logs:
                self.user_logs[item.role] = []
                self.user_logs[item.role].append(item)
                continue

            found = False
            for message in self.user_logs[item.role]:
                if (
                    message.timestep == item.timestep
                    and message.recipient == item.recipient
                ):
                    message += item
                    found = True
                    break

            if not found:
                self.user_logs[item.role].append(item)

    def add_message_from_string(
        self,
        role: str,
        content: str,
        timestep: int,
        recipient: str,
        reasoning: Optional[str] = "",
    ):
        msg = Message(
            role=role,
            recipient=recipient,
            timestep=timestep,
            content=content,
            reasoning=reasoning,
        )
        self.add_message(msg)

    def get_role_log(self, role: str) -> List[Message]:
        # Return all messages sent to the specified recipient
        roles = (
            (None, "all", "thinkers", role)
            if "thinker" in role
            else (None, "all", role)
        )
        messages = []
        cur_timestep = self.get_current_timestep()
        if not self.log_order:
            for msg in self.order_by_timestep(self.get_all_messages()):
                if msg.role in roles or msg.recipient in roles:
                    if self.hide_past_feedback:
                        if (msg.role == "orchestrator" or msg.recipient == "orchestrator") and (msg.timestep == cur_timestep):
                            messages.append(msg)
                        elif msg.role == "orchestrator" or msg.recipient == "orchestrator":
                            continue
                        else:
                            messages.append(msg)
                    else:
                        messages.append(msg)
            return messages
        else:
            recieved, instr, feedback, sent = [], [], [], []
            for msg in self.get_all_messages():
                if msg.recipient in roles and msg.role not in roles:
                    if self.hide_past_feedback:
                        if (msg.role == "orchestrator") and (msg.timestep == 0 or msg.timestep == cur_timestep):
                            feedback.append(msg)
                        elif (msg.role == "orchestrator"):
                            continue
                        else:
                            if msg.role == "system":
                                instr.append(msg)
                            else:
                                recieved.append(msg)
                    else:
                        if (msg.role == "orchestrator"):
                            feedback.append(msg)
                        else:
                            if msg.role == "system":
                                instr.append(msg)
                            else:
                                recieved.append(msg)
                elif msg.role in roles:
                    sent.append(msg)

            var_map = {
                'recieved': recieved,
                'instructions': instr,
                'feedback': feedback,
                'sent': sent
            }
            # Concatenate the lists in the order specified
            result = []
            for var_name in self.log_order:
                result += var_map[var_name]
            return result

    def get_all_roles(self):
        return self.user_logs.keys()

    @staticmethod
    def order_by_timestep(messages: List[Message]) -> List[Message]:
        return sorted(messages, key=lambda msg: msg.timestep)

    def get_current_timestep(self):
        return self.order_by_timestep(self.get_all_messages())[-1].timestep

    def get_all_messages(self) -> List[Message]:
        # Aggregate all messages from all users
        return [msg for msgs in self.user_logs.values() for msg in msgs]

    def apply_template(
        self,
        messages: Optional[List[Message]] = None,
    ) -> str:
        if messages is None:
            messages = self.order_by_timestep(self.get_all_messages())
        if self.concatenate_workspace:
            tmp_messages = flatten_timestep(messages)
        else:
            tmp_messages = messages
        formatted = [self.format_message(msg) for msg in tmp_messages]
        return "\n".join(formatted)

    def __str__(self):
        # Show all messages ordered by timestep
        ordered = self.order_by_timestep(self.get_all_messages())
        return "\n".join(
            f"[{msg.timestep}] {msg.role} -> {msg.recipient or 'all'}: {msg.content}"
            for msg in ordered
        )

    @staticmethod
    def sum_stats(messages: List[Message]) -> Any:
        # Return the sum of all stats in messages
        result = dict(sum((Counter(msg.stats) for msg in messages), Counter()))
        return {key: result.get(key, 0) for key in messages[0].stats.keys()}

    @property
    def num_thinkers(self):
        return self._num_thinkers

    @num_thinkers.setter
    def num_thinkers(self, value):
        self._num_thinkers = value

    @property
    def thinker_role_list(self):
        return [f"thinker_{i + 1}" for i in range(self._num_thinkers)]

    def write_to_jsonl(self, filepath: str):
        messages = self.order_by_timestep(self.get_all_messages())
        save_messages_to_jsonl(filepath, messages)

    def write_to_log(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(str(self))

    @classmethod
    def load_from_jsonl(cls, filepath: str) -> 'Chat':
        # Look for config file in the same directory as the jsonl file
        config_path = Path(filepath).parent / "config.yaml"
        config = {}
        if config_path.exists():
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)
        
        # Initialize chat with config parameters
        chat = cls(
            template_file=config.get("template_file"),
            concatenate_workspace=config.get("concatenate_workspace", True),
            num_thinkers=config.get("num_thinkers")
        )
    
        # Load messages
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                msg_dict = json.loads(line)
                msg = Message(**msg_dict)
                chat.add_message(msg)
        return chat

    def write_template(
        self, filepath: str, messages: Optional[List[Message]] = None, **kwargs
    ):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.apply_template(messages, **kwargs))

    def as_dict_list(self) -> List[dict]:
        """
        Returns the chat as a list of dictionaries, one per message, ordered by timestep.
        """
        messages = self.order_by_timestep(self.get_all_messages())
        return [asdict(msg) for msg in messages]

    def get_messages_at_timestep(self, timestep: int) -> List[Message]:
        """Return all messages at a specific timestep, ordered by role."""
        return [msg for msg in self.get_all_messages() if msg.timestep == timestep]

    def edit_message(
        self, timestep: int, role: str, recipient: Optional[str], new_content: str
    ):
        """Edit the content of a message at a given timestep, role, and recipient."""
        for msg in self.user_logs.get(role, []):
            if msg.timestep == timestep and msg.recipient == recipient:
                msg.content = new_content
                return True
        return False

    def delete_message(self, timestep: int, role: str, recipient: Optional[str]):
        """Delete a message at a given timestep, role, and recipient."""
        msgs = self.user_logs.get(role, [])
        for i, msg in enumerate(msgs):
            if msg.timestep == timestep and msg.recipient == recipient:
                del msgs[i]
                return True
        return False


def save_messages_to_jsonl(filepath: str, messages: List[Message]):
    with open(filepath, "w", encoding="utf-8") as f:
        for msg in messages:
            f.write(json.dumps(asdict(msg), ensure_ascii=False) + "\n")


def flatten_timestep(messages: List[Message]) -> List[Message]:
    tmp_chat = Chat()
    for msg in messages:
        new_msg = Message(**(asdict(msg) if isinstance(msg, Message) else msg))
        new_msg.timestep = 0
        tmp_chat.add_message(new_msg)
    return tmp_chat.get_all_messages()


if __name__ == "__main__":
    chat = Chat()
    chat.add_message_from_string(
        role="Alice", content="Hi everyone!", timestep=1, recipient="all"
    )
    chat.add_message_from_string(
        role="Bob", content="Hello Alice!", timestep=2, recipient="Alice"
    )
    chat.add_message_from_string(
        role="Charlie", content="Hey folks!", timestep=3, recipient="all"
    )
    chat.add_message_from_string(
        role="Alice", content="How are you, Bob?", timestep=4, recipient="Bob"
    )
    chat.add_message_from_string(
        role="Bob", content="Doing well, thanks!", timestep=5, recipient="Alice"
    )
    chat.add_message_from_string(
        role="Charlie", content="Glad to hear!", timestep=6, recipient="Bob"
    )

    print("Full chat history (ordered):")
    print(chat)

    print("\nMessages visible to Bob (ordered):")
    for msg in chat.order_by_timestep(chat.get_recipient_log("Bob")):
        print(msg)

    print("\nMessages visible to Charlie (ordered):")
    for msg in chat.order_by_timestep(chat.get_recipient_log("Charlie")):
        print(msg)

    print("Llama-style chat template:")
    print(chat.apply_chat_template())
