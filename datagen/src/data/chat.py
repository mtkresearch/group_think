"""Chat log written to few_words_chat.jsonl (one message per line)."""
import json
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


@dataclass
class Message:
    role: str                       # sender, e.g. 'user', 'thinker_1_gen', 'orchestrator_chop_select_adapt'
    content: str
    recipient: Optional[str] = "all"
    timestep: Optional[int] = 0     # round
    reasoning: Optional[str] = ""
    in_tokens: Optional[int] = 0
    out_tokens: Optional[int] = 0
    cost: Optional[int] = 0
    time_taken: Optional[int] = 0

    def __add__(self, other: "Message"):
        if (self.timestep, self.role, self.recipient) != (other.timestep, other.role, other.recipient):
            raise NotImplementedError("Cannot add messages across different roles, recipients or timesteps")
        self.content += "\n" + other.content
        self.reasoning += "\n" + other.reasoning
        self.in_tokens += other.in_tokens
        self.out_tokens += other.out_tokens
        self.cost += other.cost
        self.time_taken += other.time_taken
        return self


class Chat:
    def __init__(self, num_thinkers: Optional[int] = None):
        self.user_logs: Dict[str, List[Message]] = {}
        self.num_thinkers = num_thinkers

    def add_message(self, item: Message):
        # Messages with the same role, recipient and timestep are merged into one.
        logs = self.user_logs.setdefault(item.role, [])
        for message in logs:
            if message.timestep == item.timestep and message.recipient == item.recipient:
                message += item
                return
        logs.append(item)

    def add_message_from_string(self, role: str, content: str, timestep: int, recipient: str, reasoning: str = ""):
        self.add_message(Message(role=role, recipient=recipient, timestep=timestep, content=content, reasoning=reasoning))

    def get_all_messages(self) -> List[Message]:
        return [msg for msgs in self.user_logs.values() for msg in msgs]

    def write_to_jsonl(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            for msg in sorted(self.get_all_messages(), key=lambda m: m.timestep):
                f.write(json.dumps(asdict(msg), ensure_ascii=False) + "\n")
