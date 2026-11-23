from typing import Optional, List
from torch.utils.data import Dataset
import numpy as np

from .utils import load_messages_from_jsonl

from .chat import Chat


class BaseDataset(Dataset):
    def __init__(
        self,
        system_prompt_files=None,
        template_file: Optional[str] = None,
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        **kwargs
    ):
        super().__init__()
        self.system_messages = (
            self._load_system_messages(system_prompt_files)
            if system_prompt_files
            else []
        )
        self.template_file = template_file
        self.chat_kwargs = {
            "template_file": template_file,
            "concatenate_workspace": concatenate_workspace,
            "log_order": log_order,
            "hide_past_feedback": hide_past_feedback,
            "orchestrator_init_content": kwargs.pop("orchestrator_init_content", None),
            "thinker_init_content": kwargs.pop("thinker_init_content", None)
        }

        self._num_thinkers = num_thinkers
        self._seed = seed

    @staticmethod
    def _load_system_messages(system_prompt_files):
        system_messages = []
        timestep = 0
        for sys_file in system_prompt_files:
            system_messages += load_messages_from_jsonl(sys_file, timestep=timestep)
        return system_messages

    def get_num_thinkers(self):
        return (
            self._num_thinkers
            if isinstance(self._num_thinkers, int)
            else np.random.randint(self._num_thinkers[0], self._num_thinkers[1])
        )

    @staticmethod
    def prepare_chat(chat_kwargs, system_messages, num_thinkers):
        chat = Chat(**chat_kwargs)

        chat.num_thinkers = num_thinkers

        # Add system messages (if any)
        for msg in system_messages:
            chat.add_message(msg)

        chat.add_message_from_string(
            role=f"system",
            content=f"\nYou will have {num_thinkers} to guide.",
            timestep=0,
            recipient="orchestrator",
        )

        return chat

    @staticmethod
    def initialize_workspaces(chat, orchestrator_init_content=None, thinker_init_content=None):
        if orchestrator_init_content is None:
            orchestrator_init_content = "I am the orchestrator and here is my response:\n\n"
        chat.add_message_from_string(
            role=f"orchestrator",
            content=orchestrator_init_content,
            timestep=0,
            recipient="thinkers",
        )

        # Instantiate workspaces
        if thinker_init_content is None:
            thinker_init_content="I am thinker {thinker_id} and here is my response:\n\n"
        for i in range(chat.num_thinkers):
            chat.add_message_from_string(
                role=f"thinker_{i + 1}",
                # content=f"I am thinker {i + 1} and here is my response:\n\n",
                content=thinker_init_content.format(thinker_id=i+1),
                timestep=0,
                recipient="all",
            )

        return chat
