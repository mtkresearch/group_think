import os
from typing import Optional, List

from .base_dataset import BaseDataset
from .chat import Chat
from .utils import load_messages_from_jsonl


class CustomDataset(BaseDataset):
    def __init__(
        self,
        dirs,
        system_prompt_files: Optional[List[str]] = None,
        template_file: Optional[str] = None,
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(
            system_prompt_files,
            template_file=template_file,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            **kwargs
        )
        if isinstance(dirs, str):
            dirs = [dirs]
        self.chat_files = []
        for chat_dir in dirs:
            self.chat_files.extend(
                [
                    os.path.join(chat_dir, fname)
                    for fname in os.listdir(chat_dir)
                    if fname.endswith(".jsonl")
                ]
            )
        self.chat_files.sort()  # Optional: sort for reproducibility

    def _load_chat_from_jsonl(self, filepath):
        return load_messages_from_jsonl(filepath)

    def __len__(self):
        return len(self.chat_files)

    def __getitem__(self, idx):
        num_thinkers = self.get_num_thinkers()

        chat = self.prepare_chat(self.chat_kwargs, self.system_messages, num_thinkers)

        # Add all messages from the chat log
        file_name = os.path.splitext(os.path.basename(self.chat_files[idx]))[0]
        chat_messages = self._load_chat_from_jsonl(self.chat_files[idx])

        for msg in chat_messages:
            chat.add_message(msg)

        chat = self.initialize_workspaces(chat, 
                                          orchestrator_init_content=chat.orchestrator_init_content, 
                                          thinker_init_content=chat.thinker_init_content)

        return chat, file_name  # or chat.user_logs, as needed


CUSTOM_DATASET_MAP = {"custom": CustomDataset}
