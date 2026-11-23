from abc import ABC, abstractmethod
import copy
import os
from datasets import load_dataset, Features, Value, load_from_disk

from typing import Optional, List

from .base_dataset import BaseDataset

class HFChatDataset(ABC, BaseDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs,
    ):
        super().__init__(
            system_prompt_files,
            template_file,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            **kwargs
        )
        self.name_or_path = name_or_path
        self.name = name
        self.use_question_ref_gold_ans_format = use_question_ref_gold_ans_format
        features = self._get_hf_features()
        cache_dir = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
        use_load_from_disk = kwargs.pop("use_load_from_disk", False)
        if not use_load_from_disk:
            self.hf_dataset = load_dataset(
                name_or_path, name, features=features, split=split,
                cache_dir=cache_dir
            ).shuffle(seed=self._seed)
        else:
            local_path=kwargs.pop("local_path", None)
            self.hf_dataset = load_from_disk(local_path)

    def __len__(self):
        return len(self.hf_dataset)

    @abstractmethod
    def _get_hf_features(self):
        pass

    @abstractmethod
    def _get_default_item(self, idx):
        pass
    
    @abstractmethod
    def _get_question_ref_gold_ans_item(self, idx):
        pass


class AMDeepSeekChatDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            **kwargs,
        )

    def _get_hf_features(self):
        features = Features(
            {
                "messages": [
                    {
                        "role": Value("string"),
                        "content": Value("string"),
                        "info": {
                            "source": Value("string"),
                            "reference_answer": Value("string"),
                            "test_case": Value("string"),
                            "think_content": Value("string"),
                            "answer_content": Value("string"),
                        },
                    }
                ]
            }
        )
        return features

    def _get_default_item(self, idx):
        num_thinkers = self.get_num_thinkers()

        chat = self.prepare_chat(self.chat_kwargs, self.system_messages, num_thinkers)

        # Add all messages from the chat log
        item = self.hf_dataset[idx]
        for msg in item["messages"]:
            if msg["role"] == "assistant":
                # we don't care about the traces from the assistant
                continue

            # add problem query (from user to all)
            chat.add_message_from_string(
                role=msg["role"], content=msg["content"], timestep=0, recipient="all"
            )
            # tell orchestrator only the correct answer (if available)
            if (
                "reference_answer" in msg["info"]
                and msg["info"]["reference_answer"] is not None
            ):
                chat.add_message_from_string(
                    role="system",
                    content=f"The correct answer to the question is {msg['info']['reference_answer']}",
                    timestep=0,
                    recipient="orchestrator",
                )
            elif "test_case" in msg["info"] and msg["info"]["test_case"] is not None:
                chat.add_message_from_string(
                    role="system",
                    content=f"The correct answer to the question needs to pass the follwing tests: {msg['info']['test_case']}",
                    timestep=0,
                    recipient="orchestrator",
                )
            else:
                print("No ground truth answer available for this datapoint")
                pass

        chat_name = self.name_or_path + f"_{idx}"

        chat = self.initialize_workspaces(chat, 
                                          orchestrator_init_content=chat.orchestrator_init_content, 
                                          thinker_init_content=chat.thinker_init_content)
        return copy.deepcopy(chat), chat_name

    def _get_question_ref_gold_ans_item(self, idx):
        # Add all messages from the chat log
        item = self.hf_dataset[idx]
        question = ""
        reference_answer = ""
        golden_answer = ""
        for msg in item["messages"]:
            if msg["role"] == "assistant":
                # we don't care about the traces from the assistant
                continue

            # add problem query (from user to all)
            question = content=msg["content"]
            # tell orchestrator only the correct answer (if available)
            if (
                "reference_answer" in msg["info"]
                and msg["info"]["reference_answer"] is not None
            ):
                golden_answer=f"The correct answer to the question is {msg['info']['reference_answer']}"
            elif "test_case" in msg["info"] and msg["info"]["test_case"] is not None:
                reference_answer=f"The correct answer to the question needs to pass the follwing tests: {msg['info']['test_case']}"
            else:
                print("No ground truth answer available for this datapoint")
                pass
        outputs = dict(question=question, reference_answer=reference_answer, golden_answer=golden_answer)

        chat_name = self.name_or_path + f"_{idx}"
        
        return outputs, chat_name

    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

class MMLUProChatDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="validation",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            **kwargs,
        )
        self._map_idx_to_ch = {i: c for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}

    def _get_hf_features(self):
        return None

    def _get_default_item(self, idx):
        num_thinkers = self.get_num_thinkers()

        chat = self.prepare_chat(self.chat_kwargs, self.system_messages, num_thinkers)

        # Add all messages from the chat log
        item = self.hf_dataset[idx]

        # add problem query (from user to all)
        chat.add_message_from_string(
            role="user", content=item["question"], timestep=0, recipient="all"
        )
        answer_options = "The possible options for the answer are:\n"
        for ans_idx, ans in enumerate(item["options"]):
            answer_options += f"Option {ans_idx}: {ans}\n"
        chat.add_message_from_string(
            role="user", content=answer_options, timestep=0, recipient="all"
        )

        # add correct answer and reasoing trace
        ground_truth = f"The correct answer is option {item['answer_index']}. A possible reasoning to get there is: {item['cot_content']}"
        chat.add_message_from_string(
            role="system", content=ground_truth, timestep=0, recipient="orchestrator"
        )

        chat_name = self.name_or_path + f"_{item['question_id']}"

        chat = self.initialize_workspaces(chat, 
                                          orchestrator_init_content=chat.orchestrator_init_content, 
                                          thinker_init_content=chat.thinker_init_content)

        return copy.deepcopy(chat), chat_name

    def _get_question_ref_gold_ans_item(self, idx):
        # Add all messages from the chat log
        item = self.hf_dataset[idx]
        
        ans_choices = item["options"]
        answer_options = "Possible options for the answer are:\n"
        for ans_idx, ans in enumerate(ans_choices):
            ans_ch = self._map_idx_to_ch[ans_idx]
            answer_options += f"({ans_ch}) {ans}\n"
        
        question = f"{item['question']}\n{answer_options}"
        
        ans_idx = item['answer_index']
        ans = ans_choices[ans_idx]
        ans_ch = self._map_idx_to_ch[ans_idx]
        golden_answer = f"({ans_ch}) {ans}"
        reference_answer = f"A possible reasoning to get there is: {item['cot_content']}"
        
        outputs = dict(question=question,
                       reference_answer=reference_answer,
                       golden_answer=golden_answer)

        chat_name = self.name_or_path + f"_{item['question_id']}"

        return outputs, chat_name

    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

class ExploreTOMChatDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            **kwargs,
        )

    def _get_hf_features(self):
        return None

    def _get_default_item(self, idx):
        num_thinkers = self.get_num_thinkers()

        chat = self.prepare_chat(self.chat_kwargs, self.system_messages, num_thinkers)

        # Add all messages from the chat log
        item = self.hf_dataset[idx]

        # add problem query (from user to all)
        chat.add_message_from_string(
            role="user", content=item["infilled_story"], timestep=0, recipient="all"
        )
        chat.add_message_from_string(
            role="user", content=item["question"], timestep=0, recipient="all"
        )

        # add correct answer and reasoing trace
        ground_truth = f"The correct answer is {item['expected_answer']}"
        chat.add_message_from_string(
            role="system", content=ground_truth, timestep=0, recipient="orchestrator"
        )

        chat_name = self.name_or_path + f"_{idx}"

        chat = self.initialize_workspaces(chat, 
                                          orchestrator_init_content=chat.orchestrator_init_content, 
                                          thinker_init_content=chat.thinker_init_content)

        return copy.deepcopy(chat), chat_name

    def _get_question_ref_gold_ans_item(self, idx):
        item = self.hf_dataset[idx]
        chat_name = self.name_or_path + f"_{idx}"
        
        problem = item["question"]
        story_structure = item["story_structure"]
        infilled_story = item["infilled_story"]
        question=f"Here a story: {infilled_story}\nFrom the story, answer this question: {problem}"
        golden_answer=item["expected_answer"]
        reference_answer=f"Here is the structure of the story: {story_structure}. The expected answer is {golden_answer}."
        outputs = dict(question=question,
                       reference_answer=reference_answer,
                       golden_answer=golden_answer)
        
        return outputs, chat_name
    
    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)
        
class Multiverse1KDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            **kwargs,
        )

    def _get_hf_features(self):
        return None

    def _get_default_item(self, idx):
        raise NotImplementedError("to-be-implemented")

    def _get_question_ref_gold_ans_item(self, idx):
        # Add all messages from the chat log
        item = self.hf_dataset[idx]

        question = item['question']
        golden_answer = item['solution']
        reference_answer = item['gemini_attempt']
        
        outputs = dict(question=question,
                       reference_answer=reference_answer,
                       golden_answer=golden_answer)

        chat_name = self.name_or_path + f"_{idx}"

        return outputs, chat_name

    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

class BrainteaserDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split=None,  # not used, as split is a column
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = True,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=None,  # not used
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            use_load_from_disk=kwargs.pop("use_load_from_disk", True),
            local_path=kwargs.pop("local_path", name_or_path),
            **kwargs,
        )

    def _get_hf_features(self):
        # Not strictly needed for load_from_disk, but for completeness:
        return None

    def _get_default_item(self, idx):
        raise NotImplementedError("to-be-implemented")

    def _get_question_ref_gold_ans_item(self, idx):
        item = self.hf_dataset[idx]
        question = item['question']['stem']
        choices = item['question']['choices']
        answer = item['answerKey']
        split = item.get('split', None)
        # Compose a string for all choices
        choices_str = '\n'.join([f"{c['label']}: {c['text']}" for c in choices])
        outputs = dict(
            question=f"{question}\nChoices:\n{choices_str}",
            reference_answer=f"Correct answer: {answer}",
            golden_answer=answer,
            split=split,
        )
        chat_name = self.name_or_path + f"_{item['id']}"
        
        return outputs, chat_name
    
    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

class BBEHDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="all",  # default to "all" but can be specific task name
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = True,
        **kwargs,
    ):
        # For BBEH, we need to handle task-specific splits
        self.task_name = name if name else split
        self.split = split
        super().__init__(
            name_or_path,
            name=name,
            system_prompt_files=system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            use_load_from_disk=kwargs.pop("use_load_from_disk", True),
            local_path=kwargs.pop("local_path", name_or_path),
            **kwargs,
        )
        
        self.tasks = set(self.hf_dataset.keys())
        assert self.task_name in self.tasks, f"{self.task_name} not in {self.tasks}"
        print(f".... BBEH dataset loaded. Use task: {self.task_name}")

    def _get_hf_features(self):
        # Not strictly needed for load_from_disk, but for completeness:
        return None
    
    def _get_default_item(self, idx):
        raise NotImplementedError("to-be-implemented")
    
    def _get_question_ref_gold_ans_item(self, idx):
        item = self.hf_dataset[self.task_name][idx]
        
        question = item['input']
        golden_answer = item['target']
        reference_answer = f"The answer is {golden_answer}."        

        outputs = dict(
            question=question,
            reference_answer=reference_answer,
            golden_answer=golden_answer,
            task_name=item['task_name'],
            example_id=item['id']
        )
        
        chat_name = f"{self.name_or_path}_{self.task_name}_{item['id']}"
        
        return outputs, chat_name
    
    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

    def __len__(self):
        return len(self.hf_dataset[self.task_name])


class BigMathChatDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = False,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            **kwargs,
        )
        self._map_idx_to_ch = {i: c for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}

    def _get_hf_features(self):
        return None

    def _get_default_item(self, idx):
        raise NotImplementedError("not implemented")
    
    def _get_question_ref_gold_ans_item(self, idx):
        # Add all messages from the chat log
        item = self.hf_dataset[idx]
        question = item['problem']
        golden_answer = item['answer']
        reference_answer = item['answer']

        outputs = dict(question=question,
                       reference_answer=reference_answer,
                       golden_answer=golden_answer)

        chat_name = self.name_or_path + f"_{idx}"

        return outputs, chat_name

    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)

class DebateSpeechesDataset(HFChatDataset):
    def __init__(
        self,
        name_or_path,
        name=None,
        system_prompt_files=None,
        template_file=None,
        split="train",
        concatenate_workspace: Optional[bool] = False,
        log_order: Optional[List[str]] = None,
        hide_past_feedback: Optional[bool] = False,
        num_thinkers: Optional[int] = None,
        seed: Optional[int] = None,
        use_question_ref_gold_ans_format: bool = True,
        **kwargs,
    ):
        super().__init__(
            name_or_path,
            name,
            system_prompt_files,
            template_file=template_file,
            split=split,
            concatenate_workspace=concatenate_workspace,
            log_order=log_order,
            hide_past_feedback=hide_past_feedback,
            num_thinkers=num_thinkers,
            seed=seed,
            use_question_ref_gold_ans_format=use_question_ref_gold_ans_format,
            # use_load_from_disk=kwargs.pop("use_load_from_disk", True),
            # local_path=kwargs.pop("local_path", name_or_path),
            **kwargs,
        )

    def _get_hf_features(self):
        # Not strictly needed for load_from_disk, but for completeness:
        return None

    def _get_default_item(self, idx):
        raise NotImplementedError("to-be-implemented")

    def _get_question_ref_gold_ans_item(self, idx):
        item = self.hf_dataset[idx]

        topic_id = item["topic_id"]
        topic = item["topic"]
        source = item["source"]
        speech = item["text"]

        good_opening = item["goodopeningspeech"]
        most_support = item["mostargumentssupport"]
        interesting = item["interestingspeaker"]
        n_labelers = item["#labelers"]
        motion_set = item["motion_set"]

        question = (
            "You are one of several thinkers in an internal multi-party discussion.\n"
            "Your task is to discuss the following debate motion:\n\n"
            f"Motion: {topic}\n\n"
            "In this discussion, you should:\n"
            "- Propose clear arguments that support the motion.\n"
            "- Propose clear arguments that oppose the motion.\n"
            "- React to and refine ideas proposed by other thinkers (agree, disagree, extend, or question them).\n"
            "- Gradually move the group toward a deeper understanding of the issues involved.\n\n"
            "Focus on reasoning and analysis rather than rhetorical performance. "
            "You do NOT know any human-written speech or human ratings; rely only on your own reasoning.\n"
        )

        golden_answer = (
            "Human ratings for an opening speech on this motion are:\n"
            f"- goodopeningspeech: {good_opening}\n"
            f"- mostargumentssupport: {most_support}\n"
            f"- interestingspeaker: {interesting}"
        )

        reference_answer = (
            "Here is a human-written opening speech for this motion, "
            "along with metadata describing how it was rated:\n\n"
            f"[Human Opening Speech]\n{speech}\n\n"
            "[Metadata]\n"
            f"- topic_id: {topic_id}\n"
            f"- source: {source}\n"
            f"- motion_set: {motion_set}\n"
            f"- #labelers: {n_labelers}\n"
            f"- ratings: goodopeningspeech={good_opening}, "
            f"mostargumentssupport={most_support}, "
            f"interestingspeaker={interesting}\n"
        )

        outputs = dict(
            question=question,
            reference_answer=reference_answer,
            golden_answer=golden_answer,
        )

        chat_name = f"{self.name_or_path}_{topic_id}"

        return outputs, chat_name

    def __getitem__(self, idx):
        if self.use_question_ref_gold_ans_format:
            return self._get_question_ref_gold_ans_item(idx)
        return self._get_default_item(idx)


HF_DATASET_MAP = {
    "a-m-team/AM-DeepSeek-R1-Distilled-1.4M": AMDeepSeekChatDataset,
    "TIGER-Lab/MMLU-Pro": MMLUProChatDataset,
    "facebook/ExploreToM": ExploreTOMChatDataset,
    "Multiverse4FM/Multiverse-1K": Multiverse1KDataset,
    "brainteaser": BrainteaserDataset,
    "bbeh": BBEHDataset,  # Add the new BBEH dataset class
    "SynthLabsAI/Big-Math-RL-Verified": BigMathChatDataset,
    "ibm-research/debate_speeches": DebateSpeechesDataset,
}
