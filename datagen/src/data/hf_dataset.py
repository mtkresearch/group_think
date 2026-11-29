"""Seed datasets. Each item is ({question, reference_answer, golden_answer}, sample_name)."""
import os

from datasets import load_dataset, load_from_disk


class SeedDataset:
    default_split = "train"
    load_from_disk_by_default = False

    def __init__(self, name_or_path, name=None, split=None, seed=None, use_load_from_disk=None,
                 local_path=None, **kwargs):
        self.name_or_path = name_or_path
        if use_load_from_disk is None:
            use_load_from_disk = self.load_from_disk_by_default
        if use_load_from_disk:
            self.hf_dataset = load_from_disk(local_path or name_or_path)
        else:
            cache_dir = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
            self.hf_dataset = load_dataset(name_or_path, name, split=split or self.default_split,
                                           cache_dir=cache_dir).shuffle(seed=seed)

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        return self.item(idx)


class MMLUProDataset(SeedDataset):
    default_split = "validation"

    def item(self, idx):
        item = self.hf_dataset[idx]
        options = "".join(f"({chr(65 + i)}) {ans}\n" for i, ans in enumerate(item["options"]))
        ans_idx = item["answer_index"]
        return dict(
            question=f"{item['question']}\nPossible options for the answer are:\n{options}",
            reference_answer=f"A possible reasoning to get there is: {item['cot_content']}",
            golden_answer=f"({chr(65 + ans_idx)}) {item['options'][ans_idx]}",
        ), f"{self.name_or_path}_{item['question_id']}"


class ExploreToMDataset(SeedDataset):
    def item(self, idx):
        item = self.hf_dataset[idx]
        gold = item["expected_answer"]
        return dict(
            question=f"Here a story: {item['infilled_story']}\nFrom the story, answer this question: {item['question']}",
            reference_answer=f"Here is the structure of the story: {item['story_structure']}. The expected answer is {gold}.",
            golden_answer=gold,
        ), f"{self.name_or_path}_{idx}"


class BrainTeaserDataset(SeedDataset):
    load_from_disk_by_default = True

    def item(self, idx):
        item = self.hf_dataset[idx]
        choices = "\n".join(f"{c['label']}: {c['text']}" for c in item["question"]["choices"])
        return dict(
            question=f"{item['question']['stem']}\nChoices:\n{choices}",
            reference_answer=f"Correct answer: {item['answerKey']}",
            golden_answer=item["answerKey"],
        ), f"{self.name_or_path}_{item['id']}"


class BBEHDataset(SeedDataset):
    """BIG-Bench Extra Hard; a DatasetDict with one split per task, selected by `split`."""
    load_from_disk_by_default = True

    def __init__(self, name_or_path, name=None, split="all", **kwargs):
        super().__init__(name_or_path, name=name, split=split, **kwargs)
        self.task_name = name if name else split
        assert self.task_name in self.hf_dataset, f"{self.task_name} not in {set(self.hf_dataset.keys())}"
        print(f".... BBEH dataset loaded. Use task: {self.task_name}")

    def __len__(self):
        return len(self.hf_dataset[self.task_name])

    def item(self, idx):
        item = self.hf_dataset[self.task_name][idx]
        return dict(
            question=item["input"],
            reference_answer=f"The answer is {item['target']}.",
            golden_answer=item["target"],
        ), f"{self.name_or_path}_{self.task_name}_{item['id']}"


class BigMathDataset(SeedDataset):
    def item(self, idx):
        item = self.hf_dataset[idx]
        return dict(
            question=item["problem"],
            reference_answer=item["answer"],
            golden_answer=item["answer"],
        ), f"{self.name_or_path}_{idx}"


class DebateSpeechesDataset(SeedDataset):
    """Open-ended debate motions (use with few_words.use_open_ended_mode: true)."""

    def item(self, idx):
        item = self.hf_dataset[idx]
        good_opening, most_support, interesting = (
            item["goodopeningspeech"], item["mostargumentssupport"], item["interestingspeaker"])
        question = (
            "You are one of several thinkers in an internal multi-party discussion.\n"
            "Your task is to discuss the following debate motion:\n\n"
            f"Motion: {item['topic']}\n\n"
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
            f"[Human Opening Speech]\n{item['text']}\n\n"
            "[Metadata]\n"
            f"- topic_id: {item['topic_id']}\n"
            f"- source: {item['source']}\n"
            f"- motion_set: {item['motion_set']}\n"
            f"- #labelers: {item['#labelers']}\n"
            f"- ratings: goodopeningspeech={good_opening}, "
            f"mostargumentssupport={most_support}, "
            f"interestingspeaker={interesting}\n"
        )
        return dict(question=question, reference_answer=reference_answer, golden_answer=golden_answer), \
            f"{self.name_or_path}_{item['topic_id']}"


HF_DATASET_MAP = {
    "TIGER-Lab/MMLU-Pro": MMLUProDataset,
    "facebook/ExploreToM": ExploreToMDataset,
    "brainteaser": BrainTeaserDataset,
    "bbeh": BBEHDataset,
    "SynthLabsAI/Big-Math-RL-Verified": BigMathDataset,
    "ibm-research/debate_speeches": DebateSpeechesDataset,
}


def get_dataset(name_or_path, **kwargs):
    if name_or_path not in HF_DATASET_MAP:
        raise ValueError(f"Unknown dataset {name_or_path}; choose from {list(HF_DATASET_MAP)}")
    return HF_DATASET_MAP[name_or_path](name_or_path, **kwargs)
