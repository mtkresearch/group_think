
from typing import List, Dict, Optional
import json
import copy


TEXT_INFILLING_SPECIAL_TOKENS=["<Parallel>", "</Parallel>", "<Path>", "</Path>"]

TAG_TOKEN_IDS = {
    'parallel_start': '<Parallel>',
    'parallel_end': '</Parallel>',
    'path_start': '<Path>',
    'path_end': '</Path>',
    'goal_start': '<Goal>',
    'goal_end': '</Goal>',
    'conclusion_start': '<Conclusion>',
    'conclusion_end': '</Conclusion>',
}

GEMMA_2_CHAT_TEMPLATE_W_SYS="{{ bos_token }}{% if messages[0]['role'] == 'system' %}{% set first_user_prefix = messages[0]['content'] + '\n\n' %}{% set loop_messages = messages[1:] %}{% else %}{% set first_user_prefix = '' %}{% set loop_messages = messages %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else '') + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"

GEMMA_2_REPLACEMENTS = {
    "<unused0>": "<Path>",
    "<unused1>": "</Path>",
    "<unused2>": "<Parallel>",
    "<unused3>": "</Parallel>"
}

LLAMA_3_3_REPLACEMENTS = {
    "<|reserved_special_token_0|>": "<Path>",
    "<|reserved_special_token_1|>": "</Path>",
    "<|reserved_special_token_2|>": "<Parallel>",
    "<|reserved_special_token_3|>": "</Parallel>"
}


def patch_tokenizer_vocab(tokenizer, replacements: Dict[str, str], new_chat_template: str=None):
    """
    Patches the tokenizer's vocabulary in-memory by replacing keys in the vocab dictionary.
    This is useful for models with fixed vocabularies or unused tokens.
    
    Args:
        tokenizer: The tokenizer object (must be a Fast tokenizer backed by HuggingFace Tokenizers).
        replacements: A dictionary mapping {old_token: new_token}.
    
    Returns:
        A new tokenizer object with the patched vocabulary.
    """
    from tokenizers import Tokenizer as HFTokenizer
    
    # Get the backend JSON data
    try:
        tokenizer_json = json.loads(tokenizer.backend_tokenizer.to_str())
    except AttributeError:
        raise ValueError("This method only works with Fast tokenizers backed by the `tokenizers` library.")

    # Track which replacements were actually applied
    replaced_tokens = set()

    # A. Patch the Vocab (model.vocab)
    if "model" in tokenizer_json and "vocab" in tokenizer_json["model"]:
        vocab = tokenizer_json["model"]["vocab"]
        # Create a new vocab dict to avoid runtime modification issues
        new_vocab = copy.deepcopy(vocab)
        
        for old_token, new_token in replacements.items():
            if old_token in vocab:
                token_id = vocab[old_token]
                # Remove old key, add new key with same ID
                del new_vocab[old_token]
                new_vocab[new_token] = token_id
                replaced_tokens.add(old_token)
        
        tokenizer_json["model"]["vocab"] = new_vocab

    # B. Patch the Added Tokens list (if applicable)
    if "added_tokens" in tokenizer_json:
        for item in tokenizer_json["added_tokens"]:
            if item["content"] in replacements:
                replaced_tokens.add(item["content"])
                item["content"] = replacements[item["content"]]

    # Check for any tokens that weren't found anywhere
    for old_token in replacements:
        if old_token not in replaced_tokens:
            raise RuntimeError(f"Token {old_token} not found in vocab or added_tokens, please check your replacement map.")

    # C. Re-build the tokenizer from the patched JSON string
    patched_backend = HFTokenizer.from_str(json.dumps(tokenizer_json))
    
    # D. Wrap it back into the high-level Transformers object
    new_tokenizer = tokenizer.__class__(
        tokenizer_object=patched_backend, 
        **tokenizer.init_kwargs
    )
    
    # Restore manual settings like chat_template
    if tokenizer.chat_template is not None:
        new_tokenizer.chat_template = tokenizer.chat_template

    if new_chat_template is not None:
        new_tokenizer.chat_template = new_chat_template
    
    return new_tokenizer


def setup_special_tokens(tokenizer):
    if 'Qwen2.5' in tokenizer.name_or_path:
        tokenizer.add_special_tokens({"additional_special_tokens": TEXT_INFILLING_SPECIAL_TOKENS})
    elif 'gemma-2' in tokenizer.name_or_path:
        tokenizer = patch_tokenizer_vocab(tokenizer, replacements=GEMMA_2_REPLACEMENTS, new_chat_template=GEMMA_2_CHAT_TEMPLATE_W_SYS)
    elif 'Llama-3.3' in tokenizer.name_or_path:
        tokenizer = patch_tokenizer_vocab(tokenizer, replacements=LLAMA_3_3_REPLACEMENTS)
    else:
        raise NotImplementedError(f"Model {tokenizer.name_or_path} is not supported.")
    
    return tokenizer
    
