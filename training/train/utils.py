"""Group Think training utilities: special tokens, attention mask, position ids, collator."""
from typing import List, Any, Dict, Union, Optional
import json
import copy

import trl
from transformers import DataCollatorForLanguageModeling
import torch
from torch.utils.data import SequentialSampler

TEXT_INFILLING_SPECIAL_TOKENS = ["<Parallel>", "</Parallel>", "<Path>", "</Path>"]

TAG_TOKEN_IDS = {
    'parallel_start': '<Parallel>',
    'parallel_end': '</Parallel>',
    'path_start': '<Path>',
    'path_end': '</Path>',
}

LLAMA_3_3_REPLACEMENTS = {
    "<|reserved_special_token_0|>": "<Path>",
    "<|reserved_special_token_1|>": "</Path>",
    "<|reserved_special_token_2|>": "<Parallel>",
    "<|reserved_special_token_3|>": "</Parallel>"
}


def initialize_token_embeddings(model, tokenizer, new_tokens: List[str]):
    """
    Initializes the embeddings of the given new_tokens by averaging the embeddings 
    of their constituent base words.
    """
    embed = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()
    tied = embed.weight.data_ptr() == lm_head.weight.data_ptr()

    for tok in new_tokens:
        # Skip if token is not in vocab (shouldn't happen if added correctly)
        if tok not in tokenizer.get_vocab():
            print(f"Warning: Token {tok} not found in tokenizer vocab. Skipping initialization.")
            continue
            
        base_word = tok.strip("<>").strip("||")
        # Use add_special_tokens=False to get the IDs of the base word parts
        base_ids = tokenizer(base_word, add_special_tokens=False).input_ids
        
        # Filter out unknown tokens
        valid_ids = [i for i in base_ids if i != tokenizer.unk_token_id]
        
        if not valid_ids:
            raise ValueError(f"Failed to init {tok}, all base tokens are unknown. Please change your special token.")
            
        if len(valid_ids) < len(base_ids):
             print(f"Warning: Some base tokens for {tok} are unknown. Using available tokens: {[tokenizer.convert_ids_to_tokens(i) for i in valid_ids]}")

        # Compute average embedding
        avg_embed = embed(torch.tensor(valid_ids, device=model.device)).mean(dim=0)
        special_id = tokenizer.convert_tokens_to_ids(tok)
        
        # Set the embedding
        embed.weight.data[special_id] = avg_embed
        
        # Set the LM head weight if not tied (or if shapes match and we want to be safe)
        if not tied and lm_head.weight.shape == embed.weight.shape:
            avg_lm_logits = lm_head.weight.data[valid_ids].mean(dim=0)
            lm_head.weight.data[special_id] = avg_lm_logits.clone()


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


def setup_special_tokens(model, 
                         tokenizer, 
                         new_tokens: List[str] = None, 
                         strategy: str = "add", 
                         replacement_map: Optional[Dict[str, str]] = None,
                         new_chat_template: Optional[str] = None):
    """
    Orchestrates the addition or replacement of special tokens and their initialization.
    
    Args:
        model: The model to update.
        tokenizer: The tokenizer to update.
        new_tokens: List of new tokens to ensure exist.
        strategy: "add" (resize embeddings) or "replace" (swap unused tokens).
        replacement_map: If strategy is "replace", map {old_token: new_token}.
        
    Returns:
        The updated tokenizer (since replacement creates a new object).
    """
    if strategy == "replace":
        if replacement_map is None:
            raise ValueError("replacement_map must be provided for 'replace' strategy")
        
        print(f"Replacing tokens using map: {replacement_map}")
        tokenizer = patch_tokenizer_vocab(tokenizer, replacement_map, new_chat_template)
        
        # For 'replace', the new tokens are the values in the map
        # We only initialize those that are in new_tokens
        tokens_to_init = [t for t in new_tokens if t in replacement_map.values()]
        
    else: # strategy == "add"
        if new_tokens is None:
            raise ValueError("new_tokens must be provided for 'add' strategy")
        print(f"Adding special tokens: {new_tokens}")
        tokenizer.add_special_tokens({"additional_special_tokens": new_tokens})
        model.resize_token_embeddings(new_num_tokens=len(tokenizer), pad_to_multiple_of=64)
        tokens_to_init = new_tokens

    # Initialize embeddings
    initialize_token_embeddings(model, tokenizer, tokens_to_init)
    
    return tokenizer


def generate_groupthink_attention_mask(input_ids, tokenizer, device='cpu'):
    seq_len = len(input_ids)
    # Start with a lower triangular matrix (causal mask)
    bool_attention_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)) # Keep bool intermediate mask
    # Assuming single-token tags for simplicity based on original code
    # If tags can be multi-token, this conversion needs adjustment
    parallel_start_id = tokenizer.convert_tokens_to_ids(TAG_TOKEN_IDS['parallel_start'])
    parallel_end_id = tokenizer.convert_tokens_to_ids(TAG_TOKEN_IDS['parallel_end'])
    path_start_id = tokenizer.convert_tokens_to_ids(TAG_TOKEN_IDS['path_start'])
    path_end_id = tokenizer.convert_tokens_to_ids(TAG_TOKEN_IDS['path_end'])

    structure_stack = []
    i = 0
    while i < seq_len:
        current_token_id = input_ids[i]

        # Check <Parallel> start
        if current_token_id == parallel_start_id:
            structure_stack.append({'type': 'parallel', 'start_marker_index': i, 'path_spans': []})
            i += 1
            continue

        # Check <Path> start
        elif current_token_id == path_start_id:
            structure_stack.append({'type': 'path', 'start_marker_index': i})
            i += 1
            continue

        # Check </Path> end
        elif current_token_id == path_end_id:
            path_end_marker_index = i + 1

            if not structure_stack or structure_stack[-1]['type'] != 'path':
                raise ValueError(f"</Path> found at index {i} without a matching <Path> block on stack.")

            closed_path_block = structure_stack.pop()

            # Find the nearest enclosing parallel block to add this path span
            enclosing_parallel_block = None
            for block in reversed(structure_stack):
                if block['type'] == 'parallel':
                    enclosing_parallel_block = block
                    break

            if enclosing_parallel_block is None:
                raise ValueError(f"Path block ending at {i} is not enclosed within any <Parallel> block.")

            # Add the span including markers
            path_start_marker_index = closed_path_block['start_marker_index']
            if path_start_marker_index < path_end_marker_index:
                 enclosing_parallel_block['path_spans'].append((path_start_marker_index, path_end_marker_index))

            i = path_end_marker_index
            continue

        # Check </Parallel> end
        elif current_token_id == parallel_end_id:
            parallel_end_marker_index = i + 1

            if not structure_stack or structure_stack[-1]['type'] != 'parallel':
                 raise ValueError(f"</Parallel> found at index {i} without a matching <Parallel> block on stack.")

            closed_parallel_block = structure_stack.pop()
            path_spans_in_this_block = closed_parallel_block['path_spans']

            num_paths = len(path_spans_in_this_block)
            if num_paths > 1:
                all_i_indices_to_mask = []
                all_j_indices_to_mask = []
                all_i_cross_indices_lower = []
                all_j_cross_indices_lower = []
                all_i_cross_indices_upper = []
                all_j_cross_indices_upper = []
                for path_idx_a in range(num_paths):
                    start_a, end_a = path_spans_in_this_block[path_idx_a]
                    # Ensure valid span before creating range
                    if start_a >= end_a: continue
                    indices_a = torch.arange(start_a, end_a, device=device)

                    for path_idx_b in range(path_idx_a + 1, num_paths):
                        start_b, end_b = path_spans_in_this_block[path_idx_b]
                        # Ensure valid span before creating range
                        if start_b >= end_b: continue
                        indices_b = torch.arange(start_b, end_b, device=device)

                        # Use broadcasting to get all (i, j) pairs efficiently
                        grid_i, grid_j = torch.meshgrid(indices_a, indices_b, indexing='ij')

                        all_i_indices_to_mask.append(grid_i.flatten())
                        all_j_indices_to_mask.append(grid_j.flatten())

                        all_i_cross_indices_upper.append(torch.tril(grid_i, diagonal=-1).flatten())
                        all_j_cross_indices_upper.append(torch.tril(grid_j, diagonal=-1).flatten())

                        all_i_cross_indices_lower.append(torch.triu(grid_i, diagonal=1).flatten())
                        all_j_cross_indices_lower.append(torch.triu(grid_j, diagonal=1).flatten())

                if all_i_indices_to_mask: # Check if there's anything to mask
                    final_i = torch.cat(all_i_indices_to_mask)
                    final_j = torch.cat(all_j_indices_to_mask)

                    # Apply mask using advanced indexing (ensure indices are valid)
                    # For bool mask, False means masked
                    bool_attention_mask[final_i, final_j] = False
                    bool_attention_mask[final_j, final_i] = False # Symmetric masking

                if all_i_cross_indices_upper: # Check if there's anything to mask
                    final_i = torch.cat(all_i_cross_indices_upper)
                    final_j = torch.cat(all_j_cross_indices_upper)

                    # Apply mask using advanced indexing (ensure indices are valid)
                    # For bool mask, False means masked
                    bool_attention_mask[final_i, final_j] = True

                    final_i = torch.cat(all_i_cross_indices_lower)
                    final_j = torch.cat(all_j_cross_indices_lower)

                    # Apply mask using advanced indexing (ensure indices are valid)
                    # For bool mask, False means masked
                    bool_attention_mask[final_j, final_i] = True # Symmetric masking
            elif num_paths <= 1:
                # No masking needed if 0 or 1 path within the parallel block
                pass

            i = parallel_end_marker_index
            continue

        # Move to next token if no tag matched
        i += 1
    # --- End of parsing loop ---

    # Final check for unclosed blocks
    if structure_stack:
        print(structure_stack)
        print(len(input_ids))
        print(tokenizer.decode(input_ids))
        unclosed_types = [block['type'] for block in structure_stack]
        raise ValueError(f"Input sequence ended with unclosed blocks: {unclosed_types}")

    # Convert the final boolean mask to float format (0.0 for True, -inf for False)
    float_attention_mask = torch.full_like(bool_attention_mask, -torch.inf, dtype=torch.float)
    float_attention_mask = float_attention_mask.masked_fill(bool_attention_mask, 0.0)

    return float_attention_mask


def generate_groupthink_textinfilling_position_ids(input_ids: List[int], tokenizer, shift=3000) -> List[int]:
    """Position ids: path 0 continues after the prompt; path k>0 restarts at k * shift."""
    # Get special token IDs
    tag_ids = {
        tag: tokenizer.convert_tokens_to_ids(token)
        for tag, token in TAG_TOKEN_IDS.items()
    }

    position_ids = torch.arange(len(input_ids), device='cpu', dtype=torch.long)
    parallel_stack = []

    path_counter = 0
    i = 0
    while i < len(input_ids):
        token_id = input_ids[i]
        current_block_state = parallel_stack[-1] if parallel_stack else None
        # --- Tag Matching Logic --- 
        if token_id == tag_ids['parallel_start']:
            parallel_stack.append({
                'max_path_len': 0,
                'is_in_path': False,
                'path_start_pos_id': -1,
            })
        elif token_id == tag_ids['path_start'] and current_block_state:
            current_block_state['is_in_path'] = True
            current_block_state['path_start_pos_id'] = i

        elif token_id == tag_ids['path_end'] and current_block_state and current_block_state['is_in_path']:
            path_start_pos_id = current_block_state['path_start_pos_id']
            if path_counter > 0:
                position_ids[path_start_pos_id: i+1] = position_ids[path_start_pos_id: i+1] - position_ids[path_start_pos_id] + shift * path_counter
            path_counter += 1
            # Update max path length for this parallel block
            current_block_state['max_path_len'] = max(
                current_block_state['max_path_len'],
                i - current_block_state['path_start_pos_id'] + 1,
            )
            # Reset path state
            current_block_state['is_in_path'] = False

        elif token_id == tag_ids['parallel_end'] and parallel_stack:
            parallel_stack.pop()
            position_ids[i] = position_ids[-2] + 1
        
        i += 1

    # Final check for unclosed blocks (optional, for robustness)
    if parallel_stack:
        print("Warning: Input sequence ended with unclosed <Parallel> blocks.")
        # Depending on requirements, either raise error or handle gracefully
        # raise ValueError("Input sequence ended with unclosed <Parallel> blocks.")

    # Sanity check length
    if len(position_ids) != len(input_ids):
         raise ValueError("Position ID generation length mismatch!")

    return position_ids


class TextInfillingDataCollatorForCompletionOnlyLM(DataCollatorForLanguageModeling):
    """Pads a batch and attaches the Group Think 4D attention mask and position ids.

    Labels come from DataCollatorForLanguageModeling(mlm=False): input_ids with
    padding set to -100, i.e. the loss covers the whole sequence (prompt included).
    """
    def __init__(self,
                 tokenizer,
                 max_length=None,
                 shift: int = 3000,
                 **kwargs):
        super().__init__(tokenizer=tokenizer, **kwargs)
        self.max_length = max_length
        self.shift = shift
        self.tokenizer = tokenizer

    def torch_call(self, examples: List[Union[List[int], Any, Dict[str, Any]]]) -> Dict[str, Any]:
        attention_masks = []
        position_ids_list = []

        for example in examples:
            if isinstance(example, dict):
                input_ids = example['input_ids']
            elif isinstance(example, str):
                input_ids = self.tokenizer.encode(example)

            attention_masks.append(generate_groupthink_attention_mask(
                input_ids, self.tokenizer))
            position_ids_list.append(generate_groupthink_textinfilling_position_ids(
                input_ids, self.tokenizer, shift=self.shift))

        batch = super().torch_call(examples)
        final_seq_len = batch['input_ids'].shape[1]

        batch['attention_mask'] = torch.zeros(
            len(examples), 1, final_seq_len, final_seq_len,
            dtype=torch.float, device='cpu')
        batch['position_ids'] = torch.zeros(
            len(examples), final_seq_len,
            dtype=torch.long, device='cpu')

        for i in range(len(examples)):
            original_len = attention_masks[i].shape[0]
            if original_len >= final_seq_len:
                batch['attention_mask'][i, 0] = (
                    attention_masks[i][:final_seq_len, :final_seq_len])
                batch['position_ids'][i] = (
                    position_ids_list[i][:final_seq_len])
            else:
                batch['attention_mask'][i, 0, :original_len, :original_len] = (
                    attention_masks[i])
                batch['attention_mask'][i, 0, :original_len, original_len:] = (
                    -torch.inf)
                batch['attention_mask'][i, 0, original_len:, :] = -torch.inf
                batch['position_ids'][i, :original_len] = (
                    position_ids_list[i])
                if original_len > 0:
                    batch['position_ids'][i, original_len:] = (
                        position_ids_list[i][-1])

        return batch


class SequentialSFTTrainer(trl.SFTTrainer):
    """
    Custom SFTTrainer that uses sequential sampling instead of random sampling
    """
    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        """Override sampler method to use sequential sampling instead of random sampling"""
        if self.train_dataset is None or not hasattr(self.train_dataset, '__len__'):
            return None
        
        # If group_by_length is set, still use length-grouped sampler
        if self.args.group_by_length:
            return super()._get_train_sampler()
        else:
            # Use sequential sampler
            return SequentialSampler(self.train_dataset)
