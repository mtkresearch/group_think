"""Group Think inference engine (the decoder used for all results in the paper).

All thinkers share one KV cache: prompt || thinker_1 || ... || thinker_N. At every
step each thinker decodes one token while attending to the prompt and to every
token generated so far by all thinkers. Thinker i uses position ids starting at
i * shift (thinker 0 continues after the prompt), matching training.
"""
import torch
from typing import List, Tuple
from transformers import DynamicCache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD_TOKEN_ID = 0  # set from the tokenizer in group_think_cross_attend_generate_v2

DEFAULT_SYSTEM_PROMPT = (
    "You are participating in a group think session where multiple thinkers are "
    "answering the question in parallel resulting in concurrent thinking paths."
)


class PathState:
    """State of one thinker: its token ids, its own KV cache and its length."""
    def __init__(self, ids, past, length):
        self.ids = ids  # tensor (1, seq_len)
        self.past = past  # tuple of (k, v) per layer
        self.length = length
        self.finished = False


# -------------------------
# Shared KV memory
# -------------------------
def build_global_memory(prefix_past, path_states: List[PathState], prefix_len: int):
    """
    Build a single memory for all paths:
    prefix || suffix(path0) || suffix(path1) || ...
    Returns (batched_mem, offsets, mem_len).
    batched_mem is already expanded to batch size P.
    """
    suffix_lens = [p.length for p in path_states]
    num_layers = len(prefix_past)

    # compute offsets
    offsets = []
    cur = prefix_len
    for s in suffix_lens:
        offsets.append((cur, cur + s))
        cur += s

    mem_layers = []
    for l in range(num_layers):
        prefix_k, prefix_v = prefix_past[l]
        suffix_keys, suffix_vals = [], []
        for i, p in enumerate(path_states):
            s_len = suffix_lens[i]
            if s_len > 0:
                # Extract the suffix part from each path's past
                sk = p.past[l][0][:, :, prefix_len : prefix_len + s_len, :].contiguous()
                sv = p.past[l][1][:, :, prefix_len : prefix_len + s_len, :].contiguous()
            else:
                n_heads, head_dim = p.past[l][0].shape[1], p.past[l][0].shape[3]
                sk = p.past[l][0].new_zeros((1, n_heads, 0, head_dim))
                sv = p.past[l][1].new_zeros((1, n_heads, 0, head_dim))
            suffix_keys.append(sk)
            suffix_vals.append(sv)
        
        # Concatenate prefix with all suffix parts
        # Make sure all tensors have the same batch size (1) before concatenating
        all_keys = [prefix_k] + suffix_keys
        all_vals = [prefix_v] + suffix_vals
        
        # Ensure all tensors have the same batch size
        for i in range(len(all_keys)):
            if all_keys[i].shape[0] != 1:
                all_keys[i] = all_keys[i].unsqueeze(0)
            if all_vals[i].shape[0] != 1:
                all_vals[i] = all_vals[i].unsqueeze(0)
        
        mem_k = torch.cat(all_keys, dim=2)
        mem_v = torch.cat(all_vals, dim=2)

        # expand to batch size P here
        P = len(path_states)
        mem_layers.append(
            (
                mem_k.expand(P, -1, -1, -1).contiguous(),
                mem_v.expand(P, -1, -1, -1).contiguous(),
            )
        )

    mem_len = mem_layers[0][0].shape[2]
    assert mem_len == prefix_len + sum(suffix_lens), "Memory length mismatch!"

    return tuple(mem_layers), offsets, mem_len


def split_global_memory(
    returned_batched_past, prefix_len, offsets: List[Tuple[int, int]], mem_len: int
):
    """
    Reconstruct per-path pasts after model call.
    Each path's past = prefix || suffix(path_i) || new_token(path_i)
    """
    num_layers = len(returned_batched_past)
    batch = returned_batched_past[0][0].shape[0]
    assert len(offsets) == batch, "Offsets length must equal batch size"

    per_path_pasts = []
    for b in range(batch):
        layers = []
        for l in range(num_layers):
            ret_k = returned_batched_past[l][0][b : b + 1]
            ret_v = returned_batched_past[l][1][b : b + 1]
            pref_k = ret_k[:, :, :prefix_len, :].contiguous()
            pref_v = ret_v[:, :, :prefix_len, :].contiguous()
            start, end = offsets[b]
            if end > start:
                path_k = ret_k[:, :, start:end, :].contiguous()
                path_v = ret_v[:, :, start:end, :].contiguous()
            else:
                n_heads, head_dim = ret_k.shape[1], ret_k.shape[3]
                path_k = ret_k.new_zeros((1, n_heads, 0, head_dim))
                path_v = ret_v.new_zeros((1, n_heads, 0, head_dim))
            new_k = ret_k[:, :, mem_len : mem_len + 1, :].contiguous()
            new_v = ret_v[:, :, mem_len : mem_len + 1, :].contiguous()
            k_concat = torch.cat([pref_k, path_k, new_k], dim=2)
            v_concat = torch.cat([pref_v, path_v, new_v], dim=2)
            layers.append((k_concat, v_concat))
        per_path_pasts.append(tuple(layers))
    return per_path_pasts


# -------------------------
# Core generator
# -------------------------
def _prepare_batch_input_and_position_ids(path_states, prefix_len, shift):
    # prepare batch inputs
    batch_input_ids, batch_position_ids = [], []
    for i, p in enumerate(path_states):
        if p.finished:
            batch_input_ids.append(torch.tensor([[PAD_TOKEN_ID]], device=device))
        else:
            batch_input_ids.append(p.ids[:, -1:].to(device))
        
        cur_pos = i * shift + p.length + (prefix_len if i == 0 else 0)
        batch_position_ids.append(torch.tensor([[cur_pos]], device=device))

    batch_input_ids = torch.cat(batch_input_ids, dim=0).to(device)
    batch_position_ids = torch.cat(batch_position_ids, dim=0).to(device)
    return batch_input_ids, batch_position_ids
    
def _convert_global_mem_to_cache(global_mem):
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(global_mem):
        cache.update(k, v, layer_idx)
    return cache


def generate_one_step(tokenizer,
                      model,
                      path_states,
                      prefix_past,
                      prefix_len,
                      max_path_tokens,
                      shift,
                      teacher_forced_next_tokens=None,
                      verbose=False):
    # Build global memory (same for each path)
    global_mem, offsets, mem_len = build_global_memory(
        prefix_past, path_states, prefix_len
    )

    batch_input_ids, batch_position_ids = _prepare_batch_input_and_position_ids(path_states, prefix_len, shift)
    if verbose:
        print(f"Path input ids: {batch_input_ids}; tokens: {tokenizer.batch_decode(batch_input_ids, skip_special_tokens=False)}; pos ids = {batch_position_ids}")

    P = len(path_states)
    cache = _convert_global_mem_to_cache(global_mem)
    # Attention mask must cover full sequence: past KV cache + new token
    attn_mask = torch.ones((P, mem_len + 1), dtype=torch.long, device=device)

    out = model(
        input_ids=batch_input_ids,
        past_key_values=cache,
        attention_mask=attn_mask,
        position_ids=batch_position_ids,
        use_cache=True,
    )

    next_tokens = torch.argmax(out.logits[:, -1, :], dim=-1)  # greedy
    returned_batched_past = out.past_key_values

    # Convert DynamicCache back to tuple format for split_global_memory
    returned_batched_past_tuple = tuple(
        (returned_batched_past[l][0], returned_batched_past[l][1])
        for l in range(len(returned_batched_past))
    )
    new_pasts = split_global_memory(
        returned_batched_past_tuple, prefix_len, offsets, mem_len
    )

    for i, p in enumerate(path_states):
        if p.finished:
            continue
        p.past = new_pasts[i]
        tok = next_tokens[i].view(1, 1)
        if teacher_forced_next_tokens is not None and teacher_forced_next_tokens[i] is not None:
            tok = torch.tensor([[teacher_forced_next_tokens[i]]], device=p.ids.device).view(1, 1)
        p.ids = torch.cat([p.ids, tok], dim=1).to(device)
        p.length += 1

        if (
            "</Path>" in tokenizer.decode(p.ids[0], skip_special_tokens=False)
            or p.length >= max_path_tokens
        ):
            p.finished = True
            if verbose:
                print(f"[engine] Path {i+1} finished.")

    return path_states


@torch.no_grad()
def group_think_cross_attend_generate_v2(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = None,
    num_paths: int = 4,
    shift: int = 3000,
    max_path_tokens: int = 256,
    verbose: bool = True,
):
    """Generate `num_paths` concurrent thinkers for `prompt`. Returns a list of PathState."""
    global PAD_TOKEN_ID, device
    PAD_TOKEN_ID = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    # Resolve device from the model so all tensors land on the correct GPU
    # when the model is sharded via device_map="auto".
    device = next(model.parameters()).device

    if system_prompt is None:
        system_prompt = DEFAULT_SYSTEM_PROMPT

    formatted_text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    formatted_text += "<Parallel>"

    prefix_ids = tokenizer(formatted_text, return_tensors="pt").input_ids.to(device)
    prefix_out = model(input_ids=prefix_ids, use_cache=True)
    prefix_len = prefix_ids.shape[1]

    # Freeze prefix KV as tuples to prevent in-place DynamicCache mutation
    prefix_past = tuple(
        (prefix_out.past_key_values[l][0], prefix_out.past_key_values[l][1])
        for l in range(len(prefix_out.past_key_values))
    )

    if verbose:
        print(f"Prefix len: {prefix_len}")

    # === Initialize path states with the template "<Path>\nThinker i:\n"
    path_pt_texts = [f"<Path>\nThinker {i + 1}:\n" for i in range(num_paths)]
    path_pt_ids = [tokenizer(pt_text, return_tensors="pt").input_ids.to(device) for pt_text in path_pt_texts]
    path_pt_lengths = [pt_ids.shape[1] for pt_ids in path_pt_ids]

    # 1. Each path's first template token (<Path>) only sees the prompt, not the other paths.
    path_states = []
    for i in range(num_paths):
        seed_ids = path_pt_ids[i][:, :1]
        seed_len = seed_ids.shape[1]
        start_pos = (i * shift) + (prefix_len if i == 0 else 0)
        position_ids = torch.arange(start_pos, start_pos + seed_len, device=device).view(1, 1)
        seed_cache = _convert_global_mem_to_cache(prefix_past)
        seed_out = model(
            input_ids=seed_ids,
            past_key_values=seed_cache,
            position_ids=position_ids,
            use_cache=True,
        )
        # Convert to tuple format so each PathState owns independent KV tensors
        seed_past = tuple(
            (seed_out.past_key_values[l][0], seed_out.past_key_values[l][1])
            for l in range(len(seed_out.past_key_values))
        )
        path_states.append(PathState(path_pt_ids[i][:, :2].clone(), seed_past, seed_len))

    # 2. The rest of the template is teacher-forced with cross-path attention.
    # PathState already holds template tokens 0 and 1.
    path_prefill_positions = [2 for _ in range(num_paths)]
    max_prefill_length = max(path_pt_lengths)
    max_path_tokens_adjusted = max_path_tokens + max_prefill_length - 1

    while not all(p.finished for p in path_states):
        teacher_forced_next_tokens = []
        all_paths_done_prefill = True
        for i, path_state in enumerate(path_states):
            if path_state.finished:
                teacher_forced_next_tokens.append(None)
            elif path_prefill_positions[i] < path_pt_lengths[i]:
                all_paths_done_prefill = False
                teacher_forced_next_tokens.append(path_pt_ids[i].squeeze()[path_prefill_positions[i]].item())
            else:
                teacher_forced_next_tokens.append(None)

        if all_paths_done_prefill:
            break

        path_states = generate_one_step(tokenizer, model,
                                        path_states, prefix_past, prefix_len, max_path_tokens_adjusted, shift,
                                        teacher_forced_next_tokens, verbose)

        for i in range(num_paths):
            if not path_states[i].finished and path_prefill_positions[i] < path_pt_lengths[i]:
                path_prefill_positions[i] += 1

    # 3. Free generation
    while not all(p.finished for p in path_states):
        path_states = generate_one_step(tokenizer, model,
                                        path_states, prefix_past, prefix_len, max_path_tokens_adjusted, shift,
                                        None, verbose)

    return path_states
