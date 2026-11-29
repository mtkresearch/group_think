"""Baselines without Group Think: single-chain generation (Base / CoT) and independent parallel sampling."""
import torch
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.no_grad()
def generate_parallel_samples(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = None,
    num_paths: int = 1,  # This will be total number of parallel samples
    max_path_tokens: int = 512,
    verbose: bool = False,
    batch_size: int = 2,  # New parameter for batch size control
    **kwargs,
):
    """
    Generate num_paths independent samples using batched generation.
    Adapts the MATH.py batching logic for local model generation.
    """

    if system_prompt is None:
        system_prompt = "You are a helpful assistant."

    # Format the prompt using chat template
    formatted_text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt},
         {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        return_tensors=None,
    )

    # Validate batching constraint
    assert num_paths % batch_size == 0, f"num_paths ({num_paths}) must be divisible by batch_size ({batch_size})"

    # Tokenize input once
    tok_output = tokenizer(formatted_text, return_tensors="pt")
    prefix_ids = tok_output.input_ids.to(device)
    attn_mask = tok_output.attention_mask.to(device)
    prefix_len = prefix_ids.shape[-1]

    # Generate samples in batches (adapted from MATH.py loop)
    all_samples = []
    for _ in tqdm(range(num_paths // batch_size), desc="Generating batches", disable=not verbose):

        # Generate batch_size samples in this iteration
        out = model.generate(
            prefix_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_path_tokens,
            num_return_sequences=batch_size,  # Generate batch_size samples at once
            do_sample=True,
            temperature=0.7,  # You might want to make this configurable
            pad_token_id=tokenizer.eos_token_id,
        )

        # Decode each sample in the batch
        for i in range(batch_size):
            gen_ids = out[i][prefix_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            all_samples.append(text)

    # Format output in group think style
    # "text": flattened response for all "thinkers"
    thinker_texts = []
    for i, text in enumerate(all_samples):
        thinker_texts.append(f"Thinker {i+1}: {text}")
    flattened_text = "\n\n".join(thinker_texts)

    # "group_traces": per-sample dictionary
    group_traces = {str(i): text for i, text in enumerate(all_samples)}

    return {
        "text": flattened_text,
        "group_traces": group_traces,
    }


@torch.no_grad()
def base_generate(
    model,
    tokenizer,
    prompt: str,
    system_prompt: str = None,
    num_paths: int = 1,
    max_path_tokens: int = 512,
    verbose: bool = False,
    **kwargs,
):
    
    if system_prompt is None:
        system_prompt = "You are a helpful assistant."
    

    formatted_text = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        return_tensors=None,
    )

    prefix_text = formatted_text
    tok_output = tokenizer(prefix_text, return_tensors="pt")
    prefix_ids = tok_output.input_ids.to(device)
    attn_mask = tok_output.attention_mask.to(device)
    # prefix_out = model(input_ids=prefix_ids, use_cache=True)
    # prefix_past = prefix_out.past_key_values

    out = model.generate(
        prefix_ids,
        attention_mask=attn_mask,
        max_length=prefix_ids.shape[-1] + num_paths * max_path_tokens,
    )

    full_ids = out[0]
    prefix_len = prefix_ids.shape[-1]
    gen_ids = full_ids[prefix_len:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "group_traces": {"0": text} if text else {},
    }
