import os
import sys
import json
import gc
import torch
import numpy as np
import pandas as pd
from functools import partial
from datasets import Dataset
from collections import defaultdict
from llmonk.utils import save_yaml, GenerateScriptConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, LogitsProcessor


# ============ Config ============

MODEL_NAME = os.environ.get("MODEL_NAME", "unsloth/Llama-3.3-70B-Instruct")  # paper: Llama-3.3-70B-Instruct for divide & conquer
TOKENS_PER_ROUND = 20
TOTAL_ROUNDS = 40


# ============ Prompt Templates ============

def format_problem_string(nodes, edges):
    return f"""N_Nodes = {nodes}
Edges is a N by N matrix where Edges[i][j] equals the cost of going from i to j. 
i and j both start from 0
Edges = {edges}\n"""

def get_collaborative_prompt(question, responses="", agent_id=1):
    return f"""The Floyd-Warshall algorithm is a graph algorithm used to find the shortest paths between all pairs of vertices in a weighted graph. It is particularly useful for dense graphs where you need to compute the shortest paths between every pair of nodes.

Here is the algorithm:

for each vertex k
    for each vertex i
        for each vertex j
            if Edges[i][j] > Edges[i][k] + Edges[k][j]
                Edges[i][j] = Edges[i][k] + Edges[k][j]


You and multiple other thinkers, will do the Floyd-Warshall algorithm collaboratviely on the question above
Your task is to generate updates to the Edges according to the algorithm, depeding on k.
According to the algorithm, you should:
1. Choose a (i,j) pair that has not been dealt with by other agents
2. Calculate Edges[i][k] + Edges[k][j]
3. Set Edges[i][j] to the larger of Edges[i][j] and Edges[k][j] + Edges[i][k]
You must declare the result of 3 using the following format, even if there is no change of value. That is, all pair of (i, j) must be registered by at least one thinker.
```
REGISTER Edges[i][j] = value
```
when all (i,j) pairs are registered collaboratively, the task is considered completed.
---

**Problem:**  
{question}  


conduct floyd-warshal for k = 0
---

Complete the calculations collaboratively for and update distance of all (i,j) pairs. The results of other thinkers will be provided to you as context. You response should focus on reaching the solution collaboratively as efficient as possible. Make sure information that you generate is not redundant to the group. It is thus important to consider the outputs of other agents during generation. Do not summarize other agents reponse, as it is too cost inefficient. Efficiency tips: Select an (i,j) pair that has not been solve by other agents yet, then solve the (i,j) pair. Do this iteratively until all (i,j) pairs are selected by at least one of the agents.

**Already registered entries by other agents:**
{responses} 

---

**You are Agent {agent_id}. Your Response:**
"""

def get_summary(x):

    # Split into lines
    lines = x.splitlines()
    
    # Find lines starting with REGISTER
    register_lines = []
    last_register_index = -1
    for idx, line in enumerate(lines):
        if line.strip().startswith("REGISTER"):
            register_lines.append(line)
            last_register_index = idx

    # Keep everything after the last REGISTER too
    if last_register_index != -1 and last_register_index + 1 < len(lines):
        register_lines.extend(lines[last_register_index + 1:])

    result = "\n".join(register_lines)

    return result

def get_response_concat(ls=None, exclude=None):
    #     template='''1. **Agent 1:** Since Line C has the highest efficiency (1.8 output per unit), we should allocate most resources to it. However, we should check if an even split or a more optimized distribution would yield better results.  

    # 2. **Agent 2:** We can define the total output as: O = 1.5A + 1.2B + 1.8C, where A + B + C = 120. This is now an optimization problem that may require calculus or linear programming to solve. 

    # 3. **Agent 3:** One way to solve this is by using the Lagrange multiplier method. We set up the function: L(A, B, C, λ) = 1.5A + 1.2B + 1.8C + λ(120 - A - B - C) and solve for the critical points.  '''
    #     response_format = '''{order}. **Agent {id_}:** '''
    if exclude==None:
        return ls
    else:
        agent_ids = [n+1 for n in range(len(ls)) if n > exclude] + [n+1 for n in range(len(ls)) if n < exclude]
        resps = [x for n,x in enumerate(ls) if n > exclude] + [x for n,x in enumerate(ls) if n < exclude]
        resps = ["\n".join(line for line in resp.split("\n")) for resp in resps]
        resps = [get_summary(x) + '\n' for n,(x, a) in enumerate(zip(resps,agent_ids))]
        resp_str = "".join(resps)
        return resp_str

# ============ Model Loading ============

def load_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    return model, tokenizer


# ============ Dataset Construction ============

def construct_example_dataset():
    node0 = 5
    edges_list = [
        np.array([[0, 4, np.inf, 5, np.inf], [np.inf, 0, 1, np.inf, 6], [2, np.inf, 0, 3, np.inf], [np.inf, np.inf, 1, 0, 2], [1, np.inf, np.inf, 4, 0]]),
        np.array([[0, 4, np.inf, 5, np.inf], [np.inf, 0, 1, np.inf, 6], [2, 6, 0, 3, np.inf], [np.inf, np.inf, 1, 0, 2], [1, 5, np.inf, 4, 0]])
    ]

    records = []
    for i, (inp, outp) in enumerate(zip(edges_list, edges_list[1:])):
        records.append({
            'question': format_problem_string(node0, inp),
            'node': node0,
            'k': i,
            'edges': inp.tolist(),
            'answer': outp.tolist(),
            'id': f"0-{i}"
        })

    return Dataset.from_pandas(pd.DataFrame(records))


# ============ Inference ============

def run_inference(model, tokenizer, prompt, temperature=0.6, max_tokens=100, num_return_sequences=1):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            min_new_tokens=2,
            num_return_sequences=num_return_sequences,
            bad_words_ids=[[tokenizer.convert_tokens_to_ids("<|eot_id|>")]],
        )

    responses = tokenizer.batch_decode(outputs, skip_special_tokens=False)
    assistant_response = [tokenizer.decode(tokenizer(r.split("<|start_header_id|>assistant<|end_header_id|>")[1], add_special_tokens=False)["input_ids"], skip_special_tokens=True) for r in responses]

    #print("r", assistant_response)
    return assistant_response

def get_registers(texts):
    # texts: List[text]
    edge2val = defaultdict(list)
    for text in texts:
        lines = text.splitlines()
        for line in lines:
            if line.startswith("REGISTER"):
                try:
                    k, v = line.split("=")
                except:
                    continue
                edge2val[k].append(v)
    
    return edge2val

def get_results(example, parallelism, save_dir, model, tokenizer, batch_size=1):

    report_callback = {}
    report_callback["registers_each_round"] = []
    report_callback["registers_each_round_len"] =[]
    report_callback["length_each_round"] = []
    report_callback["output_texts"] = []
    #====
    
        
    for nround in range(TOTAL_ROUNDS):
        print(f"\n=== ROUND {nround} ===")
        
        input_string_with_chat_formats = []
        for p in range(parallelism):

            # Use empty responses in round 0
            previous_responses = "" if nround == 0 else get_response_concat(report_callback["output_texts"], exclude=p)
            prompt = get_collaborative_prompt(
                question=example['question'],
                responses=previous_responses,
                agent_id=str(p + 1)
            )

            # start fresh or do continuation
            if nround == 0:
                chat_format = [{"role": "user", "content": prompt}]
                report_callback["prompt"] = prompt
                report_callback["question"] = example['question']
            else:
                chat_format = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": report_callback["output_texts"][p]}
                ]

            formatted = tokenizer.apply_chat_template(chat_format, tokenize=False)
            
            # we remove the eot for continuation
            if nround == 0:
                pass
            else:
                formatted = formatted.removesuffix("<|eot_id|>")

            input_string_with_chat_formats.append(formatted)

        output_text_round = []
        for i in range(0, len(input_string_with_chat_formats), batch_size):
            batch_inputs = input_string_with_chat_formats[i: i + batch_size]
            
            #(model, tokenizer, prompt, temperature=0.6, max_tokens=100):
            output_texts_batch = run_inference(
                model,
                tokenizer,
                batch_inputs,
                temperature=0.6,
                max_tokens=TOKENS_PER_ROUND,
                num_return_sequences=1
            )
            output_text_round += output_texts_batch[:]

        # Round update
        report_callback["output_texts"] = output_text_round[:]
        #print("r text", report_callback["output_texts"])
        #input()

        # Save intermediate outputs
        for j in range(parallelism):
            with open(f"temp{j}.txt", "w") as f:
                f.write(report_callback["output_texts"][j])

        round_lengths = [len(tokenizer.tokenize(text)) for text in report_callback["output_texts"]]
        print(f"Tokens per agent: {round_lengths}")
        report_callback["length_each_round"].append(round_lengths)

        edges2val = get_registers(report_callback["output_texts"])
        report_callback["registers_each_round"].append(edges2val)
        report_callback["registers_each_round_len"].append(len(edges2val))

        print(f"Registers discovered: {len(edges2val)}")

        if len(report_callback["registers_each_round_len"]) >= 10:
            if report_callback["registers_each_round_len"][-1] == 25:
                print("Early stop: Full coverage (25 registers).")
                break
            if report_callback["registers_each_round_len"][-9] >= report_callback["registers_each_round_len"][-1]:
                print("Early stop: Progress plateau detected.")
                break
    

    report_callback["last_round"] = len(report_callback["registers_each_round_len"])
    example["results"] = report_callback

    # save intemediate to allow continue from checkpoint
    outpath = os.path.join(save_dir, f"{example['id']}.yaml")
    save_yaml(outpath, report_callback)
    
    return example

# ============ Main Script ============

def main():
    # Parse arguments
    run_id = int(sys.argv[1])
    parallelism = int(sys.argv[2])
    save_dir = f"results-bloons2/floyd/{MODEL_NAME}/script_floyd/tokens_per_round{TOKENS_PER_ROUND}/p-{parallelism}-attempt-{run_id}"
    os.makedirs(save_dir, exist_ok=True)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(MODEL_NAME)

    # Construct dataset
    dataset = construct_example_dataset()

    # Run inference over dataset
    dataset = dataset.map(partial(get_results, parallelism=parallelism, save_dir=save_dir, model=model, tokenizer=tokenizer), num_proc=1)
    # for example in dataset:
    #     # Run multiple rounds
        

    #     return {
    #         "outputs": output_texts,
    #         "length_each_round": length_each_round,
    #         "registers_each_round": registers_each_round,
    #         "registers_each_round_len": registers_each_round_len
    #     }
    #     #prompt = get_collaborative_prompt(example['question'], responses="", agent_id=1)
    #     #result = run_inference(model, tokenizer, prompt)

    #     #print(f"ID: {example['id']}")
    #     #print(f"Prompt:\n{prompt}")
    #     #print(f"Response:\n{result}")
    #     #print("=" * 60)


if __name__ == "__main__":
    main()
