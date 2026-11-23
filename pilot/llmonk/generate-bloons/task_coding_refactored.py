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

MODEL_NAME = os.environ.get("MODEL_NAME", "unsloth/Llama-3.1-8B-Instruct")  # paper: Llama-3.1-8B-Instruct
TOKENS_PER_ROUND = 20
TOTAL_ROUNDS = 50


# ============ Prompt Templates ============

def format_problem_string(x):
    return x

def get_collaborative_prompt(question, responses="", agent_id=1):
    prompt = f'''You are an indiviudal playing a collaborative game, here are the rules.

1. There are multiple individuals. These individuals, Agent1, Agent2, Agent3 ... , try to answer a question in together. The answer is considered solved if the agents can COLLECTIVELY determine the final answer, even if each agent only has partial answers. 
2. Each of the individual will write some stuff that work towards the final answer (A will write some stuff down that helps all individuals work towards the final answer. B will also write some stuff down, to help all individuals work towards the final answer, etc..)
3. Information will be updated periodically in the "Responses from other agent section". Considering all the informtaion from other agents, each individual will continue contributing to the collective knowledge.
 
Please answer this quesiton.

**Problem:**  
{question}  

---

**Responses from other agents:**
{responses} 

---

You response should focus on reaching the solution collaboratively as efficient as possible. Make sure information that you generate is not redundant to the group. It is thus important to consider the outputs of other agents during generation. Do not summarize other agents reponse, as it is too cost inefficient.

**You are Agent {agent_id}. Your Response:**'''
    return prompt

def get_summary(x):

    return x

def get_response_concat(ls=None, exclude=None):
    template='''1. **Agent 1:** Since Line C has the highest efficiency (1.8 output per unit), we should allocate most resources to it. However, we should check if an even split or a more optimized distribution would yield better results.  

    2. **Agent 2:** We can define the total output as: O = 1.5A + 1.2B + 1.8C, where A + B + C = 120. This is now an optimization problem that may require calculus or linear programming to solve. 

    3. **Agent 3:** One way to solve this is by using the Lagrange multiplier method. We set up the function: L(A, B, C, λ) = 1.5A + 1.2B + 1.8C + λ(120 - A - B - C) and solve for the critical points.  '''
    response_format = '''**Agent {id_}:** '''
    if exclude==None:
        return ls
    else:
        agent_ids = [n+1 for n in range(len(ls)) if n < exclude] + [n+1 for n in range(len(ls)) if n > exclude]
        resps = [x for n,x in enumerate(ls) if n < exclude] + [x for n,x in enumerate(ls) if n > exclude]
        resps = ["\n".join(line for line in resp.split("\n")) for resp in resps]
        resps = [response_format.format(id_=a) + x + '\n' for n,(x, a) in enumerate(zip(resps,agent_ids))]

        #resps = [get_summary(x) + '\n' for n,(x, a) in enumerate(zip(resps,agent_ids))]
        resp_str = "".join(resps)
        #print(resp_str)
        #input(f"DEBUG RESP exclude {exclude}")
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
    records = pd.DataFrame(
        {
            'question': [r"""1. **Accepts** a list of student records, where each record is a dictionary containing:
   - a `"name"` key (string), and  
   - a `"scores"` key (list of numeric values representing test scores).
   Example:
   students_data = [
       {'name': 'Alice', 'scores': [88, 92, 79]},
       {'name': 'Bob', 'scores': [95, 85, 91]},
       {'name': 'Charlie', 'scores': [70, 65, 72]},
       {'name': 'Diana', 'scores': []}
   ]

2. For **each student**:
   - Calculate the **average score** (rounded to two decimal places).
   - Assign a **letter grade** based on the following scale:
     - A: 90–100
     - B: 80–89.99
     - C: 70–79.99
     - D: 60–69.99
     - F: below 60

3. **Format** each student’s result as a string using this structure:
   ```
   <Student Name>: Average = <average_score>, Grade = <letter_grade>
   ```
   Example: `Alice: Average = 86.33, Grade = B`

4. **Combine** all formatted results into a single multiline string, with each student’s report on a new line.

5. **Print** the final report."""],
            'id': [0]
        }
    )

    return Dataset.from_pandas(records)


# ============ Inference ============

def run_inference(model, tokenizer, prompt, temperature=0.6, max_tokens=100, num_return_sequences=1):
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, add_special_tokens=False).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            min_new_tokens=max_tokens,
            num_return_sequences=num_return_sequences,
            bad_words_ids=[[tokenizer.convert_tokens_to_ids("<|eot_id|>")]],
        )

    responses = tokenizer.batch_decode(outputs, skip_special_tokens=False)
    assistant_response = [tokenizer.decode(tokenizer(r.split("<|start_header_id|>assistant<|end_header_id|>")[1], add_special_tokens=False)["input_ids"], skip_special_tokens=True) for r in responses]

    #print("r", assistant_response)
    return assistant_response



def get_results(example, parallelism, save_dir, model, tokenizer, batch_size=1):

    report_callback = {}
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

        

        # Early stop: No early stop
        if True:
            pass
    

    report_callback["last_round"] = TOTAL_ROUNDS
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
    save_dir = f"results-bloons2/coding/{MODEL_NAME}/script_coding/tokens_per_round{TOKENS_PER_ROUND}/p-{parallelism}-attempt-{run_id}"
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
