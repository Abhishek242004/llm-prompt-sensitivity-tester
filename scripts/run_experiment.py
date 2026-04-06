import json 
import os
from tqdm import tqdm

from src.core.prompt_generator import PromptGenerator
from src.core.llm_runner import LLMRunner

data_path="data/processed/cleaned_dataset.json"
few_s_path="data/processed/few_shot.json"
output_path="data/result/result.json"

def load_data(path):
    with open(path,"r") as f:
        data=json.load(f)
    return data

def save_results(results,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    with open(path,"w") as f:
        json.dump(results,f,indent=2)

def run():
    data=load_data(data_path)
    few_shot=load_data(few_s_path)
    runner=LLMRunner()
    pg=PromptGenerator(few_shot=few_shot)

    all_results=[]

    for idx,item in enumerate(tqdm(data,desc="Question")):
        question=item["question"]
        answer=item["answer"]

        prompts=pg.generate(question,item["subject"])

        for style,prompt in tqdm(prompts.items(),desc="Styles",leave=False):
            response=runner.run(prompt)

            result={
                "question_id":idx,
                "question" : question,
                "ground_truth" : answer,
                "prediction" : response.get("response","Error"),
                "latency" : response.get("latency",None),
                "prompt" : response.get("prompt",""),
                "prompt_style" : style,
                "subject" : item["subject"]
            }

            all_results.append(result)
            if len(all_results) % 20 == 0:
                save_results(all_results, output_path)

    save_results(all_results,output_path)

    
run()
