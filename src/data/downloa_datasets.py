from datasets import load_dataset
import json
import os
from collections import defaultdict


def download_data():
    os.makedirs("data/raw/gsm8k/",exist_ok=True)
    os.makedirs("data/raw/mmlu/",exist_ok=True)

    gsm8k=load_dataset("gsm8k","main")

    gsm_data=[]
    for i,item in enumerate(gsm8k["test"]):
        gsm_data.append({
            "id" : f"gsm_{i}",
            "question":item["question"],
            "answer" : item["answer"],
            "category" : "math",
            "subcategory" : "word_problems",
            "source" : "gsm8k"
        })

    gsm_data=gsm_data[:20]

    with open("data/raw/gsm8k/gsm8k.json",'w') as f:
        json.dump(gsm_data,f,indent=2)


    mmlu=load_dataset("cais/mmlu","all")
    mmlu_data=[]

    sub=defaultdict(list)

    for item in mmlu["test"] :
        sub[item["subject"]].append(item)

    counter=0

    SELECTED_SUBJECTS = [
        "high_school_biology",
        "high_school_chemistry",
        "high_school_physics",
        "anatomy",
        "virology",
        
        "high_school_world_history",
        "high_school_us_history",
        "high_school_geography",
        "prehistory",
        
        "philosophy",
        "logical_fallacies",
        "moral_scenarios",
        
        "sociology",
        "public_relations",
        "international_law"
    ]

    for subject in SELECTED_SUBJECTS:
        items=sub[subject]
        for item in items[:3]:
            mmlu_data.append({
                "id" : f"mmlu_{counter}",
                "question" : item["question"],
                "answer" : item["choices"][item["answer"]],
                "choices" : item["choices"],
                "category" : "general_knowledge",
                "subcategory" : subject,
                "source" : "mmlu"
            })
            counter+=1
    with open("data/raw/mmlu/mmlu.json",'w') as f:
        json.dump(mmlu_data,f,indent=2) 


download_data()