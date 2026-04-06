import json
import os 
import re

def clean_text(st):
    return st.strip().replace("\n"," ")

def clean_gsm8k_answer(ans):
    if "####" in ans:
        return ans.split("####")[-1].strip()
    return ans.strip()


def normalize(ans):
    ans = ans.lower().strip()
    ans = re.sub(r"[^\w\s\.]", "", ans)
    return ans

def process_gsm8k(path):
    cleaned=[]

    with open(path,"r") as f:
        data=json.load(f)

    for i,item in enumerate(data):
        cleaned.append({
            "id":f"gsm_{i}",
            "question" : clean_text(item["question"]),
            "answer" : normalize(clean_gsm8k_answer(item["answer"])),
            "type" : "gsm8k",
            "subject" : item["subcategory"]
        })
    return cleaned


def process_mmlu(path):
    cleaned=[]

    with open(path,"r") as f:
        data=json.load(f)

    for i,item in enumerate(data) : 
        format_question = clean_text(item["question"])+"\nOption:\n"+"\n".join(item["choices"])

        cleaned.append({
            "id" : f"mmlu_{i}",
            "question" : format_question,
            "answer" : normalize(item["answer"]),
            "type" : "mmlu",
            "subject" : item["subcategory"]
        })

    return cleaned
    
def clean_data():

    gsm8k_path="data/raw/gsm8k/gsm8k.json"
    mmlu_path="data/raw/mmlu/mmlu.json"

    output_path="data/processed/cleaned_dataset.json"

    os.makedirs("data/processed/",exist_ok=True)

    gsm_data=process_gsm8k(gsm8k_path)

    mmlu_data=process_mmlu(mmlu_path)

    final_data=gsm_data+mmlu_data

    print(f"Sample size = {len(final_data)}")


    with open(output_path,"w") as f:
        json.dump(final_data,f,indent=2)
    

    print(f"saved the dataset in the output path -> {output_path}")
clean_data()
