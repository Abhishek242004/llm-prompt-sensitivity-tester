from src.evaluation.evaluator import Evaluator
import json

eval=Evaluator()
with open("data/result/result.json","r") as f:
    data=json.load(f)

result_eval=eval.evaluate(data)
metric=eval.compute_metrics(result_eval)
accuracy_by_prompt=eval.accuracy_by_prompt(result_eval)

with open("data/result/result_eval.json","w") as f:
    json.dump(result_eval,f,indent=2)



print(f"The total number of prompts : {metric['total']}")
print(f"The accuracy of the model is : {metric['accuracy']}")
print(f"Total no of prompts that generate correct answers are : {metric['correct']}")

for prompt_style,ratio in accuracy_by_prompt.items():
    print(f"The accuracy of {prompt_style} style is : {ratio}")


