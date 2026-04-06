import re
from typing import List, Dict

class Evaluator:
    def __init__(self):
        pass

    def extract_answer(self,text):
        if not text:
            return ""
        
        text=text.strip()

        match = re.search(r"####\s*(.+)", text)
        if match:
            return match.group(1).strip().splitlines()[0]

        match = re.search(r"final answer[:\s]*(.+)", text, re.IGNORECASE)
        if match:
            return match.group(1).strip().splitlines()[0]

        matches = re.findall(r"-?\d+\.?\d*", text)
        if matches:
            return matches[-1]

        return ""
    
    def normalize(self, ans: str) -> str:
        if ans is None:
            return ""

        ans = ans.lower().strip()
        ans = re.sub(r"[^\w\s\.]", "", ans)

        return ans
    
    def exact_match(self, pred: str, truth: str) -> bool:
        try:
            return abs(float(pred) - float(truth)) < 1e-6
        except:
            return pred == truth
        
    def evaluate_item(self,item : Dict) -> Dict:
        raw_out=item.get("prediction")
        gt=item.get("ground_truth","")

        pred=self.extract_answer(raw_out)

        pred_norm=self.normalize(pred)
        gt_norm=self.normalize(gt)

        correct=self.exact_match(pred_norm,gt_norm)

        return{
            "idx":item.get("question_id"),
            "question" : item.get("question"),
            "ground_truth" : item.get("ground_truth"),
            "prompt_style" : item.get("prompt_style"),
            "prediction" : item.get("prediction",""),
            "correct" : correct
        }
    
    def evaluate(self, data: List[Dict]) -> List[Dict]:
        return [self.evaluate_item(item) for item in data]
    
    def compute_metrics(self, results: List[Dict]) -> Dict:
        total = len(results)
        correct = sum(r["correct"] for r in results)

        return {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0
        }
    
    def accuracy_by_prompt(self, results: List[Dict]) -> Dict:
        stats = {}

        for r in results:
            p = r["prompt_style"]

            if p not in stats:
                stats[p] = {"correct": 0, "total": 0}

            stats[p]["total"] += 1
            stats[p]["correct"] += int(r["correct"])

        return {
            k: v["correct"] / v["total"]
            for k, v in stats.items()
        }
    
    