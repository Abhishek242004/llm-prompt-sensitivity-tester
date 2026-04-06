import json
from collections import defaultdict, Counter
import numpy as np


class Analyzer:
    def __init__(self, result_path: str = "", data=None):
        if data is not None:
            self.data = self._normalize_data(data)
            return

        if not result_path:
            raise ValueError("result_path is required when data is not provided")

        with open(result_path, "r") as f:
            loaded = json.load(f)

        self.data = self._normalize_data(loaded)

    def _normalize_data(self, data):
        if not isinstance(data, list):
            return data

        if data and isinstance(data[0], dict):
            sample = data[0]
            if "responses" in sample and "evaluations" in sample:
                return data
            if "prompt_style" in sample and "correct" in sample:
                return self._convert_eval_to_analysis(data)

        return data

    def _convert_eval_to_analysis(self, data):
        grouped = {}

        for item in data:
            idx = item.get("idx")
            if idx is None:
                idx = item.get("question_id")

            if idx is None:
                idx = f"unknown_{len(grouped)}"

            entry = grouped.setdefault(
                idx,
                {
                    "question_id": idx,
                    "question": item.get("question", ""),
                    "ground_truth": item.get("ground_truth", ""),
                    "responses": {},
                    "evaluations": {},
                },
            )

            prompt_style = item.get("prompt_style", "unknown")
            entry["responses"][prompt_style] = item.get("prediction", "")
            entry["evaluations"][prompt_style] = {
                "correct": bool(item.get("correct", False)),
                "confidence": 0.0,
            }

        return list(grouped.values())

    def extract_answer(self, text: str):
        if not isinstance(text, str):
            return None

        if "####" in text:
            return text.split("####")[-1].strip()
        return None

    def compute_accuracy(self):
        acc = defaultdict(list)

        for item in self.data:
            for prompt_type, eval_data in item["evaluations"].items():
                acc[prompt_type].append(eval_data["correct"])

        return {
            k: sum(v) / len(v) if len(v) > 0 else 0
            for k, v in acc.items()
        }

    def confidence_analysis(self):
        conf = defaultdict(list)
        correct = defaultdict(list)

        for item in self.data:
            for prompt_type, eval_data in item["evaluations"].items():
                conf[prompt_type].append(eval_data["confidence"])
                correct[prompt_type].append(eval_data["correct"])

        correlation = {}
        for k in conf:
            if len(conf[k]) > 1:
                correlation[k] = float(
                    np.corrcoef(conf[k], correct[k])[0, 1]
                )
            else:
                correlation[k] = 0.0

        return correlation

    def prompt_sensitivity(self):
        inconsistent = 0
        total = len(self.data)

        for item in self.data:
            answers = set()

            for resp in item["responses"].values():
                extracted = self.extract_answer(resp)
                if extracted is not None:
                    answers.add(extracted)

            if len(answers) > 1:
                inconsistent += 1

        return {
            "inconsistent_cases": inconsistent,
            "total": total,
            "sensitivity_rate": inconsistent / total if total > 0 else 0
        }

    def extraction_failures(self):
        failures = defaultdict(int)
        totals = defaultdict(int)

        for item in self.data:
            for prompt_type, resp in item["responses"].items():
                totals[prompt_type] += 1
                if self.extract_answer(resp) is None:
                    failures[prompt_type] += 1

        return {
            k: {
                "failures": failures[k],
                "total": totals[k],
                "failure_rate": failures[k] / totals[k] if totals[k] > 0 else 0
            }
            for k in totals
        }

    def consistency_score(self):
        consistent = 0
        total = len(self.data)

        for item in self.data:
            answers = []

            for resp in item["responses"].values():
                extracted = self.extract_answer(resp)
                if extracted is not None:
                    answers.append(extracted)

            if len(set(answers)) == 1 and len(answers) > 0:
                consistent += 1

        return {
            "consistent_cases": consistent,
            "total": total,
            "consistency_rate": consistent / total if total > 0 else 0
        }

    def majority_voting_accuracy(self):
        correct = 0
        total = len(self.data)

        for item in self.data:
            answers = []

            for resp in item["responses"].values():
                extracted = self.extract_answer(resp)
                if extracted is not None:
                    answers.append(extracted)

            if len(answers) == 0:
                continue

            majority = Counter(answers).most_common(1)[0][0]

            if majority == item["ground_truth"]:
                correct += 1

        return {
            "correct": correct,
            "total": total,
            "accuracy": correct / total if total > 0 else 0
        }

    def format_compliance(self):
        compliance = defaultdict(int)
        total = defaultdict(int)

        for item in self.data:
            for prompt_type, resp in item["responses"].items():
                total[prompt_type] += 1
                if "####" in resp:
                    compliance[prompt_type] += 1

        return {
            k: {
                "compliant": compliance[k],
                "total": total[k],
                "compliance_rate": compliance[k] / total[k] if total[k] > 0 else 0
            }
            for k in total
        }

    def run_full_analysis(self):
        return {
            "accuracy": self.compute_accuracy(),
            "confidence_correlation": self.confidence_analysis(),
            "prompt_sensitivity": self.prompt_sensitivity(),
            "consistency": self.consistency_score(),
            "majority_voting": self.majority_voting_accuracy(),
            "format_compliance": self.format_compliance(),
            "extraction_failures": self.extraction_failures()
        }
