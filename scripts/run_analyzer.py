from src.analysis.analyzer import Analyzer
import json


with open("data/result/result_eval.json", "r") as f:
    data = json.load(f)


analyzer = Analyzer(data=data)



analysis = analyzer.run_full_analysis()


with open("data/result/analysis.json", "w") as f:
    json.dump(analysis, f, indent=2)



print("\n========== ACCURACY ==========")
for k, v in analysis["accuracy"].items():
    print(f"{k}: {v:.4f}")


print("\n========== FORMAT COMPLIANCE ==========")
for k, v in analysis["format_compliance"].items():
    print(f"{k}: {v['compliance_rate']:.4f}")


print("\n========== EXTRACTION FAILURES ==========")
for k, v in analysis["extraction_failures"].items():
    print(f"{k}: {v['failure_rate']:.4f}")


print("\n========== PROMPT SENSITIVITY ==========")
ps = analysis["prompt_sensitivity"]
print(f"Inconsistent cases: {ps['inconsistent_cases']}/{ps['total']}")
print(f"Sensitivity rate: {ps['sensitivity_rate']:.4f}")


print("\n========== CONSISTENCY ==========")
cs = analysis["consistency"]
print(f"Consistent cases: {cs['consistent_cases']}/{cs['total']}")
print(f"Consistency rate: {cs['consistency_rate']:.4f}")


print("\n========== MAJORITY VOTING ==========")
mv = analysis["majority_voting"]
print(f"Correct: {mv['correct']}/{mv['total']}")
print(f"Accuracy: {mv['accuracy']:.4f}")


print("\n========== CONFIDENCE CORRELATION ==========")
for k, v in analysis["confidence_correlation"].items():
    print(f"{k}: {v:.4f}")