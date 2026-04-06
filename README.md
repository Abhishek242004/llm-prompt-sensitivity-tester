# LLM Prompt Sensitivity Tester

## Overview
This project systematically evaluates how different prompting strategies impact the reasoning performance of large language models (LLMs). It evaluates multiple prompting techniques and reports accuracy, consistency, and output format compliance.

Prompting strategies included:
- Direct prompting
- Chain-of-thought (CoT)
- Instruction-based prompting
- Few-shot prompting
- Role-based prompting

This project demonstrates how prompt design choices directly influence LLM reasoning performance and output reliability.

## Features
- Modular prompt generation pipeline
- Multiple prompting strategies
- Evaluation framework for model outputs
- Metrics: accuracy, format compliance, consistency
- Lightweight and reproducible setup

## Project Structure
.
├── data/
│   └── sample/
│       └── sample.json
├── scripts/
│   ├── run_experiment.py
│   ├── run_evaluation.py
│   └── run_analyzer.py
├── src/
│   ├── core/
│   ├── analysis/
│   ├── evaluation/
│   └── data/
├── README.md
├── LICENSE
└── .gitignore

## Dataset
This repository includes a small sample dataset for quick testing. Full datasets such as GSM8K and MMLU can be integrated using the dataset loading scripts.

## Setup
```bash
git clone https://github.com/Abhishek242004/llm-prompt-sensitivity-tester.git
cd llm-prompt-sensitivity-tester

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the Pipeline
1) Generate model responses:
```bash
PYTHONPATH=. python scripts/run_experiment.py
```

2) Evaluate predictions:
```bash
PYTHONPATH=. python scripts/run_evaluation.py
```

3) Analyze results:
```bash
PYTHONPATH=. python scripts/run_analyzer.py
```

Outputs are written to:
- data/result/result.json
- data/result/result_eval.json
- data/result/analysis.json

## Commands (Quick Run)
```bash
python scripts/run_experiment.py
python scripts/run_evaluation.py
python scripts/run_analyzer.py
```

## Results
Note: Result files are generated during execution and are not included in the repository.

### Accuracy
| Prompting strategy | Accuracy |
|---|---:|
| Direct | 0.4909 |
| Chain-of-thought | 0.5273 |
| Instruction | 0.5273 |
| Few-shot | 0.5091 |
| Role-based | 0.5455 |

### Format compliance
| Prompting strategy | Compliance |
|---|---:|
| Direct | 0.9818 |
| CoT | 1.0000 |
| Instruction | 1.0000 |
| Few-shot | 1.0000 |

## Key Insights
- Role-based prompting achieved the highest accuracy.
- Chain-of-thought and instruction prompting improved reasoning performance over direct prompting.
- Format compliance was near-perfect for structured prompting strategies.
- Prompt design significantly impacts model reliability and output quality.

## Future Improvements
- Add consistency and confidence metrics
- Expand dataset size and diversity
- Support multiple LLM backends (OpenAI, Ollama, etc.)
- Add visualization dashboards for analysis
- Automate experiment tracking

## Benchmarks
- GSM8K (grade school math reasoning)
- MMLU (multi-domain knowledge evaluation)

## License
This project is licensed under the MIT License.

## Contributions
Contributions and suggestions are welcome.
