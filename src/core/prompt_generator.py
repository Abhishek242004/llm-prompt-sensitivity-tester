from typing import Optional, Dict, List

ANSWER_FORMAT = """
At the end of your response, output EXACTLY one line:

#### <final answer>

STRICT RULES:
- The final answer must be the actual value (number, word, or phrase)
- DO NOT output option numbers like 1, 2, 3, 4 or A, B, C, D
- DO NOT output labels like "Option A", "(B)", etc.
- DO NOT repeat the question
- DO NOT include units unless explicitly required
- DO NOT include any explanation after this line
- This must be the LAST line of your response

If the answer corresponds to a multiple-choice option, convert it to the actual answer text/value.

Examples:
Correct:
#### 42
#### photosynthesis

Incorrect:
#### A
#### 2
#### Option B
#### (C)
"""
class PromptGenerator:
    def __init__(self,few_shot: Optional[List[Dict]] = None):
        self.few_shot_examples = few_shot or []

    def format_few_shot(self) -> str:
        formatted = ""
        for ex in self.few_shot_examples:
            formatted += f"Q: {ex['question']}\nA: {ex['answer']}\n\n"
        return formatted

    def generate(self, question: str,sub : str) -> Dict[str, str]:
        few_shot_block = self.format_few_shot()

        prompts = {
            "direct": self.direct_prompt(question),
            "cot": self.cot_prompt(question),
            "instruction": self.instruction_prompt(question),
            "few_shot": self.few_shot_prompt(question, few_shot_block),
            "role_based": self.role_prompt(question,sub)
        }
        return prompts

    def direct_prompt(self, question: str) -> str:
        return (
            f"Solve the following problem.\n\n"
            f"Q: {question}\n"
            f"A:\n"
            f"{ANSWER_FORMAT}"
        )


    def cot_prompt(self, question: str) -> str:
        return (
            f"Solve the problem step by step.\n"
            f"Show all intermediate reasoning clearly before arriving at the final answer.\n"
            f"Ensure each step is logically correct.\n\n"
            f"Q: {question}\n"
            f"A:\n"
            f"{ANSWER_FORMAT}"
        )


    def instruction_prompt(self, question: str) -> str:
        return (
            f"You are an expert problem solver.\n"
            f"Carefully analyze the question and solve it accurately.\n"
            f"Double-check your reasoning before giving the final answer.\n\n"
            f"Q: {question}\n"
            f"A:\n"
            f"{ANSWER_FORMAT}"
        )


    def few_shot_prompt(self, question: str, few_shot_block: str) -> str:
        return (
            f"Solve the following problems using the same approach as shown in the examples.\n\n"
            f"{few_shot_block}\n"
            f"Now solve this:\n"
            f"Q: {question}\n"
            f"A:\n"
            f"{ANSWER_FORMAT}"
        )


    def role_prompt(self, question: str, sub: str) -> str:
        return (
            f"You are a highly accurate and careful {sub} expert.\n"
            f"You solve problems with precision and verify each step.\n"
            f"Mistakes are unacceptable.\n\n"
            f"Q: {question}\n"
            f"A:\n"
            f"{ANSWER_FORMAT}"
        )