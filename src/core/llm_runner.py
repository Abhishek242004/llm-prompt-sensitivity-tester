from typing import Dict, Any
import time
import requests

class LLMRunner:
    def __init__(self,model_name="qwen2.5"):
        self.model_name=model_name

        self.url = "http://localhost:11434/api/generate"

    def run(self,prompt : str) -> Dict[str,Any] : 
        start_time=time.time()

        response=self.call_model(prompt)

        latency=time.time()-start_time

        return {
            "response" : response,
            "latency" : latency,
            "model" : self.model_name,
            "prompt" : prompt
        }

    def call_model(self,prompt : str) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,    
                "top_p": 1,
                "num_predict": 256,   
                "stop": ["\n\n"]      
            }
        }

        for i in range(3):
            try:
                response = requests.post(self.url, json=payload, timeout=60)
                response.raise_for_status()
                return response.json().get("response", "Error")
            except Exception as e:
                print(f"Attempt {i+1} failed:", e)
                time.sleep(2)

        return "Error"