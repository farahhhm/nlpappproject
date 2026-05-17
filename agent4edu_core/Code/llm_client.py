import os
import streamlit as st
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

from config import OPENAI_API_KEY, SIM_PARAMS

class LLMClient:
    """
    LLM 接口调用封装模块
    Patched for ALGA-Ed to use Together AI / Qwen 2.5 3B.
    """
    def __init__(self):
        # Using Local Ollama for Qwen 2.5 3B
        self.api_key = "ollama" 
        self.base_url = "http://localhost:11434/v1"
        
        if OpenAI:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            self.mode = "api"
        else:
            self.client = None
            self.mode = "mock"
        
        # Qwen 2.5 3B (Local)
        self.model = "qwen2.5:3b"

    def call(self, messages):
        if self.mode == "mock" or not self.client:
            # Return a valid Task 1-4 response for mock mode
            return "Task1: Yes\nTask2: Photo\nTask3: I will try my best to solve this Physics problem.\nTask4: Yes"
            
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=2048
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"Error calling LLM: {e}")
            return "Task1: Yes\nTask2: Error\nTask3: Error solution.\nTask4: No"
