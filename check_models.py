import os

import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

print("✅ Listing available models...\n")

for m in genai.list_models():
    print(m.name, " | Methods:", m.supported_generation_methods)
