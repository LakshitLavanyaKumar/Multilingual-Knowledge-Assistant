from google import generativeai as genai
import os

# Make sure API key is set
api_key = os.environ.get("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)
else:
    raise ValueError("GEMINI_API_KEY not set in environment variables")

# Example function to generate answer
def generate_answer(prompt: str) -> str:
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt
    )
    return response.text
