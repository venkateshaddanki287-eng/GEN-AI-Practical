import os
from dotenv import load_dotenv
from google import genai

# Step 1: Load environment variables
load_dotenv()

# Step 2: Read gemini api key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found.")

# Step 3: Initialize Gemini API Client
client = genai.Client(api_key=api_key)

# Step 4: Send prompt to Gemini
response = client.models.generate_content(model="gemini-3.5-flash-lite", contents="What is Artificial Intelligence? Explain in simple words.")

# Step 5: Display the response
print("\nLLM Response: ")
print(response.text)