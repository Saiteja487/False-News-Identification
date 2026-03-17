import os
from dotenv import load_dotenv
from google import genai

# Load API key from .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

print("API Key Loaded:", bool(api_key))

if not api_key:
    print("ERROR: GEMINI_API_KEY not found in .env file!")
    exit(1)

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Say hello in one short sentence.",
    config={
        "temperature": 0.2
    }
)

print("Response:")
print(response.text)