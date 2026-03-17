import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
print("---- ENV CHECK ----")
if api_key is None:
    print("❌ GEMINI_API_KEY not found in environment.")
elif api_key.strip() == "":
    print("⚠ GEMINI_API_KEY is empty.")
else:
    print("✅ GEMINI_API_KEY loaded successfully.")
    print("Key starts with:", api_key[:8] + "...")
    print("Key length:", len(api_key))