import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

key = os.getenv("GEMINI_API_KEY")
print("API key detected:", bool(key))

if key:
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model="gemini-3.5-flash",
            contents="Say hello"
        )
        print(response.text)
    except Exception as e:
        print(type(e).__name__)
        print(str(e))
else:
    print("API key not found")