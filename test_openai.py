
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

key = os.getenv("OPENAI_API_KEY")

if not key:
    print("ERROR: OpenAI API key was not found in .env")
else:
    try:
        client = OpenAI(api_key=key)
        response = client.responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
            input="Reply with: OpenAI connection successful!"
        )
        print(response.output_text)
    except Exception as e:
        print("OpenAI connection error:", str(e))
