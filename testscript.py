
import os
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL = os.getenv("HF_MODEL")

if not API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found!")

if not MODEL:
    raise ValueError("HF_MODEL not found!")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

try:
    print("Testing model:", MODEL)
    print("Sending translation request...\n")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional English-to-Hindi "
                    "translator. Translate accurately without "
                    "omitting or summarizing information."
                )
            },
            {
                "role": "user",
                "content": (
                    "Translate into Hindi: The authority shall "
                    "ensure compliance with applicable regulations."
                )
            }
        ],
        temperature=0.2,
        max_tokens=200
    )

    print("SUCCESS!")
    print("Model:", MODEL)
    print("\nTranslation:")
    print(response.choices[0].message.content)

except APIStatusError as e:
    print("\nAPI ERROR")
    print("Status:", e.status_code)
    print("Error details:", e.body)

except Exception as e:
    print("\nUNEXPECTED ERROR")
    print(type(e).__name__, str(e))
