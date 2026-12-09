
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from groq import Groq
from config import GROQ_API_KEY, MODEL_NAME

if not GROQ_API_KEY:
    print("ERROR: Groq API key not found in .env file")

else:
    try:
        client = Groq(api_key=GROQ_API_KEY)

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with: Groq connection successful!"
                }
            ],
            max_completion_tokens=100
        )

        print("SUCCESS: Groq API connected!")
        print("Response:", response.choices[0].message.content)

    except Exception as error:
        print("Groq connection failed:", error)
