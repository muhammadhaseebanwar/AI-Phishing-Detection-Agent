import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_NAME = "AI-Based Smart Phishing Detection Agent"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

MODEL_NAME = "openai/gpt-oss-20b"

RISK_LEVELS = {
    "LOW": "Low Risk",
    "MEDIUM": "Medium Risk",
    "HIGH": "High Risk"
}