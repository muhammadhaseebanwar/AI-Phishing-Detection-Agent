# AI-Phishing-Detection-Agent

AI- and machine-learning-based agent for analyzing potentially suspicious URLs, messages, and email content.

## Features

- URL and domain analysis
- Message and SMS-style scam analysis
- Email parsing and evidence-based email analysis
- Separate URL model scores and final risk assessments
- Human-review and NEEDS REVIEW outcomes
- Controlled feedback collection and approved correction export
- Tkinter desktop GUI
- Optional Groq-backed explanations

The detection tools provide decision support, not definitive security or legal determinations.

## Project Structure

- `gui/app.py` - Tkinter desktop application entrypoint
- `src/agent/` - LangGraph workflow and optional Groq explanation integration
- `src/detection/` - URL and message detection
- `src/email_security/` - Email parsing, evidence, text model, and Gmail integration
- `src/learning/` - Pending, approved, and rejected correction storage
- `src/feature_extraction.py` - URL feature extraction
- `models/` - Trained model artifacts
- `data/` - Runtime data, datasets, OAuth files, history, and feedback
- `reports/` - Model evaluation reports
- `tests/` - Automated regression and integration tests

## Installation

Use Python 3.11 or 3.12 and run commands from the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On restricted PowerShell systems, activation can be skipped by using:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Environment Setup

Copy the placeholder environment file:

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env` to a locally created API key. `.env` is ignored by Git and must never be committed.

The Groq integration is optional. The detector and GUI can operate without a working Groq API key.

Do not copy credentials from this repository or from OAuth downloads into source files.

## Launch the Application

```powershell
python gui/app.py
```

This is the implemented GUI entrypoint. The root `main.py` file is currently empty and is not a supported application entrypoint.

## Gmail OAuth Setup

Gmail integration uses the Gmail read-only scope:

`https://www.googleapis.com/auth/gmail.readonly`

Place the downloaded OAuth desktop client JSON at:

`data/gmail_credentials.json`

The application may create:

`data/gmail_token.json`

These files contain private OAuth information and are ignored by Git. The Gmail integration does not request send, delete, or modification permissions.

Before real Gmail use:

1. Create or select an OAuth desktop client in Google Cloud.
2. Add a permitted local redirect URI for the local OAuth flow.
3. Configure the application with a read-only Gmail scope.
4. Keep credential and token files outside source control.
5. Revoke credentials and tokens when they are no longer needed.

## Testing

Run the focused test suite or all tests:

```powershell
python -m pytest -q tests/test_url_detector.py tests/test_message_detector.py tests/test_correction_store.py
python -m pytest -q
```

## Datasets and Models

- URL model data is prepared by `src/data_preprocessing.py`.
- Message dataset preparation for the Hugging Face dataset `rasheq/scam-shield-sms` is implemented in `src/prepare_message_dataset.py`.
- Email dataset preparation is implemented in `src/email_security/dataset_builder.py`.
- Trained artifacts are stored under `models/`.
- Evaluation summaries are stored under `reports/`.

Raw email datasets and some processed datasets may contain personal or sensitive text. Review licenses and privacy requirements before redistribution. Git LFS rules cover CSV, joblib, and PKL files.

## Security Warnings

- Never commit `.env`, Gmail credentials, Gmail tokens, scan history, corrections, or private OAuth exports.
- The URL `risk_score` is a heuristic/final application assessment. URL model output is uncalibrated and is not a real-world probability.
- Message `risk_score` values are operational heuristic indexes, not probabilities.
- Feedback remains pending until explicitly approved.
- No feedback automatically retrains or replaces a model.

## Repository Cleanup Notes

`main.py` and `ai theoryfinalproject` are both zero-byte files and are not functional entrypoints. They were retained to avoid deleting project files. They should be excluded from distribution or replaced only after determining whether they contain required historical project information.
