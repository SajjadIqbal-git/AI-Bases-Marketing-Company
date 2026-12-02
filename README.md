# Postroom

Company login, then one **Generate** button. The caption comes from the saved brand profile (CoralBricks, OpenAI, or Gemini). Images come from Gemini when Gemini is selected, or OpenAI otherwise. Post both to the connected personal LinkedIn profile.

## Setup

1. Copy `.env.example` to `.env`.
2. Set `CORAL_API_KEY`, `OPENAI_API_KEY`, and optionally `GEMINI_API_KEY` separately. The Coral and Gemini keys are not OpenAI keys.
3. Set `LINKEDIN_CLIENT_ID`, `LINKEDIN_CLIENT_SECRET`, and `SESSION_SECRET`.
4. In the LinkedIn app, the redirect URL is `http://localhost:8000/auth/callback`.
5. Install and run:

```powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open http://localhost:8000, register the company, then use Studio.
