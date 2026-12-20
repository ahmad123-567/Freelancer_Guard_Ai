# FreelanceGuard AI
Agentic AI platform that detects fake clients, suspicious offers, payment risks and unfair contracts.

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Deploy (Streamlit Community Cloud)
1. Push these files to a public GitHub repo (app.py, agents.py, requirements.txt).
2. share.streamlit.io -> New app -> select repo, branch, main file = app.py.
3. Advanced settings -> Secrets:  OPENAI_API_KEY = "sk-..."
4. Deploy.
