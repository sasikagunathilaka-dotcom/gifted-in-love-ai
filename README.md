# Gifted in Love — Automated ZeroGPU AI Try-On Web App

## Deploy Free on Render (Web Service)
1. Upload `app.py`, `requirements.txt`, and the `templates/` folder (`templates/index.html`) to GitHub.
2. Create a free Hugging Face Access Token at https://huggingface.co/settings/tokens (Read permission).
3. In Render Dashboard -> New + -> Web Service -> Connect your GitHub repo:
   - Runtime: Python 3
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `gunicorn app:app --timeout 120`
   - Instance Type: Free
4. Add Environment Variables in Render:
   - `HF_TOKEN`: your Hugging Face token (`hf_...`)
   - `HF_SPACE`: `fashn-ai/fashn-vton-1.5` (or your own duplicated ZeroGPU Space)
5. Deploy and test Step 3 Virtual Try-On live!
