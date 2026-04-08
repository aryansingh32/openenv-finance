# Hugging Face Spaces Deployment Guide
# Personal Finance Coach — OpenEnv

## Step 1 — Create the Space

1. Go to https://huggingface.co/new-space
2. Fill in:
   - **Space name**: `personal-finance-coach`
   - **License**: MIT
   - **SDK**: Docker       ← IMPORTANT
   - **Hardware**: CPU Basic (free tier is fine)
3. Click **Create Space**

## Step 2 — Push your code

```bash
# Unzip the project
unzip personal-finance-coach-openenv.zip
cd openenv-finance

# Initialize git and push to your HF Space
git init
git add .
git commit -m "Initial submission — Personal Finance Coach OpenEnv"

# Replace YOUR_USERNAME below
git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/personal-finance-coach
git push -u origin main
```

HF will automatically build the Docker image and start the server.
Watch the **Logs** tab — it should show:
  INFO: Application startup complete.
  INFO: Uvicorn running on http://0.0.0.0:7860

## Step 3 — Set the HF_TOKEN secret (for inference.py)

In your Space → Settings → Repository secrets, add:
  HF_TOKEN   = your OpenAI or HF Inference API key
  MODEL_NAME = gpt-4o-mini
  API_BASE_URL = https://api.openai.com/v1

## Step 4 — Verify deployment

```bash
SPACE_URL="https://YOUR_USERNAME-personal-finance-coach.hf.space"

# Health check
curl $SPACE_URL/health

# List tasks
curl $SPACE_URL/tasks

# Run a quick episode
curl -X POST $SPACE_URL/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task1_categorize"}'
```

## Step 5 — Run inference

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="sk-..."
export ENV_SERVER_URL="https://YOUR_USERNAME-personal-finance-coach.hf.space"

python inference.py
```

## Submission checklist

[ ] Space deploys and returns 200 on /health
[ ] /reset, /step, /state all respond correctly
[ ] inference.py runs to completion under 20 min
[ ] [START]/[STEP]/[END] logs appear in stdout
[ ] openenv validate passes (pip install openenv-core && openenv validate)
