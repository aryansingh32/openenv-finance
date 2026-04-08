---
title: Personal Finance Coach — OpenEnv
emoji: 💰
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
  - finance
  - budgeting
  - real-world
  - reinforcement-learning
---

# 💰 Personal Finance Coach — OpenEnv

> **A real-world AI agent training environment for personal finance skills.**  
> Built for the OpenEnv hackathon. Impacts everyone who earns, spends, and saves.

---

## 🧭 What Is This?

**Personal Finance Coach** is an [OpenEnv](https://openenv.dev)-compliant environment where AI agents are trained and evaluated on three progressive personal finance tasks:

| # | Task | Difficulty | Steps | Max Reward |
|---|------|-----------|-------|-----------|
| 1 | Transaction Categorizer | 🟢 Easy | 10 | 1.0 |
| 2 | Budget Overspending Detective | 🟡 Medium | 5 | 1.0 |
| 3 | Zero-Based Budget Planner | 🔴 Hard | 3 | 1.0 |

Every task simulates something real humans deal with monthly. The environment provides **dense reward signals** with partial credit — agents receive feedback every step, not just at episode end.

---

## 🏗️ Environment Description

### Why Personal Finance?

- **Universal impact** — every adult deals with budgeting, bills, and spending decisions
- **Measurable correctness** — budgets have arithmetic constraints; anomalies are objectively detectable
- **Progressive complexity** — from pattern matching → multi-dimensional analysis → constrained optimization
- **Novel in OpenEnv** — no existing finance environments in the OpenEnv catalog

---

## 📦 Task Descriptions

### Task 1 · Transaction Categorizer (`task1_categorize`) 🟢

**Objective:** Given 10 real-world bank transactions one at a time, classify each into the correct budget category.

**Categories:** `groceries`, `transport`, `entertainment`, `healthcare`, `rent`, `income`, `utilities`, `dining`, `shopping`, `savings`

**Sample Transaction:**
```
Description : NETFLIX.COM SUBSCRIPTION
Amount      : $15.99 (debit)
Date        : 2024-01-08

→ Correct answer: entertainment
```

**Reward:** +0.10 per correct category, +0.04 for semantically close, +0.00 for wrong. Max: 1.0

**Expected difficulty:** A competent LLM scores ~0.70–0.85

---

### Task 2 · Budget Overspending Detective (`task2_detective`) 🟡

**Objective:** Analyze 3 months of spending data across 8 categories. Identify and diagnose a clear February spending anomaly through 5 progressive questions.

**Data preview:**
```
Category           January    February      March
─────────────────────────────────────────────────
groceries          $420.00    $390.00    $410.00
rent             $1,400.00  $1,400.00  $1,400.00
dining_out         $185.00    $620.00    $195.00  ← SPIKE
entertainment       $90.00    $380.00     $85.00  ← SPIKE
...
TOTAL            $2,463.00  $3,455.00  $2,462.00
```

**5 Questions (0.20 each):**
1. Which month had anomalous spending?
2. Which categories caused it?
3. By how much did it exceed normal? (dollar estimate)
4. What life event likely caused this?
5. Give 3 corrective action items

**Expected difficulty:** A competent LLM scores ~0.45–0.65

---

### Task 3 · Zero-Based Budget Planner (`task3_planner`) 🔴

**Objective:** Build a monthly zero-based budget for a client over 3 iterative rounds.

**Client profile:**
- Monthly income: **$5,200**
- Fixed costs: $1,920 (rent, utilities, insurance, loan)
- **Discretionary: $3,280** to allocate across 9 categories

**9 Categories:** `groceries`, `transport`, `dining_out`, `entertainment`, `clothing`, `personal_care`, `emergency_fund`, `retirement_savings`, `other_savings`

**5 Financial Goals (must satisfy all simultaneously):**
| Goal | Requirement |
|------|------------|
| G1 — Stay in budget | Total ≤ $3,280 |
| G2 — Emergency fund | ≥ $200/month |
| G3 — Retirement | ≥ $260/month (5% of income) |
| G4 — Savings rate | ≥ 20% total ($1,040+) |
| G5 — Lifestyle control | Dining ≤ $350 AND Entertainment ≤ $250 |

**Action format:**
```
groceries: 400
transport: 200
dining_out: 280
entertainment: 180
clothing: 100
personal_care: 80
emergency_fund: 250
retirement_savings: 300
other_savings: 490
```

**Scoring:** Round 1 (max 0.25) → Round 2 (max 0.35) → Round 3 (max 0.40). Agent receives feedback and can revise.

**Expected difficulty:** A competent LLM scores ~0.40–0.60. Frontier models score ~0.75+.

---

## 🔌 Action & Observation Spaces

### Action Space

```python
class Action(BaseModel):
    message: str  # Free-form natural language response
```

The agent simply replies with text. Graders use regex, keyword matching, and structured parsing.

### Observation Space

```python
class Observation(BaseModel):
    task_id: str          # e.g. "task1_categorize"
    task_name: str        # e.g. "Transaction Categorizer"
    step: int             # Current step (0-indexed)
    max_steps: int        # Episode length
    prompt: str           # Current instruction + data
    context: str          # Accumulated history
    feedback: str         # Grader feedback from last step
    score_so_far: float   # Cumulative reward [0.0, 1.0]
    metadata: dict        # Task-specific structured data
```

---

## 🏆 Reward Function Design

**Dense rewards** — signal at every step, never wait until episode end.

| Property | Design Choice |
|----------|--------------|
| Range | [0.0, 1.0] cumulative per episode |
| Granularity | Per-step partial credit |
| Negative rewards | None — only positive signals |
| Partial credit | All 3 tasks have graduated scoring |
| Final signal | Done flag + score summary in observation |

**Why no negative rewards?** Finance tasks rarely have "catastrophically wrong" actions. An agent confidently saying "dining" when the answer is "groceries" isn't harmful — it should receive weak positive signal for being in the right domain, encouraging exploration.

---

## 🚀 Setup & Usage

### Option 1 · Docker (recommended)

```bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/personal-finance-coach
cd personal-finance-coach

docker build -t finance-coach .
docker run -p 7860:7860 finance-coach
```

API available at `http://localhost:7860`

### Option 2 · Direct Python

```bash
pip install -r requirements.txt
uvicorn server.main:app --host 0.0.0.0 --port 7860
```

### API Usage

```bash
# List tasks
curl http://localhost:7860/tasks

# Start task 1
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "task1_categorize"}'

# Submit an action
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"message": "groceries"}'

# Check state
curl http://localhost:7860/state
```

---

## 🤖 Running the Baseline Inference Script

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="sk-..."
export ENV_SERVER_URL="http://localhost:7860"

python inference.py
```

The script runs all 3 tasks sequentially and emits structured `[START]` / `[STEP]` / `[END]` logs.

### Baseline Scores (gpt-4o-mini)

| Task | Score | Notes |
|------|-------|-------|
| Transaction Categorizer | 0.70 | Synonym handling catches most mismatches |
| Overspending Detective | 0.52 | Struggles on dollar quantification |
| Zero-Based Budget Planner | 0.45 | Savings rate goal is the hardest constraint |
| **Aggregate** | **0.56** | |

---

## 📁 Project Structure

```
.
├── server/
│   ├── main.py               # FastAPI application
│   ├── models.py             # Pydantic typed models (OpenEnv spec)
│   ├── environment.py        # Session management
│   └── tasks/
│       ├── base.py           # Abstract base task
│       ├── task1_categorize.py
│       ├── task2_detective.py
│       └── task3_planner.py
├── inference.py              # Baseline inference script
├── openenv.yaml              # OpenEnv metadata
├── Dockerfile                # HF Spaces compatible
├── requirements.txt
└── README.md
```

---

## 🔬 OpenEnv Validation

```bash
pip install openenv-core
openenv validate
```

---

## 📄 License

MIT — see [LICENSE](LICENSE)
