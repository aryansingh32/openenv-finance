"""
Task 1 — Transaction Categorizer (Easy)
========================================
The agent receives 10 real-world bank transactions one at a time and must
classify each into the correct budget category.

Reward:   0.10 per correct category (max 1.0)
Partial:  0.04 for a semantically close category
Penalty:  0.00 for incorrect (no negative reward)

Difficulty: EASY — categories are fairly obvious from transaction descriptions.
"""
from __future__ import annotations
from typing import Any, Dict, List

from .base import BaseTask

# ─── Ground-Truth Transaction Data ────────────────────────────────────────────

TRANSACTIONS: List[Dict[str, Any]] = [
    {
        "id": 1,
        "description": "WALMART SUPERCENTER #4521",
        "amount": -87.43,
        "date": "2024-01-03",
        "category": "groceries",
    },
    {
        "id": 2,
        "description": "SHELL OIL 57442892300",
        "amount": -52.10,
        "date": "2024-01-05",
        "category": "transport",
    },
    {
        "id": 3,
        "description": "NETFLIX.COM SUBSCRIPTION",
        "amount": -15.99,
        "date": "2024-01-08",
        "category": "entertainment",
    },
    {
        "id": 4,
        "description": "DR EMILY CHEN MD — COPAY",
        "amount": -150.00,
        "date": "2024-01-10",
        "category": "healthcare",
    },
    {
        "id": 5,
        "description": "RIVERSIDE APARTMENTS LLC — RENT",
        "amount": -1200.00,
        "date": "2024-01-01",
        "category": "rent",
    },
    {
        "id": 6,
        "description": "DIRECT DEPOSIT — ACME CORPORATION",
        "amount": 3500.00,
        "date": "2024-01-15",
        "category": "income",
    },
    {
        "id": 7,
        "description": "CITY ELECTRIC UTILITY",
        "amount": -89.45,
        "date": "2024-01-12",
        "category": "utilities",
    },
    {
        "id": 8,
        "description": "MCDONALD'S #8821",
        "amount": -12.50,
        "date": "2024-01-14",
        "category": "dining",
    },
    {
        "id": 9,
        "description": "AMAZON.COM*MT3XZ8LP4",
        "amount": -67.80,
        "date": "2024-01-18",
        "category": "shopping",
    },
    {
        "id": 10,
        "description": "TRANSFER TO SAVINGS ACCOUNT",
        "amount": -500.00,
        "date": "2024-01-20",
        "category": "savings",
    },
]

VALID_CATEGORIES = [
    "groceries", "transport", "entertainment", "healthcare",
    "rent", "income", "utilities", "dining", "shopping", "savings",
]

# Synonyms map many natural phrasings to canonical category names
SYNONYMS: Dict[str, str] = {
    "grocery": "groceries", "food": "groceries", "supermarket": "groceries",
    "market": "groceries", "kroger": "groceries", "costco": "groceries",
    "gas": "transport", "fuel": "transport", "transportation": "transport",
    "travel": "transport", "uber": "transport", "lyft": "transport",
    "transit": "transport", "parking": "transport",
    "streaming": "entertainment", "movies": "entertainment", "movie": "entertainment",
    "subscription": "entertainment", "music": "entertainment", "games": "entertainment",
    "doctor": "healthcare", "medical": "healthcare", "health": "healthcare",
    "pharmacy": "healthcare", "dental": "healthcare", "clinic": "healthcare",
    "housing": "rent", "apartment": "rent", "lease": "rent", "mortgage": "rent",
    "salary": "income", "paycheck": "income", "deposit": "income",
    "payroll": "income", "wage": "income", "earnings": "income",
    "electricity": "utilities", "electric": "utilities", "water": "utilities",
    "internet": "utilities", "phone": "utilities", "gas bill": "utilities",
    "restaurant": "dining", "eating out": "dining", "takeout": "dining",
    "delivery": "dining", "cafe": "dining", "coffee": "dining",
    "fast food": "dining",
    "online shopping": "shopping", "retail": "shopping", "clothing": "shopping",
    "amazon": "shopping", "ebay": "shopping",
    "saving": "savings", "investment": "savings", "transfer": "savings",
    "401k": "savings",
}

# "Close but not right" pairs — partial credit
CLOSE_PAIRS = [
    ("groceries", "dining"),
    ("shopping", "entertainment"),
    ("utilities", "rent"),
    ("savings", "income"),
]


class Task1CategorizeEnv(BaseTask):
    TASK_ID = "task1_categorize"
    NAME = "Transaction Categorizer"
    DESCRIPTION = (
        "Classify 10 real-world bank transactions into budget categories. "
        "One transaction is shown per step. Reply with ONLY the category name."
    )
    DIFFICULTY = "easy"
    MAX_STEPS = 10
    MAX_REWARD = 1.0

    def __init__(self) -> None:
        self.step_idx: int = 0
        self.score: float = 0.0
        self.history: List[Dict[str, Any]] = []

    # ── Public API ─────────────────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        self.step_idx = 0
        self.score = 0.0
        self.history = []
        return self._build_result(feedback="", last_reward=0.0)

    def step(self, message: str) -> Dict[str, Any]:
        if self.step_idx >= len(TRANSACTIONS):
            return self._build_result(feedback="Episode already finished.", last_reward=0.0)

        t = TRANSACTIONS[self.step_idx]
        predicted = self._normalize(message)
        correct = t["category"]

        reward, verdict, label = self._grade(predicted, correct)
        self.score = round(self.score + reward, 4)

        self.history.append(
            {
                "step": self.step_idx + 1,
                "description": t["description"],
                "amount": t["amount"],
                "predicted": predicted,
                "correct": correct,
                "reward": reward,
                "verdict": label,
            }
        )
        self.step_idx += 1

        feedback = (
            f"{label} '{t['description'][:35]}…'\n"
            f"  Your answer : {predicted}\n"
            f"  Correct     : {correct}\n"
            f"  Reward      : +{reward:.2f}"
        )
        return self._build_result(feedback=feedback, last_reward=reward)

    def get_state(self) -> Dict[str, Any]:
        return {
            "task_id": self.TASK_ID,
            "step": self.step_idx,
            "score": self.score,
            "history": self.history,
            "done": self.step_idx >= len(TRANSACTIONS),
        }

    # ── Internal Helpers ───────────────────────────────────────────────────────

    def _normalize(self, raw: str) -> str:
        text = raw.strip().lower()
        # Direct match first
        for cat in VALID_CATEGORIES:
            if cat == text:
                return cat
        # Synonym match
        for syn, canonical in SYNONYMS.items():
            if syn in text:
                return canonical
        # Partial match in valid categories
        for cat in VALID_CATEGORIES:
            if cat in text:
                return cat
        return text  # return as-is if unknown

    def _grade(self, predicted: str, correct: str):
        if predicted == correct:
            return 0.10, "CORRECT", "✓"
        for a, b in CLOSE_PAIRS:
            if (predicted == a and correct == b) or (predicted == b and correct == a):
                return 0.04, "CLOSE", "≈"
        return 0.00, "WRONG", "✗"

    def _build_result(self, *, feedback: str, last_reward: float) -> Dict[str, Any]:
        done = self.step_idx >= len(TRANSACTIONS)

        if done:
            prompt = (
                f"All 10 transactions categorized.\n\n"
                f"Final Score: {self.score:.2f} / 1.00\n"
                f"Correct: {sum(1 for h in self.history if h['verdict'] == 'CORRECT')} / 10"
            )
        else:
            t = TRANSACTIONS[self.step_idx]
            direction = "credit (+)" if t["amount"] > 0 else "debit (−)"
            prompt = (
                f"── Transaction {self.step_idx + 1} of {len(TRANSACTIONS)} ──\n"
                f"  Description : {t['description']}\n"
                f"  Amount      : ${abs(t['amount']):.2f} {direction}\n"
                f"  Date        : {t['date']}\n\n"
                f"Valid categories: {', '.join(VALID_CATEGORIES)}\n\n"
                f"Reply with ONLY the category name (e.g. 'groceries')."
            )

        context = self._build_context()

        return self._step_result(
            step=self.step_idx,
            prompt=prompt,
            context=context,
            feedback=feedback,
            score_so_far=self.score,
            reward=last_reward,
            done=done,
            info={
                "correct_count": sum(1 for h in self.history if h["verdict"] == "CORRECT"),
                "total_transactions": len(TRANSACTIONS),
            },
        )

    def _build_context(self) -> str:
        if not self.history:
            return "No transactions categorized yet."
        lines = ["Previous results:"]
        for h in self.history:
            desc = h["description"][:30]
            lines.append(
                f"  {h['verdict']:1s} #{h['step']:02d} {desc:<32} → {h['correct']}"
            )
        return "\n".join(lines)
