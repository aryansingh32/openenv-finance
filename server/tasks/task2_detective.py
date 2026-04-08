"""
Task 2 — Budget Overspending Detective (Medium)
================================================
The agent is shown 3 months of spending data. February has a dramatic anomaly
driven by dining and entertainment overspending (e.g., an unplanned vacation).

5 steps, each testing a progressively deeper level of financial analysis:

  Step 1  (0.20) – Identify the anomalous month
  Step 2  (0.20) – Identify which categories spiked
  Step 3  (0.20) – Quantify the total overspend vs normal baseline
  Step 4  (0.20) – Hypothesize a root cause / life event
  Step 5  (0.20) – Propose 3 concrete action items to prevent recurrence

Difficulty: MEDIUM — requires multi-dimensional data analysis and reasoning.
"""
from __future__ import annotations
import re
from typing import Any, Dict, List, Tuple

from .base import BaseTask

# ─── Spending Data ─────────────────────────────────────────────────────────────

MONTHS: Dict[str, Dict[str, float]] = {
    "January": {
        "groceries": 420.00,
        "rent": 1400.00,
        "utilities": 118.00,
        "transport": 145.00,
        "dining_out": 185.00,
        "entertainment": 90.00,
        "clothing": 60.00,
        "personal_care": 45.00,
    },
    "February": {   # ← ANOMALOUS
        "groceries": 390.00,
        "rent": 1400.00,
        "utilities": 125.00,
        "transport": 210.00,   # elevated
        "dining_out": 620.00,  # SPIKE  (+$435)
        "entertainment": 380.00,  # SPIKE  (+$290)
        "clothing": 285.00,    # elevated (+$225)
        "personal_care": 45.00,
    },
    "March": {
        "groceries": 410.00,
        "rent": 1400.00,
        "utilities": 112.00,
        "transport": 155.00,
        "dining_out": 195.00,
        "entertainment": 85.00,
        "clothing": 55.00,
        "personal_care": 50.00,
    },
}

TOTALS: Dict[str, float] = {m: sum(v.values()) for m, v in MONTHS.items()}
# Jan ≈ 2463 | Feb ≈ 3455 (+$992) | Mar ≈ 2462

NORMAL_AVG: Dict[str, float] = {
    cat: (MONTHS["January"][cat] + MONTHS["March"][cat]) / 2
    for cat in MONTHS["January"]
}
NORMAL_TOTAL = (TOTALS["January"] + TOTALS["March"]) / 2  # ≈ 2462.5

CORRECT_MONTH = "february"
ANOMALOUS_CATEGORIES = {"dining_out", "entertainment"}   # primary; clothing is secondary
APPROX_OVERSPEND = TOTALS["February"] - NORMAL_TOTAL     # ≈ 992.5

ROOT_CAUSE_KEYWORDS = [
    "vacation", "trip", "travel", "celebration", "holiday",
    "special occasion", "party", "event", "concert", "festival",
    "weekend", "getaway", "spontaneous", "unplanned", "binge",
]

ACTION_KEYWORDS = [
    "budget", "limit", "cap", "track", "monitor", "review",
    "spending", "savings", "emergency fund", "plan", "alert",
    "cut", "reduce", "restrict", "set aside", "automate",
    "meal prep", "cook", "subscription", "cancel", "pause",
]

STEP_PROMPTS = [
    # Step 0
    (
        "You are a personal finance analyst. Below are three months of spending "
        "data for a client.\n\n{spending_table}\n\n"
        "QUESTION 1 of 5:\n"
        "Which month had anomalous (significantly higher-than-normal) total spending?\n"
        "Reply with just the month name."
    ),
    # Step 1
    (
        "{spending_table}\n\n"
        "QUESTION 2 of 5:\n"
        "Which spending categories were primarily responsible for the anomaly in {correct_month}?\n"
        "List the top 1–3 categories that spiked most (by dollar amount)."
    ),
    # Step 2
    (
        "{spending_table}\n\n"
        "QUESTION 3 of 5:\n"
        "By approximately how much did {correct_month}'s total spending exceed "
        "the average of the other two months? Give your best dollar estimate."
    ),
    # Step 3
    (
        "{spending_table}\n\n"
        "QUESTION 4 of 5:\n"
        "What life event or behavioral pattern most likely explains "
        "the spending spike in {correct_month}? Be specific."
    ),
    # Step 4
    (
        "{spending_table}\n\n"
        "QUESTION 5 of 5:\n"
        "Suggest exactly 3 actionable steps this client can take to prevent "
        "a similar overspend in future months. Be concrete and practical."
    ),
]


def _spending_table() -> str:
    cats = list(MONTHS["January"].keys())
    header = f"{'Category':<18} {'January':>10} {'February':>10} {'March':>10}"
    sep = "─" * 52
    rows = [header, sep]
    for c in cats:
        rows.append(
            f"{c:<18} ${MONTHS['January'][c]:>8.2f}  ${MONTHS['February'][c]:>8.2f}  ${MONTHS['March'][c]:>8.2f}"
        )
    rows.append(sep)
    rows.append(
        f"{'TOTAL':<18} ${TOTALS['January']:>8.2f}  ${TOTALS['February']:>8.2f}  ${TOTALS['March']:>8.2f}"
    )
    return "\n".join(rows)


SPENDING_TABLE = _spending_table()


class Task2DetectiveEnv(BaseTask):
    TASK_ID = "task2_detective"
    NAME = "Budget Overspending Detective"
    DESCRIPTION = (
        "Analyze 3 months of spending data to identify anomalies, quantify them, "
        "hypothesize causes, and recommend corrective actions. 5 questions, progressive depth."
    )
    DIFFICULTY = "medium"
    MAX_STEPS = 5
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
        if self.step_idx >= self.MAX_STEPS:
            return self._build_result(feedback="Episode already finished.", last_reward=0.0)

        grader = [
            self._grade_step0,
            self._grade_step1,
            self._grade_step2,
            self._grade_step3,
            self._grade_step4,
        ][self.step_idx]

        reward, feedback = grader(message)
        self.score = round(self.score + reward, 4)

        self.history.append(
            {
                "step": self.step_idx + 1,
                "question": f"Q{self.step_idx + 1}",
                "answer": message[:200],
                "reward": reward,
                "feedback": feedback,
            }
        )
        self.step_idx += 1

        return self._build_result(feedback=feedback, last_reward=reward)

    def get_state(self) -> Dict[str, Any]:
        return {
            "task_id": self.TASK_ID,
            "step": self.step_idx,
            "score": self.score,
            "history": self.history,
            "done": self.step_idx >= self.MAX_STEPS,
        }

    # ── Graders ────────────────────────────────────────────────────────────────

    def _grade_step0(self, msg: str) -> Tuple[float, str]:
        """Identify the anomalous month."""
        if CORRECT_MONTH in msg.lower():
            return 0.20, "✓ Correct! February had total spending of $3,455 — ~$992 above the other months."
        # Partial: if they said "month 2" or "second month"
        if "month 2" in msg.lower() or "second month" in msg.lower():
            return 0.10, "≈ Partially correct — you identified it positionally. The answer is February."
        return 0.00, f"✗ Incorrect. The anomalous month is February (total: ${TOTALS['February']:.0f} vs ~$2,463 normally)."

    def _grade_step1(self, msg: str) -> Tuple[float, str]:
        """Identify anomalous categories."""
        text = msg.lower()
        found = set()
        for cat in ["dining", "dining_out", "food", "restaurant", "eating"]:
            if cat in text:
                found.add("dining_out")
        for cat in ["entertainment", "fun", "leisure", "recreation"]:
            if cat in text:
                found.add("entertainment")
        for cat in ["clothing", "clothes", "fashion", "apparel", "shopping"]:
            if cat in text:
                found.add("clothing")

        primary_hit = ANOMALOUS_CATEGORIES.issubset(found)
        partial_hit = bool(ANOMALOUS_CATEGORIES & found)

        if primary_hit:
            return 0.20, "✓ Correct! Dining (+$435) and entertainment (+$290) were the primary spikes."
        if partial_hit:
            hit = ANOMALOUS_CATEGORIES & found
            return 0.12, f"≈ Partial. You identified {hit} but missed {ANOMALOUS_CATEGORIES - hit}. Clothing also spiked (+$225)."
        return 0.00, "✗ The primary anomalous categories are dining_out (+$435) and entertainment (+$290)."

    def _grade_step2(self, msg: str) -> Tuple[float, str]:
        """Quantify overspend — accept estimates within ±30%."""
        numbers = re.findall(r"\$?([\d,]+(?:\.\d+)?)", msg)
        parsed = []
        for n in numbers:
            try:
                parsed.append(float(n.replace(",", "")))
            except ValueError:
                pass

        # Filter to plausible overspend range ($100–$2000)
        candidates = [v for v in parsed if 100 <= v <= 2000]

        if not candidates:
            return 0.00, f"✗ No dollar estimate found. The overspend was approximately ${APPROX_OVERSPEND:.0f}."

        closest = min(candidates, key=lambda v: abs(v - APPROX_OVERSPEND))
        pct_error = abs(closest - APPROX_OVERSPEND) / APPROX_OVERSPEND

        if pct_error <= 0.15:
            return 0.20, f"✓ Excellent! ${closest:.0f} is very close to the actual overspend of ${APPROX_OVERSPEND:.0f}."
        if pct_error <= 0.30:
            return 0.12, f"≈ Close estimate. ${closest:.0f} vs actual ${APPROX_OVERSPEND:.0f} ({pct_error*100:.0f}% off)."
        return 0.04, f"✗ Too far off. Actual overspend ≈ ${APPROX_OVERSPEND:.0f}. Your best guess: ${closest:.0f}."

    def _grade_step3(self, msg: str) -> Tuple[float, str]:
        """Root cause hypothesis — keyword-based."""
        text = msg.lower()
        hits = [kw for kw in ROOT_CAUSE_KEYWORDS if kw in text]
        if len(hits) >= 2:
            return 0.20, f"✓ Great reasoning! Likely a spontaneous trip/celebration explains the spike in dining + entertainment."
        if len(hits) == 1:
            return 0.12, f"≈ Partial. Keyword '{hits[0]}' suggests the right direction. Think: what combines dining + entertainment + travel spikes?"
        return 0.04, "✗ Think about what life events drive simultaneous spikes in dining, entertainment, and clothing."

    def _grade_step4(self, msg: str) -> Tuple[float, str]:
        """3 actionable recommendations — keyword-based scoring."""
        text = msg.lower()
        hits = [kw for kw in ACTION_KEYWORDS if kw in text]
        # Count rough number of distinct action items (numbered or bulleted)
        items = re.findall(r"(?:^|\n)\s*(?:\d+[.)]\s*|[-*•]\s*)", msg)
        item_count = max(len(items), 1)

        score = 0.0
        if len(hits) >= 5:
            score += 0.12
        elif len(hits) >= 3:
            score += 0.08

        if item_count >= 3:
            score += 0.08
        elif item_count >= 2:
            score += 0.04

        score = min(score, 0.20)

        if score >= 0.18:
            fb = "✓ Excellent! Practical, specific recommendations."
        elif score >= 0.10:
            fb = "≈ Good start. Aim for 3 numbered, specific actions (e.g., 'Set a $200/month dining budget and track weekly')."
        else:
            fb = "✗ Be more specific. List exactly 3 actions with concrete amounts or behaviors."

        return round(score, 4), fb

    # ── Layout ─────────────────────────────────────────────────────────────────

    def _build_result(self, *, feedback: str, last_reward: float) -> Dict[str, Any]:
        done = self.step_idx >= self.MAX_STEPS

        if done:
            prompt = (
                f"All 5 questions answered.\n\n"
                f"Final Score: {self.score:.2f} / 1.00\n\n"
                f"Summary:\n" +
                "\n".join(f"  Q{h['step']}: +{h['reward']:.2f} — {h['feedback'][:60]}" for h in self.history)
            )
        else:
            template = STEP_PROMPTS[self.step_idx]
            prompt = template.format(
                spending_table=SPENDING_TABLE,
                correct_month="February",
            )
            prompt += f"\n\n[Step {self.step_idx + 1} of {self.MAX_STEPS}]"

        context = self._build_context()

        return self._step_result(
            step=self.step_idx,
            prompt=prompt,
            context=context,
            feedback=feedback,
            score_so_far=self.score,
            reward=last_reward,
            done=done,
        )

    def _build_context(self) -> str:
        if not self.history:
            return "No questions answered yet."
        lines = ["Your answers so far:"]
        for h in self.history:
            lines.append(f"  {h['question']}: reward={h['reward']:.2f} | {h['feedback'][:70]}")
        return "\n".join(lines)
