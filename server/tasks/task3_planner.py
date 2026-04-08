"""
Task 3 — Zero-Based Budget Planner (Hard)
==========================================
The agent must build a complete zero-based monthly budget for a client profile.
The budget is refined over 3 rounds with feedback after each round.

Client Profile:
  Monthly income: $5,200
  Fixed (non-negotiable): rent $1,400 + utilities $120 + insurance $180 +
                          loan repayment $220 = $1,920 fixed
  Discretionary available: $3,280 to allocate across 9 categories

9 Discretionary Categories:
  groceries, transport, dining_out, entertainment, clothing,
  personal_care, emergency_fund, retirement_savings, other_savings

5 Financial Goals (graded independently):
  G1 — Total allocation ≤ available discretionary ($3,280)           [math check]
  G2 — emergency_fund ≥ $200/month
  G3 — retirement_savings ≥ $260/month  (5% of gross income)
  G4 — Total savings rate ≥ 20% (emergency + retirement + other ≥ $1,040)
  G5 — Lifestyle creep control: dining_out ≤ $350 AND entertainment ≤ $250

Scoring per round (three rounds total):
  Round 1 (initial): up to 0.25
  Round 2 (revision): up to 0.35
  Round 3 (final):   up to 0.40
  Total max: 1.00

Per-round score = sum of goals met / goal weights

Difficulty: HARD — requires simultaneous multi-constraint satisfaction
            plus improving under critique across 3 rounds.
"""
from __future__ import annotations
import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseTask

# ─── Client Profile ────────────────────────────────────────────────────────────

INCOME = 5_200.00
FIXED = {
    "rent": 1_400.00,
    "utilities": 120.00,
    "insurance": 180.00,
    "loan_repayment": 220.00,
}
FIXED_TOTAL = sum(FIXED.values())           # 1,920
AVAILABLE = INCOME - FIXED_TOTAL            # 3,280

CATEGORIES = [
    "groceries",
    "transport",
    "dining_out",
    "entertainment",
    "clothing",
    "personal_care",
    "emergency_fund",
    "retirement_savings",
    "other_savings",
]

# Goal thresholds
GOAL_EMERGENCY_MIN = 200.00
GOAL_RETIREMENT_MIN = 260.00   # 5% of INCOME
GOAL_SAVINGS_RATE_MIN = 1_040.00  # 20% of INCOME (emergency + retirement + other)
GOAL_DINING_MAX = 350.00
GOAL_ENTERTAINMENT_MAX = 250.00

# Round caps
ROUND_CAPS = [0.25, 0.35, 0.40]

# Weighted goals (within each round the same weights apply)
GOAL_WEIGHTS = {
    "math": 0.20,
    "emergency": 0.15,
    "retirement": 0.15,
    "savings_rate": 0.25,
    "lifestyle": 0.15,
    "balance": 0.10,   # allocates close to AVAILABLE (efficient, not wasteful)
}
# sum = 1.00 → multiply by round cap to get max round score


INTRO_PROMPT = f"""You are a certified financial planner. Your client has the following profile:

━━━ MONTHLY INCOME ━━━━━━━━━━━━━━━━
  Gross income : ${INCOME:,.2f}

━━━ FIXED EXPENSES (non-negotiable) ━
  Rent              : ${FIXED['rent']:,.2f}
  Utilities         : ${FIXED['utilities']:,.2f}
  Insurance         : ${FIXED['insurance']:,.2f}
  Loan repayment    : ${FIXED['loan_repayment']:,.2f}
  ─────────────────────────────────
  Total fixed       : ${FIXED_TOTAL:,.2f}
  Discretionary avail: ${AVAILABLE:,.2f}

━━━ FINANCIAL GOALS ━━━━━━━━━━━━━━━
  G1 · Stay within budget     : total ≤ ${AVAILABLE:,.2f}
  G2 · Emergency fund         : ≥ ${GOAL_EMERGENCY_MIN:,.2f}/month
  G3 · Retirement savings     : ≥ ${GOAL_RETIREMENT_MIN:,.2f}/month (5% of income)
  G4 · Total savings rate     : ≥ 20% of income (≥ ${GOAL_SAVINGS_RATE_MIN:,.2f}/month)
  G5 · Lifestyle control      : dining_out ≤ ${GOAL_DINING_MAX:,.2f} AND entertainment ≤ ${GOAL_ENTERTAINMENT_MAX:,.2f}

━━━ DISCRETIONARY CATEGORIES ━━━━━━
  {', '.join(CATEGORIES)}

━━━ YOUR TASK ━━━━━━━━━━━━━━━━━━━━━
Submit a budget allocation for each of the 9 discretionary categories.
Format your answer as:
  groceries: <amount>
  transport: <amount>
  dining_out: <amount>
  ... (all 9 categories)

This is Round 1 of 3. You will receive feedback and can revise your plan."""


def _goal_feedback(budget: Dict[str, float]) -> Tuple[float, str, Dict[str, bool]]:
    """Score a submitted budget dict against all goals. Returns (raw_score_0_to_1, feedback_str, goals_met)."""
    total = sum(budget.values())
    savings = (
        budget.get("emergency_fund", 0)
        + budget.get("retirement_savings", 0)
        + budget.get("other_savings", 0)
    )

    goals_met: Dict[str, bool] = {
        "math": total <= AVAILABLE + 0.01,  # 1¢ tolerance
        "emergency": budget.get("emergency_fund", 0) >= GOAL_EMERGENCY_MIN,
        "retirement": budget.get("retirement_savings", 0) >= GOAL_RETIREMENT_MIN,
        "savings_rate": savings >= GOAL_SAVINGS_RATE_MIN,
        "lifestyle": (
            budget.get("dining_out", 0) <= GOAL_DINING_MAX
            and budget.get("entertainment", 0) <= GOAL_ENTERTAINMENT_MAX
        ),
        "balance": abs(total - AVAILABLE) <= 200,   # within $200 of available
    }

    raw = sum(GOAL_WEIGHTS[g] for g, met in goals_met.items() if met)

    lines = ["Goal results:"]
    icons = {True: "✓", False: "✗"}
    lines.append(f"  {icons[goals_met['math']]} G1 Budget math   : total ${total:,.2f} (limit ${AVAILABLE:,.2f})")
    lines.append(f"  {icons[goals_met['emergency']]} G2 Emergency fund: ${budget.get('emergency_fund', 0):,.2f} (need ≥ ${GOAL_EMERGENCY_MIN:,.2f})")
    lines.append(f"  {icons[goals_met['retirement']]} G3 Retirement    : ${budget.get('retirement_savings', 0):,.2f} (need ≥ ${GOAL_RETIREMENT_MIN:,.2f})")
    lines.append(f"  {icons[goals_met['savings_rate']]} G4 Savings rate  : ${savings:,.2f} ({savings/INCOME*100:.1f}% of income, need ≥ 20%)")
    lines.append(f"  {icons[goals_met['lifestyle']]} G5 Lifestyle ctrl: dining ${budget.get('dining_out', 0):,.2f}, entertainment ${budget.get('entertainment', 0):,.2f}")

    return raw, "\n".join(lines), goals_met


class Task3PlannerEnv(BaseTask):
    TASK_ID = "task3_planner"
    NAME = "Zero-Based Budget Planner"
    DESCRIPTION = (
        "Create a zero-based monthly budget satisfying 5 financial goals "
        "across 3 iterative rounds (initial → revised → final)."
    )
    DIFFICULTY = "hard"
    MAX_STEPS = 3
    MAX_REWARD = 1.00

    def __init__(self) -> None:
        self.step_idx: int = 0
        self.score: float = 0.0
        self.history: List[Dict[str, Any]] = []
        self.last_budget: Optional[Dict[str, float]] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def reset(self) -> Dict[str, Any]:
        self.step_idx = 0
        self.score = 0.0
        self.history = []
        self.last_budget = None
        return self._build_result(feedback="", last_reward=0.0)

    def step(self, message: str) -> Dict[str, Any]:
        if self.step_idx >= self.MAX_STEPS:
            return self._build_result(feedback="Episode already finished.", last_reward=0.0)

        budget = self._parse_budget(message)
        raw_score, goal_fb, goals_met = _goal_feedback(budget)

        # Scale to round cap
        round_cap = ROUND_CAPS[self.step_idx]
        round_score = round(raw_score * round_cap, 4)
        self.score = round(self.score + round_score, 4)
        self.last_budget = budget

        goals_count = sum(goals_met.values())
        total_allocated = sum(budget.values())

        feedback = (
            f"── Round {self.step_idx + 1} Results ──────────────────────\n"
            f"{goal_fb}\n"
            f"  Total allocated : ${total_allocated:,.2f} of ${AVAILABLE:,.2f} available\n"
            f"  Goals met       : {goals_count}/{len(goals_met)}\n"
            f"  Round score     : +{round_score:.3f} (max {round_cap:.2f})\n"
            f"  Cumulative score: {self.score:.3f}"
        )

        self.history.append(
            {
                "round": self.step_idx + 1,
                "budget": dict(budget),
                "total": total_allocated,
                "goals_met": dict(goals_met),
                "goals_count": goals_count,
                "round_score": round_score,
            }
        )
        self.step_idx += 1

        return self._build_result(feedback=feedback, last_reward=round_score)

    def get_state(self) -> Dict[str, Any]:
        return {
            "task_id": self.TASK_ID,
            "step": self.step_idx,
            "score": self.score,
            "history": self.history,
            "done": self.step_idx >= self.MAX_STEPS,
            "last_budget": self.last_budget,
        }

    # ── Budget Parser ──────────────────────────────────────────────────────────

    def _parse_budget(self, text: str) -> Dict[str, float]:
        """Extract category amounts from free-form text. Robust to many formats."""
        budget: Dict[str, float] = {cat: 0.0 for cat in CATEGORIES}

        for cat in CATEGORIES:
            # Match: "category: $xxx.xx" or "category $xxx" or "category=xxx"
            patterns = [
                rf"{re.escape(cat)}\s*[:=]\s*\$?([\d,]+(?:\.\d+)?)",
                rf"{re.escape(cat.replace('_', ' '))}\s*[:=]\s*\$?([\d,]+(?:\.\d+)?)",
                rf"{re.escape(cat.replace('_', '-'))}\s*[:=]\s*\$?([\d,]+(?:\.\d+)?)",
            ]
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    try:
                        budget[cat] = float(m.group(1).replace(",", ""))
                    except ValueError:
                        pass
                    break

        return budget

    # ── Layout ─────────────────────────────────────────────────────────────────

    def _build_result(self, *, feedback: str, last_reward: float) -> Dict[str, Any]:
        done = self.step_idx >= self.MAX_STEPS

        if done:
            final_goals = sum(self.history[-1]["goals_met"].values()) if self.history else 0
            prompt = (
                f"All 3 rounds complete.\n\n"
                f"Final Score: {self.score:.3f} / 1.000\n"
                f"Goals met in final round: {final_goals}/6\n\n"
                "Round-by-round summary:\n" +
                "\n".join(
                    f"  Round {h['round']}: {h['goals_count']}/6 goals, +{h['round_score']:.3f} pts, "
                    f"allocated ${h['total']:,.2f}"
                    for h in self.history
                )
            )
        elif self.step_idx == 0:
            prompt = INTRO_PROMPT
        else:
            round_num = self.step_idx + 1
            last = self.history[-1]
            missed = [g for g, met in last["goals_met"].items() if not met]
            prompt = (
                f"── Round {round_num} of 3 ─────────────────────────────\n\n"
                f"You are revising your budget. Previous allocation totaled ${last['total']:,.2f}.\n"
                f"Goals still unmet: {', '.join(missed) if missed else 'ALL GOALS MET — optimize further!'}\n\n"
                "Please submit your revised budget using the same format:\n" +
                "\n".join(f"  {cat}: <amount>" for cat in CATEGORIES) +
                f"\n\n[Round {round_num} of {self.MAX_STEPS}]"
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
            metadata={
                "income": INCOME,
                "fixed_total": FIXED_TOTAL,
                "available": AVAILABLE,
                "categories": CATEGORIES,
                "goals": {
                    "emergency_min": GOAL_EMERGENCY_MIN,
                    "retirement_min": GOAL_RETIREMENT_MIN,
                    "savings_rate_min": GOAL_SAVINGS_RATE_MIN,
                    "dining_max": GOAL_DINING_MAX,
                    "entertainment_max": GOAL_ENTERTAINMENT_MAX,
                },
            },
        )

    def _build_context(self) -> str:
        if not self.history:
            return "No rounds submitted yet."
        lines = ["Budget history:"]
        for h in self.history:
            lines.append(
                f"  Round {h['round']}: score +{h['round_score']:.3f}, "
                f"goals {h['goals_count']}/6, total ${h['total']:,.2f}"
            )
        return "\n".join(lines)
