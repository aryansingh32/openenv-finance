"""
Typed Pydantic models for the Personal Finance Coach OpenEnv environment.
Implements the full OpenEnv spec: Observation, Action, Reward, StepResult.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# Core OpenEnv Types
# ─────────────────────────────────────────────

class Observation(BaseModel):
    """What the agent sees at each step."""
    task_id: str = Field(description="Unique task identifier")
    task_name: str = Field(description="Human-readable task name")
    step: int = Field(description="Current step number (0-indexed)")
    max_steps: int = Field(description="Maximum steps allowed in this episode")
    prompt: str = Field(description="The current instruction / data shown to the agent")
    context: str = Field(default="", description="Accumulated history / prior results")
    feedback: str = Field(default="", description="Grader feedback from the previous step")
    score_so_far: float = Field(default=0.0, description="Cumulative reward earned so far")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Extra task-specific data")


class Action(BaseModel):
    """What the agent does at each step — a free-form text response."""
    message: str = Field(description="Agent's natural-language response to the current prompt")


class Reward(BaseModel):
    """Structured reward breakdown after each step."""
    value: float = Field(description="Reward for this step (0.0 – 1.0 per-step)")
    breakdown: Dict[str, float] = Field(
        default_factory=dict,
        description="Per-criterion score breakdown",
    )
    message: str = Field(default="", description="Human-readable explanation of the reward")


class StepResult(BaseModel):
    """Full result returned by step()."""
    observation: Observation
    reward: float
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)


class ResetResult(BaseModel):
    """Result returned by reset()."""
    observation: Observation
    done: bool = False
    info: Dict[str, Any] = Field(default_factory=dict)


class StateResult(BaseModel):
    """Result returned by state()."""
    task_id: Optional[str]
    step: int
    score: float
    done: bool
    history: List[Dict[str, Any]] = Field(default_factory=list)
    session_active: bool


class TaskInfo(BaseModel):
    """Metadata about a single task."""
    task_id: str
    name: str
    description: str
    difficulty: str
    max_steps: int
    max_reward: float
    reward_per_step: str = ""
