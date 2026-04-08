"""Abstract base class for all tasks in the Personal Finance Coach environment."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseTask(ABC):
    TASK_ID: str = ""
    NAME: str = ""
    DESCRIPTION: str = ""
    DIFFICULTY: str = "easy"
    MAX_STEPS: int = 10
    MAX_REWARD: float = 1.0

    @abstractmethod
    def reset(self) -> Dict[str, Any]:
        """Reset task to initial state. Returns a StepResult-like dict."""

    @abstractmethod
    def step(self, message: str) -> Dict[str, Any]:
        """Process agent action. Returns a StepResult-like dict."""

    @abstractmethod
    def get_state(self) -> Dict[str, Any]:
        """Return raw internal state."""

    def _step_result(
        self,
        *,
        step: int,
        prompt: str,
        context: str = "",
        feedback: str = "",
        score_so_far: float = 0.0,
        reward: float = 0.0,
        done: bool = False,
        metadata: Dict[str, Any] | None = None,
        info: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        return {
            "observation": {
                "task_id": self.TASK_ID,
                "task_name": self.NAME,
                "step": step,
                "max_steps": self.MAX_STEPS,
                "prompt": prompt,
                "context": context,
                "feedback": feedback,
                "score_so_far": round(score_so_far, 4),
                "metadata": metadata or {},
            },
            "reward": round(reward, 4),
            "done": done,
            "info": info or {},
        }
