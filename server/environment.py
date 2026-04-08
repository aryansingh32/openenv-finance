"""
Environment session manager.
Handles active task lifecycle: creation, step dispatch, state query.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from .tasks import TASK_REGISTRY
from .tasks.base import BaseTask


class EnvironmentSession:
    """Wraps one active task instance with session metadata."""

    def __init__(self, task_id: str, task: BaseTask) -> None:
        self.session_id: str = str(uuid.uuid4())
        self.task_id: str = task_id
        self.task: BaseTask = task

    def reset(self) -> Dict[str, Any]:
        return self.task.reset()

    def step(self, message: str) -> Dict[str, Any]:
        return self.task.step(message)

    def get_state(self) -> Dict[str, Any]:
        inner = self.task.get_state()
        return {
            "session_id": self.session_id,
            "session_active": True,
            **inner,
        }


class EnvironmentManager:
    """Single-session manager (one active episode at a time)."""

    def __init__(self) -> None:
        self._session: Optional[EnvironmentSession] = None

    # ── Public ─────────────────────────────────────────────────────────────────

    def reset(self, task_id: str) -> Dict[str, Any]:
        if task_id not in TASK_REGISTRY:
            raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(TASK_REGISTRY)}")

        task_cls = TASK_REGISTRY[task_id]
        task_instance = task_cls()
        self._session = EnvironmentSession(task_id, task_instance)
        return self._session.reset()

    def step(self, message: str) -> Dict[str, Any]:
        if self._session is None:
            raise RuntimeError("No active session. Call /reset first.")
        return self._session.step(message)

    def get_state(self) -> Dict[str, Any]:
        if self._session is None:
            return {
                "session_id": None,
                "task_id": None,
                "step": 0,
                "score": 0.0,
                "done": False,
                "history": [],
                "session_active": False,
            }
        return self._session.get_state()

    @property
    def active_task_id(self) -> Optional[str]:
        return self._session.task_id if self._session else None

    @staticmethod
    def list_tasks() -> list[Dict[str, Any]]:
        tasks = []
        for task_id, cls in TASK_REGISTRY.items():
            tasks.append(
                {
                    "task_id": task_id,
                    "name": cls.NAME,
                    "description": cls.DESCRIPTION,
                    "difficulty": cls.DIFFICULTY,
                    "max_steps": cls.MAX_STEPS,
                    "max_reward": cls.MAX_REWARD,
                }
            )
        return tasks
