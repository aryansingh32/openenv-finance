"""
Personal Finance Coach — OpenEnv Server
========================================
FastAPI application implementing the OpenEnv spec:
  POST /reset   → ResetResult
  POST /step    → StepResult
  GET  /state   → StateResult
  GET  /tasks   → list[TaskInfo]
  GET  /health  → {"status": "ok"}
"""
from __future__ import annotations

from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .models import (
    Action, Observation, ResetResult, StateResult, StepResult, TaskInfo,
)
from .environment import EnvironmentManager

# ─── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Personal Finance Coach — OpenEnv",
    description=(
        "An OpenEnv-compliant environment where AI agents develop personal "
        "finance skills: transaction categorization, anomaly detection, and "
        "zero-based budget planning."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One global session manager (stateful, single-user)
_manager = EnvironmentManager()


# ─── Request Bodies ────────────────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_id: str = "task1_categorize"


class StepRequest(BaseModel):
    message: str


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict:
    """Health-check endpoint — always returns 200."""
    return {"status": "ok", "env": "personal-finance-coach", "version": "1.0.0"}


@app.get("/tasks", response_model=list[TaskInfo])
async def list_tasks() -> list[TaskInfo]:
    """List all available tasks with metadata."""
    return [TaskInfo(**t) for t in EnvironmentManager.list_tasks()]


@app.post("/reset", response_model=ResetResult)
async def reset(body: ResetRequest) -> ResetResult:
    """
    Reset the environment for a given task and return the initial observation.
    This starts a new episode and discards any previous session.
    """
    try:
        result = _manager.reset(body.task_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return ResetResult(
        observation=Observation(**result["observation"]),
        done=result["done"],
        info=result.get("info", {}),
    )


@app.post("/step", response_model=StepResult)
async def step(body: StepRequest) -> StepResult:
    """
    Advance the environment by one step with the agent's action.
    Returns the next observation, reward, and done flag.
    """
    try:
        result = _manager.step(body.message)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return StepResult(
        observation=Observation(**result["observation"]),
        reward=result["reward"],
        done=result["done"],
        info=result.get("info", {}),
    )


@app.get("/state", response_model=StateResult)
async def state() -> StateResult:
    """Return the current environment state without advancing it."""
    raw = _manager.get_state()
    return StateResult(
        task_id=raw.get("task_id"),
        step=raw.get("step", 0),
        score=raw.get("score", 0.0),
        done=raw.get("done", False),
        history=raw.get("history", []),
        session_active=raw.get("session_active", False),
    )


# ─── Root ──────────────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict:
    return {
        "name": "Personal Finance Coach",
        "description": "OpenEnv environment for personal finance AI agents",
        "version": "1.0.0",
        "tasks": [t["task_id"] for t in EnvironmentManager.list_tasks()],
        "endpoints": {
            "reset": "POST /reset",
            "step": "POST /step",
            "state": "GET /state",
            "tasks": "GET /tasks",
            "health": "GET /health",
            "docs": "GET /docs",
        },
    }
