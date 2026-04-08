from .task1_categorize import Task1CategorizeEnv
from .task2_detective import Task2DetectiveEnv
from .task3_planner import Task3PlannerEnv

TASK_REGISTRY = {
    "task1_categorize": Task1CategorizeEnv,
    "task2_detective": Task2DetectiveEnv,
    "task3_planner": Task3PlannerEnv,
}

__all__ = ["Task1CategorizeEnv", "Task2DetectiveEnv", "Task3PlannerEnv", "TASK_REGISTRY"]
