"""Shared PrePing experiment configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TaskManagerConfig:
    """Shared task generation / validation configuration for PrePing."""

    model_name: str = "openrouter/deepseek/deepseek-v3.2"
    temperature: float = 1.0
    validator_temperature: float = 0.7
    use_thinking: bool = False

    use_environment_info: bool = True
    env_info_max_entities_per_type: Optional[int] = 3
    grounded_env_max_summaries: int = 10
    use_validator: bool = True
    use_practice_history: bool = True
    validator_min_feasibility_score: int = 5
    validator_min_task_completion_score: int = 4
    execution_workers: int = 1
    runs_per_task: int = 1
