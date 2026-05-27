"""AppWorld PrePing factory registration."""

from __future__ import annotations

from functools import partial
from typing import Any

from preping.appworld.prompts import (
    APPWORLD_GROUNDED_ENVIRONMENT_SUMMARY_PROMPT,
    APPWORLD_TASK_GENERATION_PROMPT,
    APPWORLD_VALIDATION_PROMPT,
)
from preping.appworld.task_generation import (
    build_appworld_prompt_context,
)
from preping.core.method import PrePingManager, register_preping_factory


@register_preping_factory("appworld")
def create_appworld_preping(*, config: Any) -> PrePingManager:
    """Create an AppWorld-configured PrePing manager from experiment config."""
    tm_config = config.task_manager_config
    return PrePingManager(
        model_name=tm_config.model_name,
        temperature=tm_config.temperature,
        validator_temperature=tm_config.validator_temperature,
        use_thinking=tm_config.use_thinking,
        verbose=config.verbose,
        use_validator=tm_config.use_validator,
        min_feasibility_score=tm_config.validator_min_feasibility_score,
        min_task_completion_score=tm_config.validator_min_task_completion_score,
        task_generation_prompt=APPWORLD_TASK_GENERATION_PROMPT,
        grounded_environment_summary_prompt=APPWORLD_GROUNDED_ENVIRONMENT_SUMMARY_PROMPT,
        validation_prompt=APPWORLD_VALIDATION_PROMPT,
        prompt_context_provider=partial(
            build_appworld_prompt_context,
            api_docs_dir=getattr(tm_config, "api_docs_dir", None),
        ),
    )


create_appworld_task_manager = create_appworld_preping
