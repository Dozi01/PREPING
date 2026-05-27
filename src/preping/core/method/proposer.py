"""
PrePing Proposer

Builds grounded environment summaries from execution trajectories using LLM,
then generates new grounded tasks based on that information.
"""

from __future__ import annotations

import copy
import json
import logging
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional

from preping.llm import LLMManager

from .grounded_environment import PrePingEnvironmentInfo, PrePingGroundedEnvironmentSummaries


logger = logging.getLogger(__name__)


class PrePingProposer:
    """
    Summarizes grounded environment observations from trajectories and generates tasks.

    Uses LLMs for grounded environment summaries and task generation.
    """

    def __init__(
        self,
        model_name: str = "openrouter/deepseek/deepseek-v3.2",
        temperature: float = 0.7,
        max_tokens: int = 3000,
        use_thinking: bool = False,
        verbose: bool = False,
        task_generation_prompt: Optional[str] = None,
        grounded_environment_summary_prompt: Optional[str] = None,
        prompt_context_provider: Optional[Callable[[Optional[List[str]]], str]] = None,
    ):
        default_task_generation_prompt = None
        default_grounded_environment_summary_prompt = None
        if task_generation_prompt is None or grounded_environment_summary_prompt is None:
            from preping.core.method.prompts.prompt_task_generator import (
                GROUNDED_ENVIRONMENT_SUMMARY_PROMPT as default_grounded_environment_summary_prompt,
            )
            from preping.core.method.prompts.prompt_task_generator import (
                TASK_GENERATION_PROMPT as default_task_generation_prompt,
            )
        self.task_generation_prompt = (
            task_generation_prompt if task_generation_prompt is not None else default_task_generation_prompt
        )
        self.grounded_environment_summary_prompt = (
            grounded_environment_summary_prompt
            if grounded_environment_summary_prompt is not None
            else default_grounded_environment_summary_prompt
        )

        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_thinking = use_thinking
        self.verbose = verbose
        self._llm = None
        self.prompt_context_provider = prompt_context_provider
        self._last_generation_prompts: List[Dict[str, Any]] = []
        self._last_generation_candidates: List[Dict[str, Any]] = []
        self._last_selected_tasks: List[Dict[str, Any]] = []
        self._grounded_environment_summaries = PrePingGroundedEnvironmentSummaries(
            llm_provider=lambda: self.llm,
            summary_prompt=self.grounded_environment_summary_prompt,
            verbose=self.verbose,
        )

        logger.info(self.task_generation_prompt)

    @property
    def llm(self):
        """Lazy initialization of LLM."""
        if self._llm is None:
            self._llm = LLMManager.create_llm(
                model_name=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                use_thinking=self.use_thinking,
            )
        return self._llm

    @staticmethod
    def _format_task_history_summary_for_prompt(task_history_summary: Optional[Dict[str, Any]]) -> str:
        """Render proposer memory into a compact prompt-friendly text block."""
        if not task_history_summary:
            return "None"

        summary = task_history_summary.get("summary") or {}
        usage_summary = task_history_summary.get("usage_summary") or {}
        lines: List[str] = []
        if summary:
            summary_bits = []
            for key in (
                "num_entries",
                "success_count",
                "failure_count",
                "infeasible_count",
            ):
                value = summary.get(key)
                if value is None:
                    continue
                summary_bits.append(f"{key}={value}")
            if summary_bits:
                lines.append("Summary: " + ", ".join(summary_bits))

        overused_apps = PrePingProposer._format_usage_count_items(
            usage_summary.get("recent_overused_apps") or []
        )
        if overused_apps:
            lines.append("Recently overused apps: " + overused_apps)

        overused_apis = PrePingProposer._format_usage_count_items(
            usage_summary.get("recent_overused_apis") or []
        )
        if overused_apis:
            lines.append("Recently overused APIs: " + overused_apis)

        underused_apis = PrePingProposer._format_usage_count_items(
            usage_summary.get("underused_apis") or []
        )
        if underused_apis:
            lines.append("Underused APIs (0 uses): " + underused_apis)

        bucket_specs = (
            ("success_tasks", "Solved tasks", None, 3, True),
            ("failure_tasks", "Failure tasks", "representative_failure_reason", 3, True),
            ("infeasible_tasks", "Infeasible tasks", "representative_infeasible_reason", 3, True),
        )

        for bucket_key, bucket_label, reason_key, max_items, use_recent_items in bucket_specs:
            items = task_history_summary.get(bucket_key) or []
            if not items:
                continue
            if lines and lines[-1] != "":
                lines.append("")
            lines.append(f"{bucket_label} ({len(items)}):")
            if max_items is None:
                visible_items = items
            elif use_recent_items:
                visible_items = items[-max_items:]
            else:
                visible_items = items[:max_items]
            for item in visible_items:
                instruction = str(item.get("instruction", "")).strip()
                if not instruction:
                    continue
                instruction = " ".join(instruction.split())

                line = f"- {instruction}"

                reason = str(item.get(reason_key, "")).strip() if reason_key else ""
                if reason:
                    reason = " ".join(reason.split())
                    line += f"\n  reason: {reason}"
                metadata = PrePingProposer._format_generation_item_metadata(item)
                if metadata:
                    line += f"\n  {metadata}"
                lines.append(line)

        return "\n".join(lines) if lines else "None"

    @staticmethod
    def _format_usage_count_items(items: List[Dict[str, Any]]) -> str:
        """Render proposer-memory usage counters as ``name:count`` pairs."""
        chunks = []
        for item in items:
            name = str(item.get("name", "")).strip()
            count = item.get("count")
            if not name or count is None:
                continue
            chunks.append(f"{name}:{count}")
        return ", ".join(chunks)

    @staticmethod
    def _format_generation_item_metadata(item: Dict[str, Any]) -> str:
        """Render task-level intended and observed tool-use metadata."""
        fields = (
            ("involved_apps", "involved_apps"),
            ("involved_apis", "involved_apis"),
            ("used_apps", "used_apps"),
            ("used_apis", "used_apis"),
        )
        chunks = []
        for key, label in fields:
            values = item.get(key) or []
            if not values:
                continue
            chunks.append(f"{label}={', '.join(str(value) for value in values)}")
        return "; ".join(chunks)

    @classmethod
    def _build_task_history_section(cls, task_history_summary: Optional[Dict[str, Any]]) -> str:
        """Build the optional proposer-memory prompt section."""
        if not task_history_summary:
            return ""

        task_history_summary_str = cls._format_task_history_summary_for_prompt(task_history_summary)
        if task_history_summary_str == "None":
            return ""

        return (
            "## Prior Task History (Optional)\n\n"
            "- Use prior task history as weak guidance for where to explore next, not as templates to imitate.\n"
            "- Push beyond solved tasks with meaningfully harder or more diverse task structures.\n"
            "- Use failure tasks to target weak but still feasible capability regions.\n"
            "- Use infeasible tasks only to avoid invalid setups or impossible assumptions.\n"
            "- Treat failure or infeasibility reasons as short hints about missing skills or bad assumptions, not as instructions to reproduce the same task.\n"
            "- Avoid near-duplicates: do not merely rename entities or tweak dates, numbers, thresholds, or output format while keeping the same task pattern.\n"
            "- Keep the batch diverse across apps, entities, reasoning patterns, and action structures.\n\n"
            "- Use usage statistics as weak coverage context, not as hard constraints.\n"
            "- Prefer feasible expansions that naturally broaden app/API coverage.\n\n"
            f"{task_history_summary_str}\n"
        )

    @staticmethod
    def _build_environment_info_section(environment_info: Optional[Dict[str, Any]] | Optional[str]) -> str:
        """Build the optional environment-info prompt section."""
        if isinstance(environment_info, str):
            env_info_str = environment_info.strip()
        else:
            env_info_str = json.dumps(environment_info, indent=2, ensure_ascii=False) if environment_info else ""

        if not env_info_str or env_info_str == "None":
            return ""

        return f"## Environment Information (Optional)\n{env_info_str}\n"

    def summarize_environment_from_results(
        self,
        *,
        cycle_index: int,
        representative_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build task-local grounded environment summaries from representative results."""
        return self._grounded_environment_summaries.summarize_from_results(
            cycle_index=cycle_index,
            representative_results=representative_results,
        )
    def _load_prompt_context(self, target_apps: Optional[List[str]] = None) -> str:
        """Return benchmark-specific prompt context for task generation."""
        if self.prompt_context_provider is not None:
            try:
                return str(self.prompt_context_provider(target_apps))
            except Exception as exc:  # noqa: BLE001
                logger.error("Prompt context provider failed; aborting task generation: %s", exc)
                raise
        return ""




    def get_last_generation_debug_artifact(self) -> Dict[str, Any]:
        """Return prompts used in the most recent generation call."""
        return {
            "prompts": list(self._last_generation_prompts),
            "generated_candidates": list(self._last_generation_candidates),
            "selected_tasks": list(self._last_selected_tasks),
        }

    def _estimate_generation_max_tokens(self, requested_tasks: int) -> int:
        """Scale output token budget with requested task count to avoid truncated JSON."""
        return max(self.max_tokens, min(12000, 800 + 240 * max(1, requested_tasks)))

    @contextmanager
    def _temporary_llm_max_tokens(self, max_tokens: int):
        """Temporarily override the LLM output token budget for large generation batches."""
        llm = self.llm
        original_max_tokens = getattr(llm, "max_tokens", None)
        if original_max_tokens is None:
            yield
            return

        llm.max_tokens = max_tokens
        try:
            yield
        finally:
            llm.max_tokens = original_max_tokens

    def _request_task_batch(
        self,
        *,
        prompt: str,
        grounded: bool,
        requested_tasks: int,
        max_retries: int,
    ) -> List[Dict[str, Any]]:
        """Request a single task batch and parse the JSON response."""
        generation_max_tokens = self._estimate_generation_max_tokens(requested_tasks)
        kind = "grounded" if grounded else "initial"

        if requested_tasks > 10:
            logger.info(
                "Task generation batch size=%s, using max_tokens=%s for %s generation",
                requested_tasks,
                generation_max_tokens,
                kind,
            )

        last_error = None
        for attempt in range(max_retries):
            if attempt > 0:
                logger.info(f"Retry attempt {attempt + 1}/{max_retries} for {kind} task generation...")

            with self._temporary_llm_max_tokens(generation_max_tokens):
                response = self.llm.generate(prompt)
            response_text = response if isinstance(response, str) else str(response)

            if self.verbose:
                logger.info(f"\n[GENERATION RESPONSE]\n{response_text}\n{'='*60}")

            try:
                tasks = PrePingEnvironmentInfo.parse_json_from_response(response_text)
            except json.JSONDecodeError as e:
                last_error = e
                logger.warning(f"Failed to parse {kind} tasks (attempt {attempt + 1}/{max_retries}): {e}")
                continue

            if not isinstance(tasks, list):
                last_error = TypeError("Task generation response is not a JSON array.")
                logger.warning(
                    "Failed to parse %s tasks (attempt %s/%s): response is not a JSON array",
                    kind,
                    attempt + 1,
                    max_retries,
                )
                continue
            return tasks

        raise RuntimeError(
            f"Failed to parse {kind} task-generation response after {max_retries} retries. "
            f"Last error: {last_error}"
        )

    def generate_tasks(
        self,
        task_history_summary: Optional[Dict[str, Any]] = None,
        environment_info: Optional[Dict[str, Any] | str] = None,
        num_tasks: int = 10,
        target_apps: Optional[List[str]] = None,
        max_retries: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Generate tasks. If environment_info is None, generates initial tasks with
        placeholders (grounded=False). Otherwise uses discovered entities (grounded=True).

        Args:
            environment_info: Optional grounded environment context for generation.
            num_tasks: Number of tasks to generate
            target_apps: Optional list of apps to focus on
            max_retries: Maximum number of retries on JSON parsing failure
            task_history_summary: Optional Proposer-memory summary grouped by outcome buckets.

        Returns:
            List of task dictionaries
        """
        grounded = environment_info is not None
        environment_info_section = self._build_environment_info_section(environment_info)
        task_history_section = self._build_task_history_section(task_history_summary)

        api_docs_str = self._load_prompt_context(target_apps)

        def build_prompt(requested_tasks: int) -> str:
            return self.task_generation_prompt.format(
                api_docs=api_docs_str,
                environment_info_section=environment_info_section,
                num_tasks=requested_tasks,
                task_history_section=task_history_section,
            )

        tasks: List[Dict[str, Any]] = []
        remaining = num_tasks
        batch_size = 10
        batch_index = 0
        self._last_generation_prompts = []
        self._last_generation_candidates = []
        self._last_selected_tasks = []
        while remaining > 0:
            requested_batch = min(batch_size, remaining)
            # Large requests are split into smaller LLM calls to keep each batch manageable.
            prompt = build_prompt(requested_batch)
            self._last_generation_prompts.append(
                {
                    "batch_index": batch_index,
                    "requested_tasks": requested_batch,
                    "prompt": prompt,
                }
            )
            if self.verbose:
                kind = "grounded" if grounded else "initial"
                logger.info(
                    f"\n{'='*60}\n[{kind.upper()} TASK GENERATION PROMPT]\n{'='*60}\n{prompt}\n{'='*60}"
                )

            batch_tasks = self._request_task_batch(
                prompt=prompt,
                grounded=grounded,
                requested_tasks=requested_batch,
                max_retries=max_retries,
            )
            self._last_generation_candidates.extend(
                {
                    "batch_index": batch_index,
                    "candidate_index": candidate_index,
                    "task": copy.deepcopy(task),
                }
                for candidate_index, task in enumerate(batch_tasks)
            )
            tasks.extend(batch_tasks)
            remaining -= requested_batch
            batch_index += 1

        tasks = tasks[:num_tasks]
        self._last_selected_tasks = copy.deepcopy(tasks)
        for idx, task in enumerate(tasks):
            task['task_id'] = str(idx)
            task['grounded'] = grounded
        return tasks
