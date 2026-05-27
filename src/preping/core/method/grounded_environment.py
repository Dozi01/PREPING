"""Task-local grounded environment summaries for PrePing."""

from __future__ import annotations

import json
import logging
import random
from typing import Any, Callable, Dict, List, Optional


logger = logging.getLogger(__name__)


class PrePingEnvironmentInfo:
    """Shared helpers for grounded environment prompt construction."""

    @staticmethod
    def format_trajectory_for_prompt(trajectory: Dict[str, Any]) -> str:
        """Format a normalized trajectory payload for the summary prompt."""
        lines = [f"Task: {trajectory.get('task_instruction', 'Unknown')}", ""]

        for step in trajectory.get("trajectory", []):
            lines.append(f"Step {step.get('step', '?')}:")
            lines.append(f"Action: {step.get('action', '')}")
            lines.append(f"Output: {step.get('output', '')[:2000]}")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def build_extraction_payload_from_result(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Build a normalized trajectory payload from a task result."""
        task = result.get("original_task") or {}
        task_text = result.get("task_text") or task.get("instruction") or task.get("task_description") or "Unknown"

        llm_history = result.get("llm_history")
        if isinstance(llm_history, list) and llm_history:
            steps: List[Dict[str, Any]] = []
            for idx, msg in enumerate(llm_history, 1):
                if not isinstance(msg, dict):
                    continue
                steps.append(
                    {
                        "step": idx,
                        "action": f"[{str(msg.get('role', 'unknown')).upper()}]",
                        "output": str(msg.get("content", "")),
                    }
                )
            if steps:
                return {"task_instruction": task_text, "trajectory": steps}

        trajectory = result.get("trajectory")
        if isinstance(trajectory, list) and trajectory:
            normalized_steps: List[Dict[str, Any]] = []
            for idx, step in enumerate(trajectory, 1):
                if isinstance(step, dict):
                    normalized_steps.append(
                        {
                            "step": step.get("step", idx),
                            "action": step.get("action", ""),
                            "output": step.get("output", ""),
                        }
                    )
            if normalized_steps:
                return {"task_instruction": task_text, "trajectory": normalized_steps}

        return None

    @staticmethod
    def parse_json_from_response(response_text: str) -> Any:
        """Parse JSON from an LLM response, handling fenced code blocks."""
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            json_str = response_text[json_start:json_end].strip()
        else:
            json_str = response_text.strip()

        return json.loads(json_str)


class PrePingGroundedEnvironmentSummaries:
    """Summarize representative trajectories into prompt-ready grounded observations."""

    _UNKNOWN_APP_BUCKET = "__unknown__"

    def __init__(
        self,
        *,
        llm_provider: Callable[[], Any],
        summary_prompt: str,
        verbose: bool = False,
    ) -> None:
        self._llm_provider = llm_provider
        self.summary_prompt = summary_prompt
        self.verbose = verbose

    @property
    def llm(self) -> Any:
        return self._llm_provider()

    @staticmethod
    def _normalize_summary(summary: Any) -> str:
        text = str(summary or "").strip()
        if not text:
            return ""
        lines = [line.rstrip() for line in text.splitlines() if line.strip()]
        return "\n".join(lines)

    @classmethod
    def parse_summary_from_response(cls, response_text: str) -> str:
        """Parse the grounded summary payload from an LLM response."""
        payload = PrePingEnvironmentInfo.parse_json_from_response(response_text)
        if isinstance(payload, dict):
            summary = payload.get("summary", "")
        else:
            summary = payload
        normalized = cls._normalize_summary(summary)
        if not normalized:
            raise ValueError("Grounded environment summary response is empty.")
        return normalized

    @staticmethod
    def _normalize_involved_apps(value: Any) -> List[str]:
        if isinstance(value, str):
            raw_apps = [value]
        elif isinstance(value, list):
            raw_apps = value
        else:
            return []

        apps: List[str] = []
        seen = set()
        for item in raw_apps:
            app = str(item).strip()
            if not app or app in seen:
                continue
            apps.append(app)
            seen.add(app)
        return apps

    @staticmethod
    def _summary_entry_key(entry: Dict[str, Any]) -> str:
        return json.dumps(
            {
                "cycle": entry.get("cycle"),
                "synthetic_task_index": entry.get("synthetic_task_index"),
                "instruction": entry.get("instruction"),
                "grounded_summary": entry.get("grounded_summary"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    def summarize_from_results(
        self,
        *,
        cycle_index: int,
        representative_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build one grounded summary per representative task result."""
        prompts: List[str] = []
        metadata: List[Dict[str, Any]] = []
        for result in representative_results:
            payload = PrePingEnvironmentInfo.build_extraction_payload_from_result(result)
            if payload is None:
                continue
            instruction = str(payload.get("task_instruction", "")).strip() or "Unknown"
            formatted_trajectory = PrePingEnvironmentInfo.format_trajectory_for_prompt(payload)
            prompts.append(
                self.summary_prompt.format(
                    task_instruction=instruction,
                    trajectory=formatted_trajectory,
                )
            )
            original_task = result.get("original_task") or {}
            metadata.append(
                {
                    "cycle": cycle_index,
                    "task_id": str(result.get("task_id", "")),
                    "synthetic_task_index": original_task.get("synthetic_task_index"),
                    "instruction": instruction,
                    "involved_apps": self._normalize_involved_apps(original_task.get("involved_apps")),
                }
            )

        if not prompts:
            return []

        responses = self.llm.generate_batch(prompts)
        entries: List[Dict[str, Any]] = []
        for meta, response in zip(metadata, responses):
            response_text = response if isinstance(response, str) else str(response)
            if self.verbose:
                logger.info("\n[GROUNDED ENVIRONMENT SUMMARY RESPONSE]\n%s\n%s", response_text, "=" * 60)
            try:
                summary = self.parse_summary_from_response(response_text)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Failed to parse grounded environment summary for task_id=%s: %s", meta["task_id"], exc)
                continue

            entry = dict(meta)
            entry["grounded_summary"] = summary
            entries.append(entry)
        return entries

    @staticmethod
    def merge_summary_entries(
        existing_entries: List[Dict[str, Any]],
        new_entries: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Append summary entries while preserving insertion order and de-duplicating exact repeats."""
        merged: List[Dict[str, Any]] = []
        seen = set()
        for entry in existing_entries + new_entries:
            key = PrePingGroundedEnvironmentSummaries._summary_entry_key(entry)
            if key in seen:
                continue
            seen.add(key)
            merged.append(entry)
        return merged

    @classmethod
    def _sample_app_balanced_entries(
        cls,
        summary_entries: List[Dict[str, Any]],
        *,
        sample_count: int,
        rng: random.Random,
    ) -> List[Dict[str, Any]]:
        candidates = [
            entry
            for entry in summary_entries
            if str(entry.get("grounded_summary", "")).strip()
        ]
        if sample_count >= len(candidates):
            return list(candidates)

        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for entry in candidates:
            involved_apps = cls._normalize_involved_apps(entry.get("involved_apps"))
            if not involved_apps:
                involved_apps = [cls._UNKNOWN_APP_BUCKET]
            for app in involved_apps:
                buckets.setdefault(app, []).append(entry)

        app_names = sorted(app for app in buckets if app != cls._UNKNOWN_APP_BUCKET)
        rng.shuffle(app_names)
        if cls._UNKNOWN_APP_BUCKET in buckets:
            app_names.append(cls._UNKNOWN_APP_BUCKET)

        for bucket in buckets.values():
            rng.shuffle(bucket)

        selected: List[Dict[str, Any]] = []
        selected_keys = set()
        bucket_positions = {app: 0 for app in app_names}

        while len(selected) < sample_count:
            made_progress = False
            for app in app_names:
                bucket = buckets[app]
                while bucket_positions[app] < len(bucket):
                    candidate = bucket[bucket_positions[app]]
                    bucket_positions[app] += 1
                    key = cls._summary_entry_key(candidate)
                    if key in selected_keys:
                        continue
                    selected.append(candidate)
                    selected_keys.add(key)
                    made_progress = True
                    break
                if len(selected) >= sample_count:
                    break
            if not made_progress:
                break

        if len(selected) < sample_count:
            remaining = [
                entry
                for entry in candidates
                if cls._summary_entry_key(entry) not in selected_keys
            ]
            rng.shuffle(remaining)
            selected.extend(remaining[: sample_count - len(selected)])

        return selected

    @staticmethod
    def prepare_for_generation(
        *,
        summary_entries: List[Dict[str, Any]],
        use_environment_info: bool,
        seed: int,
        cycle_num: int,
        max_summaries: int = 10,
    ) -> Optional[str]:
        """Sample grounded summaries and render them for the generation prompt."""
        if not use_environment_info or not summary_entries:
            return None

        sample_count = min(max(0, max_summaries), len(summary_entries))
        if sample_count == 0:
            return None

        rng = random.Random(f"{seed}:{cycle_num}:grounded_environment_summaries")
        sampled_entries = PrePingGroundedEnvironmentSummaries._sample_app_balanced_entries(
            summary_entries,
            sample_count=sample_count,
            rng=rng,
        )

        blocks: List[str] = []
        for idx, entry in enumerate(sampled_entries, start=1):
            instruction = str(entry.get("instruction", "")).strip()
            summary = str(entry.get("grounded_summary", "")).strip()
            if not summary:
                continue
            lines = [f"Observation {idx}:", f"- Source task: {instruction}"]
            for line in summary.splitlines():
                lines.append(f"  {line}")
            blocks.append("\n".join(lines))

        if not blocks:
            return None
        return "\n\n".join(blocks)
