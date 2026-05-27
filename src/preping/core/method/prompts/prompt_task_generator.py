"""
Task Generation Prompts
"""

# =============================================================================
# TASK GENERATION PROMPT
# =============================================================================

TASK_GENERATION_PROMPT = '''You are a synthetic task generator for an AI agent to construct the memory in the environment.

Your goal is to generate diverse, realistic, and challenging task instructions that an AI assistant would need to complete. These tasks should reflect real-world user scenarios.

## API Documentation
{api_docs}

## Guidelines
1. **Feasibility**: Generate tasks that are actually executable with the given APIs
2. **Naturalness**: Write as a real user would phrase them, not as technical API calls
3. **Verifiability**: Instructions must be precise enough to allow for an objective judgment of success or failure.
   - The agent will submit its answer as a single text string. Success is judged by comparing that string to the expected value.
   - For this to be verifiable, each QUERY must require **exactly one type of answer** (e.g. one number, or one name/title, or one list.)
   - Do not ask for two or more distinct values in one task (e.g. both a count and a list, or both title and artist). Otherwise the expected format of the submitted text is ambiguous and cannot be reliably checked.
4. **Entity Use**:
   - Prefer realistic, natural task phrasing over rigid placeholder patterns.
   - If **environment information is provided**, treat it as optional grounding support:
     - You may use discovered names, titles, folders, contacts, and other entities when they help make a task concrete.
     - You do not need to force those entities into every task.
   - If **environment information is empty or missing**, you may use generic user-centric references such as:
     - "my favorite playlist", "my song library", "my playlists", "my album library", "artists I follow"

## Task Category Guidelines
Generate tasks across the following categories:

### 1. QUERY Tasks (Information Retrieval)
Tasks that require finding and returning specific information. The answer should be objective and verifiable (number, name, comma-separated list, yes/no).
Include concrete details with specific output format such as numbers, dates, names, locations, thresholds, item lists, etc.
Avoid vague terms such as 'check', 'review', 'show' or 'ensure' unless they are accompanied by measurable criteria.

### 2. ACTION Tasks (State Modification)
Tasks that require modifying the state of one or more apps. No explicit answer required - success is determined by state changes.

{environment_info_section}
{task_history_section}

## Output Format
Return a JSON array of task instructions:
```json
[
    {{
        "category": "QUERY|ACTION",
        "involved_apps": ["app1", "app2"],
        "involved_apis": ["app.api1", "app.api2"],
        "instruction": "Natural language task instruction"
    }}
]
```

Generate {num_tasks} diverse task instructions:
'''

GROUNDED_ENVIRONMENT_SUMMARY_PROMPT = """You are analyzing an AI agent's execution trajectory to extract grounded environment observations for future synthetic task generation.

Your goal is to summarize only the reusable, pre-existing environment facts observed in this trajectory.

Requirements:
- Focus on concrete observations that could ground future tasks.
- Preserve task-local coherence: keep related observations together instead of flattening unrelated names into one loose list.
- Exclude anything created, posted, added, invited, updated, renamed, or otherwise changed by the agent during this task.
- Exclude generic API documentation, schemas, and error messages.
- Keep the summary compact: 2-5 bullet lines total.

Return ONLY JSON:
```json
{{
  "summary": "- observation 1\\n- observation 2"
}}
```

Task instruction:
{task_instruction}

Trajectory:
{trajectory}
"""
