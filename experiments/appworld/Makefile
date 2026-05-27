# AppWorld experiment helpers for the PrePing paper code.

PYTHON ?= python
export PYTHONPATH := ../../src:../..:$(PYTHONPATH)

MODEL ?= openrouter/deepseek/deepseek-v3.2
AGENT_MODEL ?= $(MODEL)
MEMORY_MODEL ?= $(MODEL)
TASK_MANAGER_MODEL ?= $(MODEL)
MODEL_ARGS := --global_model_name $(MODEL) --agent_model_name $(AGENT_MODEL) --memory_model_name $(MEMORY_MODEL) --task_manager_model_name $(TASK_MANAGER_MODEL)

SPLIT ?= test_normal
PROMPT ?= prompts/instruction.jinja
WORKERS ?= 20
TAG ?= preping
MODE ?= offline

MAX_CYCLES ?= 10
TASKS_PER_CYCLE ?= 10
.PHONY: help run run-pb cycle cycle-eval adapt

help:
	@echo "PrePing AppWorld commands"
	@echo "  make run                         Run the base AppWorld agent"
	@echo "  make run-pb PB_FILE=path.json    Evaluate with a playbook"
	@echo "  make cycle                       Run PrePing construction cycles"
	@echo "  make cycle-eval                  Run cycles and evaluate the final playbook"
	@echo "  make adapt MODE=offline|online   Run task-informed sequential adaptation"

run:
	$(PYTHON) run_appworld_eval.py \
		--split $(SPLIT) \
		$(MODEL_ARGS) \
		--tag $(TAG) \
		--prompt_file $(PROMPT) \
		--num_workers $(WORKERS)

run-pb:
ifndef PB_FILE
	$(error PB_FILE is required. Usage: make run-pb PB_FILE=outputs/playbook.json)
endif
	$(PYTHON) run_appworld_eval.py \
		--split $(SPLIT) \
		$(MODEL_ARGS) \
		--tag $(TAG) \
		--prompt_file $(PROMPT) \
		--memory_type playbook \
		--memory_path $(PB_FILE) \
		--num_workers $(WORKERS)

cycle:
	$(PYTHON) run_preping_construction.py \
		--max_cycles $(MAX_CYCLES) \
		--tasks_per_cycle $(TASKS_PER_CYCLE) \
		--num_workers $(WORKERS) \
		$(MODEL_ARGS) \
		--tag $(TAG) \
		--build_playbook \
		--validate_trajectory

cycle-eval:
	$(PYTHON) run_preping_construction_and_eval.py \
		--max_cycles $(MAX_CYCLES) \
		--tasks_per_cycle $(TASKS_PER_CYCLE) \
		--num_workers $(WORKERS) \
		$(MODEL_ARGS) \
		--tag $(TAG) \
		--validate_trajectory \
		--eval_split $(SPLIT)

adapt:
	$(PYTHON) run_task_informed_adaptation.py \
		--split $(SPLIT) \
		--mode $(MODE) \
		$(MODEL_ARGS) \
		--tag $(TAG)
