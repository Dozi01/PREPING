# 🧠 PREPING: Building Agent Memory without Tasks

[![Project Page](https://img.shields.io/badge/Project%20Page-Visit-2563eb?style=for-the-badge&logo=githubpages&logoColor=white)](https://dozi01.github.io/preping-project-page/)
[![arXiv](https://img.shields.io/badge/arXiv-2605.13880-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.13880)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Paper-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/papers/2605.13880)

PREPING is a framework for **pre-task memory construction**: building reusable procedural memory for a tool-using agent before any target-environment task data are available.

It generates synthetic practice tasks, executes them in the environment, validates the resulting trajectories, and distills reliable experience into a playbook memory for deployment.

![PREPING method](assets/method.png)

## ✨ News

- 🎉 2026-05-27: Released the PREPING code, AppWorld experiment scripts, and an example constructed playbook.

## 🚀 Installation

Use the setup script to create a conda environment and install both PREPING and AppWorld in editable mode:

```bash
git clone https://github.com/Dozi01/PREPING.git
cd PREPING
scripts/setup_appworld_env.sh
conda activate preping-appworld
```

Set one provider key:

```bash
export OPENROUTER_API_KEY=...
# or
export DEEPSEEK_API_KEY=...
# or
export OPENAI_API_KEY=...
```

The setup script checks out AppWorld under `third_party/appworld/`, which is intentionally gitignored. See `third_party/README.md` for the expected layout.

## ⚡ Quick Start: AppWorld

The AppWorld helpers live in `experiments/appworld`.

```bash
cd experiments/appworld
make help
```

Run the base AppWorld agent without constructed memory:

```bash
make run SPLIT=test_normal MODEL=openrouter/deepseek/deepseek-v3.2 WORKERS=20 TAG=base
```

Construct a PREPING playbook through synthetic practice:

```bash
make cycle \
  MODEL=openrouter/deepseek/deepseek-v3.2 \
  MAX_CYCLES=10 \
  TASKS_PER_CYCLE=10 \
  WORKERS=20 \
  TAG=preping
```

Evaluate with the included example playbook:

```bash
make run-pb \
  PB_FILE=../../examples/appworld/playbooks/preping_appworld_playbook.json \
  SPLIT=test_normal \
  MODEL=openrouter/deepseek/deepseek-v3.2 \
  WORKERS=20 \
  TAG=preping_example_eval
```

## 📁 Repository Layout

```text
PREPING/
├── src/preping/
│   ├── core/method/          # PREPING construction loop
│   ├── core/memory/playbook/ # playbook memory construction and retrieval
│   └── appworld/             # AppWorld agent, environment, and adapters
├── experiments/appworld/     # runnable AppWorld scripts and Makefile commands
├── examples/appworld/        # example constructed playbook
├── scripts/                  # setup helpers
└── third_party/              # local external checkouts, gitignored except README
```

## 📚 Citation

```bibtex
@misc{choi2026preping,
  title  = {PREPING: Building Agent Memory without Tasks},
  author = {Choi, Yumin and Park, Sangwoo and Kang, Minki and Baek, Jinheon and Hwang, Sung Ju},
  year   = {2026},
  eprint = {2605.13880},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2605.13880}
}
```
