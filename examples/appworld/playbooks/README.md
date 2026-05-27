# AppWorld Example Playbook

`preping_appworld_playbook.json` is an example AppWorld playbook from the
Preping run. It is included so users can evaluate the memory-enabled AppWorld
agent without rerunning the construction loop.

Evaluate it from `experiments/appworld`:

```bash
make run-pb \
  PB_FILE=../../examples/appworld/playbooks/preping_appworld_playbook.json \
  SPLIT=test_normal \
  MODEL=openrouter/deepseek/deepseek-v3.2 \
  WORKERS=20 \
  TAG=preping_example_eval
```
