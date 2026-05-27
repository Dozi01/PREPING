# Third-Party Dependencies

This directory is the local workspace for external repositories used by the
AppWorld experiments.

Expected local layout after running `scripts/setup_appworld_env.sh`:

```text
third_party/
  appworld/                         # official AppWorld checkout, gitignored
```

Only this README is tracked. Do not commit the AppWorld checkout, benchmark
data, or generated experiment outputs.

The setup script installs this repository and AppWorld in editable mode so local
changes are visible without reinstalling:

```bash
scripts/setup_appworld_env.sh
```

Activate the environment afterwards with:

```bash
conda activate preping-appworld
```
