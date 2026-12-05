# Repository layout

- `src/`: reusable notebook codec and the local Python web/job server.
- `data/inputs/`: text files used as compression inputs.
- `data/<RUN_NAME>/`: dataset manifests, cached documents, split summaries, and source records.
- `models/`: baseline and trained checkpoints, tokenizer/configuration files, and training summaries.
- `project_ui/`: React interface, Vite configuration, and local-app instructions.
- `tests/`: real-model local HTTP integration checks.
- `notebooks/`: baseline compression, GPU fine-tuning study, and model comparison notebooks.
- `videos/`: demo and technical walkthrough videos (add when recorded).
- `docs/experiments/<RUN_NAME>/`: experiment settings, training histories, learning curves, and learning-rate search results.
- `docs/comparisons/`: comparison tables, charts, compressed archives, and recovered text.
- `docs/outputs/`: baseline demonstration archives and recovered text.

Launch notebooks from the repository root or `notebooks/`. In a temporary browser runtime, set `PROJECT_ROOT` in the settings cell to a persistent project folder. Run the installation cell, restart the kernel, then run from the top.

For the new GPU study, update the comparison notebook's `MODEL_PATHS` using `docs/experiments/<RUN_NAME>/selected_models.json` after training completes. The default comparison paths still identify the existing CPU models.

Existing saved JSON results retain the original absolute paths as historical run metadata. The files have moved; use the layout above to locate them. Original executed notebooks are preserved in `docs/notebook_backups/before_repository_layout/`. Working notebooks have cleared outputs to avoid displaying outdated paths or results.
