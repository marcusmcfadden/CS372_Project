# <img src="project_ui/public/favicon.png" alt="textleek mascot" width="48" height="48"> textleek

**Language models. Smaller text.**

textleek is a lossless text-compression web application built with React, Python, and SmolLM2-135M. Upload UTF-8 text, choose General, Books, or Science, and download a verified `.leek` archive. Upload the archive to restore the original bytes exactly. This CS372 project also includes three notebooks for the baseline codec, domain fine-tuning, and comparison against gzip.

With the environment and saved models already installed, start the complete app from the project root:

```powershell
.\start_local.ps1
```

Open **http://127.0.0.1:8000**. See [Quick Start](#quick-start) for first-time setup.

## Screenshots

The desktop interface after restoring a `.leek` archive with the Books model and verifying exact byte recovery:

![textleek desktop interface showing archive upload, automatic model detection, verified recovery, and a download button](docs/local_app_desktop.png)

<details>
<summary>View the mobile layout</summary>

<img src="docs/local_app_mobile.png" alt="textleek mobile interface showing the archive restoration workflow and verified result" width="390">

</details>

These screenshots are from the December 5, 2026 browser validation. The 36-byte sample expands to a 652-byte archive because metadata outweighs compression on tiny inputs; it demonstrates recovery rather than compression savings. See [Evaluation](#evaluation) for the document benchmark.

## What it Does

The project investigates whether adapting a small language model to a text domain improves lossless compression. The baseline notebook downloads and saves the pretrained SmolLM2-135M model, converts its next-token probabilities into integer frequencies, and uses those frequencies to encode text into an `.leek` archive. The fine-tuning notebook independently trains two copies of the same base model on scientific title/abstract records and older English books. The comparison notebook applies all three local checkpoints to the same input file, decodes each archive, verifies exact byte recovery, and reports payload size, full archive size, runtime, and model storage alongside a gzip reference. Saved GPU-study outputs show improved validation loss for each specialist in its own domain. In the latest Bronckhorst compression run, the books specialist produces a smaller archive than the baseline; the science specialist produces a slightly larger one.

### Functionality in a deployed workflow

The project includes Jupyter experiment notebooks and a local web application. `project_ui/` provides the React interface; `src/server.py` serves the built UI and runs the codec in background jobs on this computer. A public hosted service is not provided.

A user selects a UTF-8 text file and a compression model: the original SmolLM2 baseline, the books specialist, or the science specialist. The local service tokenizes the complete text, predicts token probabilities, and applies arithmetic coding to create a downloadable `.leek` archive. The web app processes one selected model per job and reports archive size, space savings, processing time, and exact-recovery status. The comparison notebook separately processes the same file with all three models and a gzip reference. The experiment's validation-selected checkpoints provide the default specialists; they are not automatically the best compressors for every input.

To restore a file, the user supplies its `.leek` archive. The decoding system uses the matching model and tokenizer to reconstruct the token sequence, converts it back to UTF-8, and verifies the recovered byte count and SHA-256 checksum. A successful recovery preserves the original text bytes, including line endings and any UTF-8 byte-order mark. The archive records the model identity, numerical environment, and coding settings required for recovery. The notebook's optional independent-decoding cell demonstrates this operation without supplying the original text.

The deployment must make the matching checkpoints, tokenizer files, and compatible inference environment available to the decoder. Model weights are shared infrastructure and are not included in each `.leek` archive. This makes the approach most relevant when sender and receiver already share the models or can reuse them across many files. For a single short transfer that also requires distributing hundreds of megabytes of weights, the total storage cost exceeds the archive savings.

The supported input is valid UTF-8 text. Current inference runs sequentially on CPU, so larger files take substantially longer than conventional gzip compression. The local interface exposes upload, queued/running stage, completion, error, and download states. Text inputs are limited to 64 KiB and 16,384 tokens; archives to 2 MiB. The Python service binds only to `127.0.0.1` and processes one job at a time. Temporary uploads/results stay in memory; completed results expire after one hour when accessed, may be evicted after newer jobs, and disappear when the server stops. User accounts and public hosting are outside this local deployment.

### Project files

| File or directory                                                 | Purpose and current status                                                                                                                              |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [baseline_compression.ipynb](notebooks/baseline_compression.ipynb) | Base-model download, arithmetic codec, archive construction, round-trip demonstration, and correctness checks.                                          |
| [finetuning.ipynb](notebooks/finetuning.ipynb)                     | Corpus preparation, independent full fine-tuning, checkpoint selection, learning curves, and cross-domain validation.                                   |
| [comparison.ipynb](notebooks/comparison.ipynb)                     | Local three-model comparison, exact-byte verification, gzip reference, and exported results.                                                            |
| `data/inputs/Bronckhorst.txt`                                     | Default comparison input: Rudyard Kipling's "The Bronckhorst Divorce-Case" (fiction), as identified in the file header. Download source and held-out status: **[TODO]**.                                                                        |
| `data/inputs/Harry Potter and the Sorcerer's Stone.txt`           | Additional supplied text. No compression results for this file appear in the supplied notebook outputs. Provenance and permitted use: **[TODO]**. |
| `project_ui/` | React interface connected to the local codec API. |
| `src/codec.py`, `src/server.py` | Unchanged notebook codec definitions and local web/job server. |
| `start_local.ps1` | Build the interface and launch the complete local app. |
| `tests/test_local_app.py` | Real-model HTTP round-trip and error-handling checks. |
| `environment.yml`                                               | Conda environment specification with Python 3.11, dependency constraints, and backend settings.                                                                                              |
| `SETUP.md`                                                      | Windows environment, notebook kernel, and CUDA installation instructions.                                                                                                     |
| `ATTRIBUTION.md`                                                | AI-assistance disclosure, team responsibilities, model/dataset/library references, and unresolved provenance items.                                                                              |
| `data/`, `docs/`, `models/`, `src/`, `videos/`          | Contain corpus caches, experiment logs and charts, model configurations, and visual assets; experiment workflows live in notebooks; the local app uses `src/` and `project_ui/`. Large model weights remain local.                                                               |

### How prediction becomes compression

1. The tokenizer converts text into token IDs without adding special tokens to the source sequence.
2. The model predicts the next token from the preceding tokens. More predictable tokens require fewer coding bits.
3. Probabilities are normalized and converted to positive integer frequencies: `f_i = 1 + floor(p_i * (2^24 - V))`, where `V` is vocabulary size. Giving every token positive frequency keeps every source token encodable.
4. A 64-bit integer arithmetic coder encodes the token sequence using cumulative frequency tables. The frequency budget is at most `2^24`.
5. The decoder regenerates each probability table using the same model, decodes a token, and feeds that recovered token back into the predictor. It does not need the original text or source token sequence.
6. The recovered text is encoded as UTF-8 and checked against the recorded integrity information. The comparison notebook also directly checks equality with the input bytes.

Both directions reset the predictor to a beginning-of-sequence token after each 256-token block by default. This bounds context and gives encoding and decoding the same reset policy. Inference uses CPU float32, eager attention, one thread, deterministic algorithms, and disabled MKLDNN. Training can use CUDA and supported BF16 autocast, but comparison inference remains on CPU.

### Archive format and shared model assumption

The experimental archive consists of the `NLAC1` format marker, a four-byte big-endian JSON-header length, the JSON header, and the arithmetic-coded payload. Metadata records the token count, block policy, model identity, runtime information, and integrity checks. The archive does not embed the original text, original tokens, per-token probability tables, or model weights.

A receiver must already have the matching checkpoint, tokenizer, codec, and numerical environment. Checkpoint hashes identify the local inference files; checksums detect reconstruction errors. This prototype does not promise portability across hardware or library versions. Payload-only, full-archive, and archive-plus-model measurements describe different storage assumptions.

## Quick Start

### Start the website

On this computer, run in PowerShell:

```powershell
cd C:\Users\Marcus\VS_Projects\CS372_Project
.\start_local.ps1
```

Open **http://127.0.0.1:8000** and keep the terminal open. Press **Ctrl+C** to stop. You do not need to start Jupyter or run a notebook each time.

For a fresh checkout, prepare these dependencies first:

- **Python 3.11 or 3.12** and the packages in `requirements.txt`, installed using the commands below.
- **Node.js with npm**, compatible with Vite's declared Node requirement: `^20.19.0 || >=22.12.0`.
- **All three model checkpoints and their tokenizers**: baseline, Books, and Science. Large weight files are excluded from Git; obtain matching checkpoints or generate them with the notebooks. Update the paths in [selected_models.json](docs/experiments/domain_gpu_lr_v1/selected_models.json) when moving the project.

The launcher installs frontend dependencies with `npm ci` when `project_ui/node_modules` is missing, builds React, and serves the UI and API together. No additional Python web framework is required. Website inference runs on CPU; CUDA is needed for the fine-tuning notebook, not for starting the site.

### 1. Prepare Python and Jupyter

Use a separate Python 3.11 or 3.12 environment. The pinned NumPy version does not support Python 3.13 or newer. See [SETUP.md](SETUP.md) for Windows details. From the repository root, the following PowerShell commands create a local environment and launch Jupyter in the directory containing the notebooks and sample text files:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name cs372-compression --display-name "CS372 Compression"
Set-Location notebooks
..\.venv\Scripts\python.exe -m jupyter lab
```

Select the **CS372 Compression** kernel, or select the project's `.venv` Python environment directly in VS Code. `requirements.txt` supplies the pip dependencies; `environment.yml` supplies a Conda environment using Python 3.11. Transitive dependencies are not fully locked.

The first model and corpus downloads require internet access. Plan for several GB of disk and a few GB of available RAM/VRAM. The codec uses CPU inference; the current fine-tuning notebook requires a CUDA GPU. The recorded study used an NVIDIA GeForce RTX 4070 Laptop GPU with BF16, Python 3.12.10, and PyTorch 2.14.1+cu130. See [SETUP.md](SETUP.md) for CUDA installation instructions; The current workstation reports an Intel Core i7-12700H CPU and 31.64 GiB usable system RAM; these were inspected after the run rather than recorded in its metadata. GPU VRAM capacity was not recorded.

After running a notebook's installation cell, restart its kernel before continuing. The notebooks set `USE_TORCH=1`, `USE_TF=0`, and `USE_FLAX=0` before Transformers imports to avoid unrelated TensorFlow/JAX backend conflicts. The comparison notebook's `%pip install` line is commented out; the environment command above supplies its dependencies.

### Run the local web application

With the project Python environment, Node.js/npm, and saved model checkpoints available, run from the repository root:

```powershell
.\start_local.ps1
```

Open **http://127.0.0.1:8000**. Select a `.txt` file and General, Books, or Science, then compress and download the verified `.leek` archive. Switch to Decompress and upload that archive; its matching model is detected automatically. Keep the server terminal open and press Ctrl+C to stop it. Tiny inputs may expand because of metadata.

The launcher builds the UI and starts the Python server. After building once, you can start the existing build directly with `.\.venv\Scripts\python.exe src/server.py`. No additional Python packages beyond `requirements.txt` are needed. Model selections come from `docs/experiments/domain_gpu_lr_v1/selected_models.json`; update absolute paths if moving the project. See [project_ui/README.md](project_ui/README.md) for limits, retention, and frontend development instructions.

Real-model HTTP integration checks are available with `.\.venv\Scripts\python.exe tests/test_local_app.py`. They exercise all three model round trips and compatibility with an existing notebook archive. The `.leek` framing and deterministic CPU settings are unchanged from the notebook codec. Local validation on December 5, 2026 passed all four HTTP test groups with real checkpoints and a browser upload/compress/download/restore cycle. See [validation record](docs/local_app_browser_check.json), [desktop screenshot](docs/local_app_desktop.png), and [mobile screenshot](docs/local_app_mobile.png).

### 2. Run the baseline codec

Open `baseline_compression.ipynb`, edit `TEXT_TO_COMPRESS`, and keep `OFFLINE = False` for the first download. Run the setup, model-loading, codec, compression, and decompression sections in order.

Defaults resolve paths from the repository root, including when Jupyter starts in `notebooks/`:

```text
models/SmolLM2-135M/
docs/outputs/message.leek
docs/outputs/recovered.txt
```

Check for the exact-recovery `PASS` message. After a complete download, `OFFLINE = True` reuses the local checkpoint without Hub access. The initial `main` revision is resolved to a specific commit and saved in `download_record.json`.

### 3. Train the two specialists

Open `finetuning.ipynb` with a CUDA-enabled kernel and run the cells in order. The current run name is `domain_gpu_lr_v1`; each domain is trained independently at three learning rates.

| Setting | Current GPU study |
| ------- | ----------------: |
| Training tokens per domain per epoch | 1,500,000 |
| Validation tokens per domain | 32,768 |
| Cached test tokens per domain | 32,768 |
| Maximum epochs | 2 |
| Batch size | 2 |
| Gradient accumulation | 8 microbatches |
| Learning-rate candidates | `2e-5`, `5e-5`, `1e-4` |

All trials use weight decay `0.01`, warmup fraction `0.05`, gradient clipping `1.0`, seed `372`, and blocks of up to 256 target tokens. Validation runs every 50 optimizer updates and at epoch boundaries; early stopping follows three evaluations without improvement. The lowest saved validation loss selects a checkpoint within each trial and then the winning learning rate for each domain.

The science specialist uses peS2o v2 `s2ag` title/abstract records. The books specialist uses PG-19, which includes fiction and nonfiction. Each specialist starts independently from the untouched base; this is full causal language-model fine-tuning, without adapters or instruction tuning. Training uses AdamW, a linear warmup/decay schedule, and supervised-token-weighted loss and gradient accumulation.

Documents are split before chunking. IDs and whitespace-normalized content hashes are deduplicated across selected splits. Science validation/test subsets are deterministically separated from the upstream validation partition; books use upstream train/validation/test lists. The finite shuffle buffer and source-prefix sampling do not produce a uniform corpus sample. Each document contributes at most its first 4,096 tokens by default.

Generated artifacts include JSONL data and manifests under `data/domain_gpu_lr_v1/`, experiment configuration, training logs, search tables, and learning curves under `docs/experiments/domain_gpu_lr_v1/`, and checkpoints under `models/domain_gpu_lr_v1_<domain>_lr_<rate>/`. The selected science and books checkpoints both use `2e-05`; see [selected_models.json](docs/experiments/domain_gpu_lr_v1/selected_models.json).

Model weights and the large generated `books_train.jsonl` remain local and are ignored by Git. A fresh checkout must download the base weights and regenerate missing data or obtain matching artifacts before running inference. Selection manifests contain machine-specific absolute paths; use the repository-relative checkpoint folders on another machine.

The best trained validation checkpoint is saved even if it is worse than the base. Completed runs with matching settings are reused. For a new experiment, choose a new `RUN_NAME` and use that same name in the comparison settings. Partial checkpoint directories are refused; optimizer state is not saved, so exact interrupted-training resume is unavailable. Test documents are cached but not scored by this notebook.

### 4. Compare models on a text file

Open `comparison.ipynb` from the repository root or `notebooks/`. Section 2 separates input selection from model selection:

1. **2a. Choose the text file:** run the cell to list `.txt` files in `data/inputs/`. Set `INPUT_FILE` to a listed filename (default: `"Bronckhorst.txt"`) or an absolute path to another UTF-8 file, then rerun the cell. It confirms the selected path and processes the entire file.
2. **2b. Choose the training experiment:** set `RUN_NAME` (default: `"domain_gpu_lr_v1"`). The cell reads `docs/experiments/<RUN_NAME>/selected_models.json`, requires both domain searches to be complete, and loads the baseline plus each domain's lowest-validation-loss checkpoint. The current winners both use `2e-05`; future selections follow the manifest automatically.

The label `fiction` means the **books specialist**; it does not establish fiction-only training. To compare a specific alternative checkpoint, override its entry immediately after `MODEL_PATHS`, for example:

```python
MODEL_PATHS["fiction"] = (
    WORK_DIR / "models" / "domain_gpu_lr_v1_books_lr_5e-05"
)
```

Remove the override to restore automatic selection. If moving the project to another machine, update the manifest's absolute checkpoint paths. Every selected checkpoint must contain weights, its configuration, and the matching tokenizer. Older `domain_ft_v1_*` folders currently lack weights and are not the default comparison models.

Run the notebook in order after dependencies are installed. No model download or training occurs here. It loads one local model at a time, checks matching tokenization and vocabularies, compresses the complete input, decodes from disk, and accepts results only after exact recovery. Reading bytes before UTF-8 decoding preserves BOMs and CRLF line endings. Invalid UTF-8 fails explicitly.

Outputs are saved under `docs/comparisons/<safe-name>_<hash-prefix>_block256/`:

| Output                                                | Contents                                                               |
| ----------------------------------------------------- | ---------------------------------------------------------------------- |
| `baseline.leek`, `fiction.leek`, `science.leek` | Model-specific binary archives.                                        |
| `<model>_recovered.txt`                             | Reconstructed UTF-8 bytes for each model.                              |
| `comparison.csv`                                    | Tabular metrics.                                                       |
| `comparison.json`                                   | Results, input hash, model identities, runtime, and gzip measurements. |
| `comparison.png`                                    | Size and timing visualization.                                         |
| `reference.txt.gz`                                  | Verified gzip reference stream.                                        |

Rerunning the same output directory replaces result files. Start with a few hundred words: decoding requires one sequential neural prediction per token, and the file is never silently truncated. The optional `RUN_INDEPENDENT_DECODE` cell demonstrates decoding without the source text or comparison results.

### Optional edge-case analysis

In `comparison.ipynb`, section **5a. Edge-case analysis** exercises the model-backed codec after its definitions and loading helpers. Set `RUN_EDGE_CASE_ANALYSIS = True`; `EDGE_CASE_MODELS = ["baseline"]` is the default. You can add `fiction` and `science` to repeat the probes on those checkpoints. Run sections 1?5 first; the main comparison does not need to run again.

Nine synthetic cases cover empty text, one character, whitespace/CRLF, multilingual Unicode, equal-length repeated/random ASCII, and exactly 255, 256, and 257 tokens at the default block size. The boundary texts are checked against the tokenizer before testing. Each `.leek` archive is read back from disk and the recovered bytes are compared directly with its synthetic input.

Results, timings, chart, and interpretation are exported to [docs/edge_cases/domain_gpu_lr_v1_block256/](docs/edge_cases/domain_gpu_lr_v1_block256/). The generated `discussion.md` explains measured archive overhead, predictability, and context-reset behavior, and distinguishes size expansion from recovery failure. The baseline run passed all nine exact-byte recovery checks. From equal 128-byte inputs, repeated ASCII used 6 payload bytes and seeded random ASCII used 103; full archives were 644 and 742 bytes because metadata dominates short inputs. All three context-boundary cases recovered exactly. These are synthetic robustness probes, not final held-out domain scores or comprehensive out-of-distribution evaluation.

### Troubleshooting

| Symptom                                              | Action                                                                                                        |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Transformers reports cached TensorFlow/JAX backends  | Restart the kernel and run backend settings before importing Transformers.                                    |
| NumPy/TensorFlow binary compatibility errors         | Use the isolated environment and notebook NumPy constraint; restart after installation.                       |
| Missing local checkpoint in comparison               | Complete both training searches; check `RUN_NAME`, manifest paths, and saved checkpoint weights.                                |
| Files save in unexpected folders                     | Check `Path.cwd()` and make `WORK_DIR` absolute if needed. All notebooks must resolve the same workspace. |
| Partial training output or mismatched saved settings | Choose a new run name, or move the partial output aside before restarting that domain.                        |
| Checkpoint/runtime mismatch while decoding           | Restore the checkpoint, tokenizer, and numerical environment used to encode the archive.                      |

## Video Links

- Demo video: **[TODO: insert direct video link]**.
- Technical walkthrough: **[TODO: insert direct video link]**.

No demo or technical walkthrough recording or direct link is present in the repository; `videos/assets/` contains supporting assets and assignment checklists. The demo should show input selection, archive creation, recovered text, and the results table. The technical walkthrough should explain the probability model, arithmetic coder, fine-tuning design, and evaluation assumptions.

## Evaluation

### Evidence and reproducibility

Results below come from saved notebook outputs and repository exports; they were not rerun for this documentation update. The current GPU study includes configuration, source revisions, split manifests, per-trial training histories, search tables, learning curves, and cross-domain validation in [docs/experiments/domain_gpu_lr_v1](docs/experiments/domain_gpu_lr_v1/). Large checkpoint weights are excluded from Git.

The latest Bronckhorst benchmark uses the selected `domain_gpu_lr_v1` checkpoints. Its exports are in [docs/comparisons/Bronckhorst_abe370154d5c_block256](docs/comparisons/Bronckhorst_abe370154d5c_block256/). The input is **11,295 bytes and 3,113 tokens**, with SHA-256 `abe370154d5c` as the recorded hash prefix. Earlier exports under `Bronckhorst_d5c278fdb3d5_block256/` use older checkpoints and different input bytes; treat them as a separate historical run.

### Baseline demonstration

The saved baseline output reconstructs its 212-byte, 39-token paragraph exactly:

| Measurement                          |      Saved result |
| ------------------------------------ | ----------------: |
| Original UTF-8                       |         212 bytes |
| Neural payload                       |          29 bytes |
| Metadata and framing                 |         709 bytes |
| Complete neural archive              |         738 bytes |
| gzip stream                          |         155 bytes |
| Shared model weights, excluded above | 269,060,552 bytes |
| Encode / decode                      | 2.155 s / 2.206 s |

The small payload does not make this a small complete archive: metadata causes expansion to about 3.48 times the input. The saved arithmetic-coder test reports **16 passing round trips**. Additional neural edge cases, context-reset checks, and corruption detection exist behind `RUN_NEURAL_CHECKS = False`; no passing output for those optional tests is supplied.

### Fine-tuning validation results

The current `domain_gpu_lr_v1` corpus contains 1,500,000 training tokens and 32,768 validation/test tokens per domain. Train/validation/test document counts are 5,375/109/110 for science and 370/8/8 for books; these are sampled subsets.

The six completed trials report the following best trained validation losses and training durations:

| Domain | Learning rate | Validation loss | Training seconds |
| ------ | ------------: | --------------: | ---------------: |
| Science | `2e-5` | **2.974939** | 1,845.85 |
| Science | `5e-5` | 2.976286 | 1,337.08 |
| Science | `1e-4` | 3.004629 | 1,124.69 |
| Books | `2e-5` | **3.058177** | 1,982.32 |
| Books | `5e-5` | 3.059615 | 687.86 |
| Books | `1e-4` | 3.074040 | 692.41 |

The selected checkpoints produce this cross-domain validation matrix:

| Model | Science validation loss | Books validation loss |
| ----- | ----------------------: | --------------------: |
| Base | 3.051494 | 3.194815 |
| Science specialist (`2e-5`) | **2.974942** | 3.215007 |
| Books specialist (`2e-5`) | 3.115986 | **3.058177** |

Loss is token-weighted next-token cross entropy in nats/token; lower is better. Selected within-domain perplexities are approximately **19.59** for science and **21.29** for books. Each specialist improves its own domain and regresses on the other. These validation subsets select checkpoints and learning rates; they are not final held-out test results. The small difference between science's trial loss and reloaded cross-domain loss reflects the separately recorded evaluations.

### Recorded Bronckhorst compression comparison

All neural rows process the same 11,295-byte, 3,113-token input and pass exact-byte recovery. The block size is 256 tokens. Both specialists are the validation-selected `2e-05` checkpoints. A full comparison rerun on December 4, 2026 verified recovery from all three saved `.leek` archives and passed all 16 arithmetic-coder round-trip checks; the measurements below come from that rerun.

| Predictor | Payload bytes | Full archive bytes | Payload reduction vs. base | Encode seconds | Decode seconds | Exact recovery |
| --------- | ------------: | -----------------: | -------------------------: | -------------: | -------------: | -------------- |
| Base | 1,842 | 2,484 | 0.00% | 172.01 | 170.58 | Yes |
| Books (`fiction`) | 1,786 | 2,427 | 3.04% | 172.00 | 177.53 | Yes |
| Science | 1,862 | 2,503 | -1.09% | 173.10 | 170.93 | Yes |
| gzip reference | N/A | 5,207 | N/A | 0.000774 | 0.000384 | Yes |

The books specialist has the smallest archive: 2,427 bytes versus the baseline's 2,484 bytes, a 2.29% reduction (3.04% for payload alone). Science produces a 2,503-byte archive, 0.76% larger than baseline. Improved domain-validation loss therefore does not guarantee improved compression on this particular input. All three neural archives are smaller than gzip under the assumption of a pre-shared model, but take substantially longer to encode and decode.

Model storage changes the conclusion: base weights are approximately 269.1 MB and each full float32 specialist is approximately 538.1 MB. Archive-plus-weights totals are 269,063,036 bytes for baseline, 538,092,835 for books, and 538,092,911 for science. These totals omit tokenizer and software distribution costs. For a single short file, shipping model weights overwhelms the archive savings.

### Metrics and timing interpretation

- **Payload bytes:** arithmetic-coded token data, including final padding.
- **Archive bytes:** payload plus format framing and JSON metadata.
- **Size ratio:** `archive_bytes / original_bytes`; smaller is better.
- **Saving (%):** `100 * (1 - archive_bytes / original_bytes)`; negative values mean expansion.
- **Bits per original byte:** `8 * compressed_bytes / original_bytes`, specifying payload or archive.
- **Payload reduction versus base (%):** `100 * (1 - specialist_payload / base_payload)`; positive values mean improvement.
- **Perplexity:** `exp(cross_entropy)` for loss expressed in nats/token.

Comparison timings include tokenization for encoding and parsing/reconstruction for decoding; model loading, checkpoint hashing, disk I/O, and the warmup pass are excluded. The baseline's internal encoding timer starts after tokenization, so its timing scope differs. Measurements are single runs without uncertainty estimates. The latest comparison runtime reports Windows AMD64, Python 3.12.10, PyTorch 2.14.1+cu130, Transformers 4.57.1, tokenizers 0.22.2, and NumPy 1.26.4; inference itself uses CPU.

### Completed evaluation and optional extensions

| Item                                                                   | Status                                                                  |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Additional held-out science/books test scores                               | Optional extension: cached test subsets have not been scored; validation and compression tests are complete.          |
| Multiple independent test documents per domain                         | Optional extension: the recorded compression benchmark uses one document. |
| Three-configuration hyperparameter study                               | Completed: three learning rates per domain; see the GPU study above.            |
| Repeated timing trials and variability                                 | Optional extension: existing timings are single-run measurements.                                                        |
| Hardware and training duration | Recorded training GPU: RTX 4070 Laptop GPU. Current workstation: Intel Core i7-12700H, 31.64 GiB usable RAM. Per-trial durations are reported above; VRAM capacity was not recorded.                                                        |
| Run exports and checkpoint availability | GPU study exports and source revisions are present; large weights require local generation or separate distribution.                                                        |
| Comparison chart or screenshots committed to the repository            | Comparison chart and separate science/books learning curves are present under `docs/`. |

Deduplication does not detect near duplicates or overlap with base-model pretraining. The held-out status of the default comparison document has not been established. PG-19 is not fiction-only, and no results support claims about all books, all scientific text, or large-scale deployment. Sequential CPU inference is slow; full-book comparisons can take substantial time. The archive format is experimental and depends on matched numerical behavior.

## Remaining submission work

Completed evaluation includes six learning-rate trials, within-domain and cross-domain validation, and actual compression/decompression with exact-byte recovery for all three models plus gzip. The additional experiments below are optional extensions, not a claim that these completed tests are missing.

- Add direct demo and technical-walkthrough video links above. Recordings need to show the working system and explain the design choices; supporting assets alone do not complete this requirement.
- Complete the editable `.docx` self-assessment with evidence pointers, student NetIDs, repository link, and each student's personal reflection. The requirements are summarized in `videos/assets/Self_Assessment_Essentials_and_Points.txt`; that checklist is not the completed assessment.
- Record where the two input texts were obtained and whether the comparison document overlaps the fine-tuning data. The team need not have written the source texts; this item concerns acquisition sources and redistribution permissions. Choose a license for the team's project code. The known source references and AI disclosure are now documented in `ATTRIBUTION.md`.
- For stronger evaluation, score the cached test subsets, compare multiple documents per domain, and repeat timing measurements. These require new experimental runs; the existing validation and single-document results cannot substitute for them. The repository checklists do not establish that every proposed evaluation extension is a mandatory submission item.
- Hardware documentation now includes the recorded training GPU, current workstation CPU and usable RAM, and training durations. VRAM capacity is not recorded; it is an optional reporting detail.

## Individual Contributions

Responsibilities were divided as follows:

| Team member     | Contributions                                                                                                |
| --------------- | ------------------------------------------------------------------------------------------------------------ |
| Paul Hletko     | Developed the initial baseline compression, fine-tuning, and comparison notebooks; selected SmolLM2-135M and sourced books for validation; established the initial workflow for token prediction, arithmetic-coded archives, and exact text recovery; implemented the original domain-training and three-model comparison functionality, including compressed-size measurements, runtime reporting, and a gzip reference, providing the foundation for the later GPU study and comparison updates. |
| Marcus McFadden | Rebuilt the fine-tuning notebook for CUDA GPU training with independent science/books learning-rate searches, validation-based checkpoint selection, and experiment exports; updated comparison with explicit input-file selection and automatic loading of selected checkpoints; debugged reproducibility and environment issues, executed training and the latest compression comparison, connected the React interface to a local Python job server for verified archive uploads/downloads and restoration, and maintained the README and dependency specifications.                                                                                     |

### AI assistance and source attribution

All three notebooks state that their implementation and explanatory text were generated with OpenAI ChatGPT/Codex. This README was also prepared with Codex assistance from the supplied project files. The contribution table above identifies the team members responsible for development, reproducibility debugging, execution, and documentation. See [ATTRIBUTION.md](ATTRIBUTION.md) for AI assistance, team responsibilities, source references, and the remaining provenance gaps.

Sources named in the notebooks include the SmolLM2-135M model, AllenAI peS2o, DeepMind PG-19, PyTorch, Transformers, Hugging Face Hub, NumPy, Requests, Matplotlib, and tqdm. The notebooks also cite Witten, Neal, and Cleary's *Arithmetic Coding for Data Compression* (1987), Deletang et al.'s *Language Modeling Is Compression*, and a 3Blue1Brown video as inspiration. Consult the source links and attribution notes in the notebooks; upstream licensing labels and source-text redistribution permissions need review before distribution. Project license and complete dataset/sample-text provenance: **[TODO]**.
