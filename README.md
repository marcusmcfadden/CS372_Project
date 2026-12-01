# Lossless Text Compression with SmolLM2 and Domain Fine-Tuning

This CS372 project uses SmolLM2-135M next-token predictions and integer arithmetic coding to compress UTF-8 text into binary archives and recover the original bytes. Three Jupyter notebooks demonstrate a base-model codec, train independent science and books specialists, and compare their actual compression results against one another and gzip.

## What it Does

The project investigates whether adapting a small language model to a text domain improves lossless compression. The baseline notebook downloads and saves the pretrained SmolLM2-135M model, converts its next-token probabilities into integer frequencies, and uses those frequencies to encode text into an `.nlac` archive. The fine-tuning notebook independently trains two copies of the same base model on scientific title/abstract records and older English books. The comparison notebook applies all three local checkpoints to the same input file, decodes each archive, verifies exact byte recovery, and reports payload size, full archive size, runtime, and model storage alongside a gzip reference. Saved outputs show improved validation loss for each specialist in its own domain, but neither specialist improves compression on the recorded Bronckhorst example.

### Project files

| File or directory                                                 | Purpose and current status                                                                                                                              |
| ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [baseline_compression.ipynb](notebooks/baseline_compression.ipynb) | Base-model download, arithmetic codec, archive construction, round-trip demonstration, and correctness checks.                                          |
| [finetuning.ipynb](notebooks/finetuning.ipynb)                     | Corpus preparation, independent full fine-tuning, checkpoint selection, learning curves, and cross-domain validation.                                   |
| [comparison.ipynb](notebooks/comparison.ipynb)                     | Local three-model comparison, exact-byte verification, gzip reference, and exported results.                                                            |
| `data/inputs/Bronckhorst.txt`                                     | Default comparison input. Source, domain, and held-out status: **[TODO]**.                                                                        |
| `data/inputs/Harry Potter and the Sorcerer's Stone.txt`           | Additional supplied text. No compression results for this file appear in the supplied notebook outputs. Provenance and permitted use: **[TODO]**. |
| `environment.yml`                                               | Conda environment specification with Python 3.11, dependency constraints, and backend settings.                                                                                              |
| `SETUP.md`                                                      | Windows environment, notebook kernel, and CUDA installation instructions.                                                                                                     |
| `ATTRIBUTION.md`                                                | Placeholder; complete assistance and source attribution: **[TODO]**.                                                                              |
| `data/`, `docs/`, `models/`, `src/`, `videos/`          | Contain corpus caches, experiment logs and charts, model configurations, and visual assets; implementation lives in the notebooks. Large model weights remain local.                                                               |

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

The first model and corpus downloads require internet access. Plan for several GB of disk and a few GB of available RAM/VRAM. The codec uses CPU inference; the current fine-tuning notebook requires a CUDA GPU. The recorded study used an NVIDIA GeForce RTX 4070 Laptop GPU with BF16, Python 3.12.10, and PyTorch 2.14.1+cu130. See [SETUP.md](SETUP.md) for CUDA installation instructions; RAM and VRAM capacity are not recorded.

After running a notebook's installation cell, restart its kernel before continuing. The notebooks set `USE_TORCH=1`, `USE_TF=0`, and `USE_FLAX=0` before Transformers imports to avoid unrelated TensorFlow/JAX backend conflicts. The comparison notebook's `%pip install` line is commented out; the environment command above supplies its dependencies.

### 2. Run the baseline codec

Open `baseline_compression.ipynb`, edit `TEXT_TO_COMPRESS`, and keep `OFFLINE = False` for the first download. Run the setup, model-loading, codec, compression, and decompression sections in order.

Defaults resolve paths from the repository root, including when Jupyter starts in `notebooks/`:

```text
models/SmolLM2-135M/
docs/outputs/message.nlac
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

The best trained validation checkpoint is saved even if it is worse than the base. Completed runs with matching settings are reused. For a new experiment, choose a new `RUN_NAME` and update comparison paths. Partial checkpoint directories are refused; optimizer state is not saved, so exact interrupted-training resume is unavailable. Test documents are cached but not scored by this notebook.

### 4. Compare models on a text file

Open `comparison.ipynb`. Set `TEXT_FILE` to a valid UTF-8 file and verify all three `MODEL_PATHS`. Defaults select `data/inputs/Bronckhorst.txt`, the base checkpoint, and the two older `domain_ft_v1` specialists. To evaluate the new study, set the `fiction` path to `models/domain_gpu_lr_v1_books_lr_2e-05` and the `science` path to `models/domain_gpu_lr_v1_science_lr_2e-05`. The label `fiction` in this notebook means the **books specialist**; it does not establish fiction-only training.

Run the notebook in order after dependencies are installed. No model download or training occurs here. It loads one local model at a time, checks matching tokenization and vocabularies, compresses the complete input, decodes from disk, and accepts results only after exact recovery. Reading bytes before UTF-8 decoding preserves BOMs and CRLF line endings. Invalid UTF-8 fails explicitly.

Outputs are saved under `docs/comparisons/<safe-name>_<hash-prefix>_block256/`:

| Output                                                | Contents                                                               |
| ----------------------------------------------------- | ---------------------------------------------------------------------- |
| `baseline.nlac`, `fiction.nlac`, `science.nlac` | Model-specific binary archives.                                        |
| `<model>_recovered.txt`                             | Reconstructed UTF-8 bytes for each model.                              |
| `comparison.csv`                                    | Tabular metrics.                                                       |
| `comparison.json`                                   | Results, input hash, model identities, runtime, and gzip measurements. |
| `comparison.png`                                    | Size and timing visualization.                                         |
| `reference.txt.gz`                                  | Verified gzip reference stream.                                        |

Rerunning the same output directory replaces result files. Start with a few hundred words: decoding requires one sequential neural prediction per token, and the file is never silently truncated. The optional `RUN_INDEPENDENT_DECODE` cell demonstrates decoding without the source text or comparison results.

### Troubleshooting

| Symptom                                              | Action                                                                                                        |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Transformers reports cached TensorFlow/JAX backends  | Restart the kernel and run backend settings before importing Transformers.                                    |
| NumPy/TensorFlow binary compatibility errors         | Use the isolated environment and notebook NumPy constraint; restart after installation.                       |
| Missing local checkpoint in comparison               | Complete baseline download and both training runs, or correct `MODEL_PATHS`.                                |
| Files save in unexpected folders                     | Check `Path.cwd()` and make `WORK_DIR` absolute if needed. All notebooks must resolve the same workspace. |
| Partial training output or mismatched saved settings | Choose a new run name, or move the partial output aside before restarting that domain.                        |
| Checkpoint/runtime mismatch while decoding           | Restore the checkpoint, tokenizer, and numerical environment used to encode the archive.                      |

## Video Links

- Demo video: **[TODO: insert direct video link]**.
- Technical walkthrough: **[TODO: insert direct video link]**.

No video files or links were supplied. The demo should show input selection, archive creation, recovered text, and the results table. The technical walkthrough should explain the probability model, arithmetic coder, fine-tuning design, and evaluation assumptions.

## Evaluation

### Evidence and reproducibility

Results below come from saved notebook outputs and repository exports; they were not rerun for this documentation update. The current GPU study includes configuration, source revisions, split manifests, per-trial training histories, search tables, learning curves, and cross-domain validation in [docs/experiments/domain_gpu_lr_v1](docs/experiments/domain_gpu_lr_v1/). Large checkpoint weights are excluded from Git.

The Bronckhorst compression benchmark below belongs to the earlier `domain_ft_v1` models, rather than the newly selected GPU checkpoints. Its exports are in [docs/comparisons/Bronckhorst_d5c278fdb3d5_block256](docs/comparisons/Bronckhorst_d5c278fdb3d5_block256/). The recorded input is **11,091 bytes and 2,970 tokens**; preserve the exported input hash when reproducing that benchmark.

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

All neural rows process the same recorded 11,091-byte input and pass exact-byte recovery. The default block size is 256 tokens.

| Predictor           |   Payload bytes | Full archive bytes | Payload reduction vs. base |                      Encode seconds |                      Decode seconds | Exact recovery |
| ------------------- | --------------: | -----------------: | -------------------------: | ----------------------------------: | ----------------------------------: | -------------- |
| Base                | **1,790** |    **2,430** |                      0.00% |                              165.81 |                              165.93 | Yes            |
| Books (`fiction`) |           1,806 |              2,445 |                     -0.89% |                              169.44 |                              169.83 | Yes            |
| Science             |           1,803 |              2,442 |                     -0.73% |                              169.87 |                              169.72 | Yes            |
| gzip reference      |             N/A |              5,141 |                        N/A | [TODO: exported timing unavailable] | [TODO: exported timing unavailable] | Yes            |

Example saved console output:

```text
PASS: exact recovery; payload 1,790 bytes; archive 2,430 bytes
PASS: exact recovery; payload 1,806 bytes; archive 2,445 bytes
PASS: exact recovery; payload 1,803 bytes; archive 2,442 bytes
gzip full stream: 5,141 bytes (verified)
```

The base produces the smallest neural archive for this input. All three neural archives are smaller than the recorded gzip stream under the assumption of a pre-shared model. Improved domain-validation loss therefore does not establish improved compression on this particular input.

Model storage changes the conclusion: saved base weights are approximately 269.1 MB and each full float32 specialist is approximately 538.1 MB. The recorded archive-plus-weights totals are 269,062,982 bytes for the base, 538,092,853 for books, and 538,092,850 for science. These totals still omit tokenizer and software distribution costs. For a single short file, shipping model weights overwhelms the archive savings.

### Metrics and timing interpretation

- **Payload bytes:** arithmetic-coded token data, including final padding.
- **Archive bytes:** payload plus format framing and JSON metadata.
- **Size ratio:** `archive_bytes / original_bytes`; smaller is better.
- **Saving (%):** `100 * (1 - archive_bytes / original_bytes)`; negative values mean expansion.
- **Bits per original byte:** `8 * compressed_bytes / original_bytes`, specifying payload or archive.
- **Payload reduction versus base (%):** `100 * (1 - specialist_payload / base_payload)`; positive values mean improvement.
- **Perplexity:** `exp(cross_entropy)` for loss expressed in nats/token.

Comparison timings include tokenization for encoding and parsing/reconstruction for decoding; model loading, checkpoint hashing, disk I/O, and the warmup pass are excluded. The baseline's internal encoding timer starts after tokenization, so its timing scope differs. Measurements are single runs without uncertainty estimates. The saved inference runtime reports Linux x86_64, Python 3.11.5, PyTorch 2.14.1+cu130, Transformers 4.57.1, tokenizers 0.22.2, and NumPy 1.26.4; inference itself uses CPU.

### Missing evaluation and remaining limitations

| Item                                                                   | Status                                                                  |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| Final held-out science/books test scores                               | **[TODO: score cached test subsets and report results]**          |
| Multiple independent test documents per domain                         | **[TODO: supply representative documents and aggregate results]** |
| Three-configuration hyperparameter study                               | Completed: three learning rates per domain; see the GPU study above.            |
| Repeated timing trials and variability                                 | **[TODO]**                                                        |
| Hardware and training duration | GPU model and per-trial durations recorded above; CPU model and RAM/VRAM capacity remain **[TODO]**                                                        |
| Run exports and checkpoint availability | GPU study exports and source revisions are present; large weights require local generation or separate distribution.                                                        |
| Comparison chart or screenshots committed to the repository            | Comparison chart and separate science/books learning curves are present under `docs/`. |

Deduplication does not detect near duplicates or overlap with base-model pretraining. The held-out status of the default comparison document has not been established. PG-19 is not fiction-only, and no results support claims about all books, all scientific text, or large-scale deployment. Sequential CPU inference is slow; full-book comparisons can take substantial time. The archive format is experimental and depends on matched numerical behavior.

## Individual Contributions

Responsibilities were divided as follows:

| Team member     | Contributions                                                                                                |
| --------------- | ------------------------------------------------------------------------------------------------------------ |
| Paul Hletko     | Developed the initial baseline compression, comparison, and fine-tuning notebooks; selected the pretrained model and sourced the books used for validation. |
| Marcus McFadden | Debugged reproducibility and environment issues; executed the notebooks and fine-tuning experiments; prepared and uploaded the README and dependency specifications.                                                                                     |

### AI assistance and source attribution

All three notebooks state that their implementation and explanatory text were generated with OpenAI ChatGPT/Codex. This README was also prepared with Codex assistance from the supplied project files. The contribution table above identifies the team members responsible for development, reproducibility debugging, execution, and documentation. `ATTRIBUTION.md` still needs the complete project attribution record.

Sources named in the notebooks include the SmolLM2-135M model, AllenAI peS2o, DeepMind PG-19, PyTorch, Transformers, Hugging Face Hub, NumPy, Requests, Matplotlib, and tqdm. The notebooks also cite Witten, Neal, and Cleary's *Arithmetic Coding for Data Compression* (1987), Deletang et al.'s *Language Modeling Is Compression*, and a 3Blue1Brown video as inspiration. Consult the source links and attribution notes in the notebooks; upstream licensing labels and source-text redistribution permissions need review before distribution. Project license and complete dataset/sample-text provenance: **[TODO]**.
