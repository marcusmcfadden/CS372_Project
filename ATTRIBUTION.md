# Attribution

## Project authors and responsibilities

Paul Hletko developed the initial baseline compression, fine-tuning, and comparison notebooks, selected SmolLM2-135M, and sourced books for validation. The initial notebooks established the model-based arithmetic codec, round-trip recovery, domain-training workflow, and compression comparison.

Marcus McFadden rebuilt fine-tuning for the CUDA GPU learning-rate study, ran the experiments, and updated comparison with explicit input-file selection and automatic loading of validation-selected checkpoints. Marcus also worked on environment/reproducibility issues and maintained setup and project documentation. See README.md for the contribution table and recorded results.

## AI assistance

All three working notebooks disclose that their implementation and explanatory text were generated with OpenAI ChatGPT/Codex for CS372 Project. Codex also assisted with the fine-tuning rebuild, comparison settings changes, diagnosis of missing checkpoint weights, interpretation of saved results, the edge-case analysis, and README and attribution updates. Codex also extracted the unchanged notebook codec into `src/codec.py`, implemented the local Python job server and launcher, connected the React UI to uploads/status/downloads, and added real-model HTTP integration checks. The UI concept was supplied by Marcus. Human authors directed the work and ran the recorded training and comparison experiments. AI assistance does not replace the authors' responsibility to review and understand the implementation.

This record is based on notebook disclosures, local project artifacts, and the authors' account of their work. It does not claim a complete prompt history or independently verified line-by-line authorship.

## Model, datasets, and source text

The following references are recorded in the project's notebooks; license labels here reflect those notebook disclosures, rather than a new licensing review.

- **Base model and tokenizer:** Hugging Face SmolLM team's [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M). The notebooks identify Apache 2.0. Base weights and full fine-tuned weights remain local and are excluded from Git.
- **Science corpus:** Allen Institute for AI's [peS2o](https://huggingface.co/datasets/allenai/peS2o), Soldaini and Lo (2023); v2 `s2ag` title/abstract records. The notebook records ODC-By and notes that underlying-content terms also apply. Local source revisions and split manifests are stored with the experiment data.
- **Books corpus:** DeepMind's [PG-19](https://github.com/google-deepmind/pg19), associated with Rae et al., *Compressive Transformers for Long-Range Sequence Modelling* (2019). The notebook records Apache 2.0 for the dataset. PG-19 contains fiction and nonfiction; dataset labels do not establish the redistribution status of every source text.
- **Default compression input:** `data/inputs/Bronckhorst.txt` identifies itself as Rudyard Kipling's *The Bronckhorst Divorce-Case*, with an original-publication line naming the *Civil and Military Gazette*, 26 September 1884. This establishes the file's stated author/title and fiction domain. The exact download/edition source and overlap with fine-tuning or base-model pretraining have not been established.
- **Additional input:** `data/inputs/Harry Potter and the Sorcerer's Stone.txt`. Its acquisition source and permitted use are not recorded. No permission to redistribute this text is asserted here.

## Algorithms and research inspiration

- Witten, Neal, and Cleary (1987), [*Arithmetic Coding for Data Compression*](https://doi.org/10.1145/214762.214771). The baseline notebook describes its coder as a newly AI-generated implementation of standard interval coding, rather than code copied from the paper or an external repository. Comparison reuses the project's earlier coder.
- [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668), cited in the baseline notebook as research context.
- [3Blue1Brown video](https://www.youtube.com/watch?v=qbsb9DpdZ6s), identified by the baseline notebook as project inspiration.

## Software

The notebooks use [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), Hugging Face [Tokenizers](https://github.com/huggingface/tokenizers) and [Hub](https://huggingface.co/docs/huggingface_hub/), [NumPy](https://numpy.org/), [Requests](https://requests.readthedocs.io/), [Matplotlib](https://matplotlib.org/), and [tqdm](https://github.com/tqdm/tqdm), plus Python's standard library. Dependency specifications are in `requirements.txt` and `environment.yml`; saved reports record runtime versions. Dependencies retain their respective upstream licenses.

## Remaining source and project details

- Exact acquisition sources/editions and permitted redistribution of the supplied input texts. Paul and Marcus are project contributors, not the authors of those texts; the missing detail is where the copies came from.
- Provenance and any applicable attribution for supporting visual assets under `videos/assets/`.
- Any additional external code, media, or assistance not recorded by the notebooks or this conversation.
- The team's chosen project license. This document does not grant a license to third-party materials.
