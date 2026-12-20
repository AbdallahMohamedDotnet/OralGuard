# HC3 English extract

Biyang Guo et al. (2023), [How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection](https://arxiv.org/abs/2301.07597). [Hello-SimpleAI / HC3 dataset card](https://huggingface.co/datasets/Hello-SimpleAI/HC3). Adapted under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) subject to any stricter upstream terms as stated by the authors. Preserve attribution and share alike. See [source terms](https://github.com/Hello-SimpleAI/chatgpt-comparison-detection#dataset-copyright).

| Original file | Raw questions | Kept pairs |
|---|---:|---:|
| [finance.jsonl](https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/finance.jsonl) | 3,933 | 3,911 |
| [open_qa.jsonl](https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/open_qa.jsonl) | 1,187 | 1,169 |

The downloader verifies SHA-256 digests, chooses the first valid answer per class, normalizes Unicode and whitespace, and skips entire pairs with empty fields, duplicate questions or repeated answers. The CSV records domain, one-based source line, question, answer text (transcript), and label. Label 0 means human and 1 means ChatGPT. Each has 5,080 examples. Read text fields as data, not spreadsheet formulas. Public answers may contain errors and dated opinions. This sample favors finance and a single generator. No speech was collected.

## Separate oral pilot

The header-only oral_exam_dataset.csv is a template. Obtain informed consent from adults before any recording. Explain purpose, withdrawal, access and deletion dates. Keep recordings encrypted and private. Use random IDs, no names or student identifiers. Use non-graded sessions with comparable microphones, topics and answer lengths. Counterbalance condition order. Each participant should use different prompts across conditions. Assign separate speaker cohorts and question banks for each partition to minimize exclusions. Review transcripts before labeling. Record language and generator/version for assisted responses. Leave ai_source blank for independent responses. Add an optional condition column with independent, read or paraphrased. Label independent 0 and both assisted conditions 1. Never mix these rows with HC3 or share private data or fitted oral artifacts in the submission.
