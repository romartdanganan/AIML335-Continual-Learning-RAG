# Continual learning and retrieval

Two experiments on how AI models remember, using 180 short passages about six made-up historical eras.

University coursework for AIML335, Victoria University of Wellington. The starter notebook and data came from the course.

**[Open the notebook](continual_learning.ipynb)** to see the code, results and discussion together.

## 1. Does a model forget old lessons when it learns new ones?

Yes, badly. A small classifier learned the eras two at a time. Without review, its accuracy on the first era fell from 96% to 3%. Mixing a few old examples into each new lesson fixed most of it:

| Training | Final accuracy | Average forgetting |
| :-- | --: | --: |
| No review | 0.411 | 0.521 |
| Review 3 old passages per era | 0.722 | 0.206 |
| Review 5 old passages per era | 0.794 | 0.124 |
| Review everything | **0.826** | **0.053** |

Reviewing 5 passages per era recovered 92% of the accuracy gained by reviewing everything, while storing about a quarter of the passages. Results are averaged over 5 seeds.

## 2. Can it look up what it doesn't know?

Mostly. Given a question, the search put the right passage first 86% of the time across all 180 passages. Splitting each passage in two raised that to 89%.

| Search | Right passage first | In the top 5 |
| :-- | --: | --: |
| Whole passages | 0.859 | 0.970 |
| Passages split in two | **0.885** | **0.991** |

A small language model running locally then answered 12 questions about the made-up eras. It answered correctly in the 9 cases where the search found the right passage. In 2 of the other 3, it gave a confident answer from the wrong passage.

## Requirements

- Python 3.10+
- Packages: `numpy`, `pandas`, `scikit-learn`, `openai` (used as an HTTP client against
  the local LM Studio server, not OpenAI's hosted API)
- [LM Studio](https://lmstudio.ai/) running locally with two models loaded:
  - An embedding model: `text-embedding-all-minilm-l6-v2-embedding` (any quantization,
    e.g. `@q4_k_s`)
  - A chat model: `llama-3.2-3b-instruct` (or another edge-class instruct model per the
    assignment brief, e.g. Qwen2.5 1.5B Instruct)
- The data files `passages.json`, `questions.json`, `baseline_questions.json` in
  `data/` (where `DATA_DIR` in the setup cell already points)

Install dependencies:
```
pip install numpy pandas scikit-learn openai
```

## Setup

1. Start LM Studio and load both models above. Confirm they're being served:
   ```
   curl http://localhost:1234/v1/models
   ```
2. Open `continual_learning.ipynb` and edit the setup cell near the top with
   your own model IDs, exactly as reported by the command above:
   ```python
   EMBED_MODEL_ID = "text-embedding-all-minilm-l6-v2-embedding@q4_k_s"
   CHAT_MODEL_ID = "llama-3.2-3b-instruct"
   ```
3. Confirm `DATA_DIR` points at the folder containing the three JSON data files.

## Running

Restart the kernel and run all cells top to bottom. Part 1 does not require the chat
model, only the embedding model. Part 2(c) requires both, and involves 36 local LLM calls
(3 conditions x 12 question pairs), so it is the slowest cell to run.

A fixed random seed (`SEED = 335`) is used throughout for reproducibility, in the
stratified train/test split, the replay buffer sampling, the MLP's weight
initialization, and the part 2(c) pair selection.

## Notes on design choices

- **Part 1 replay buffer sizes**: bounded replay was tested at 3 and 5 passages per
  earlier era (within the assignment's suggested 3 to 5 range).
- **Seed averaging**: Part 1's results are averaged over 5 seeds (335 to 339) using
  `average_over_seeds()` in the accuracy-matrix cell, per the notebook's optional
  "recommended" TODO, to reduce noise from any single train/test split or weight
  initialization.
- **Part 2 chunking**: each passage is split into 2 chunks at the nearest sentence
  boundary to its midpoint (not mid-sentence), rather than a fixed word count.
- **Part 2(c) sampling**: 2 matched real/fantasy pairs were sampled per era (12 total),
  chosen with `SEED` for reproducibility.

## AI tool use disclosure

Significant AI assistance (Claude) was used throughout this assignment for implementation
of the graded TODOs, interpretation of results, and drafting of the written discussions,
per written permission from the course lecturer (email on file, dated 24 July 2026)
extending the original AI-use policy to allow this, conditional on the student being able
to explain all code and results independently if asked.
