# Qwen3 GRPO Reasoning Fine-Tuning for Structured Extraction

A reinforcement learning fine-tuning pipeline using **Group Relative Policy Optimization (GRPO)** to train **Qwen3** on structured JSON invoice extraction with deterministic, verifiable rewards—complete with training/evaluation datasets and base-vs-tuned benchmark visualizations.

---

## Key Capabilities

- **Verifiable Reward Functions:** Scores model rollouts directly on JSON validity, schema conformance, and field-level extraction accuracy—no separate reward model required.
- **GRPO Policy Optimization:** Samples multiple completions per prompt, computes group-relative advantages, and updates Qwen3 to reason reliably into strict JSON outputs.
- **Curated Datasets Included:** Ships with `train_prompts.jsonl`, `eval_prompts.jsonl`, and raw `invoices.txt` samples.
- **Benchmarking:** Includes `eval_chart.png` comparing base Qwen3 vs. GRPO-tuned performance on held-out extraction prompts.

---

## How It Works

```
Raw Invoices (invoices.txt) ──▶ Prompt Datasets (train_prompts.jsonl / eval_prompts.jsonl)
                                          │
                                          ▼
Qwen3 Base Model ──▶ Group Rollouts (G completions) ──▶ Verifiable JSON Reward ──▶ GRPO Update ──▶ Tuned Model
```

1. **Dataset Preparation:** Pairs raw invoice text with structured extraction prompts in JSONL format.
2. **Rollout & Reward Scoring (`grpo_json_extraction.ipynb`):** Generates multiple candidate JSON responses per invoice and assigns deterministic rewards for valid JSON syntax and accurate field extraction.
3. **Evaluation:** Benchmarks the GRPO-tuned checkpoint against the base model on `eval_prompts.jsonl`.

---

## Project Structure

```text
07_grpo_qwen3_finetuning/
├── grpo_json_extraction.ipynb   # End-to-end GRPO training & evaluation notebook
├── train_prompts.jsonl          # Training prompt dataset
├── eval_prompts.jsonl           # Held-out evaluation prompt dataset
├── invoices.txt                 # Sample invoice corpus
├── eval_chart.png               # Base vs. GRPO-tuned accuracy comparison chart
├── agent-skill/                 # Reusable agent skill definitions
└── .env.example                 # Environment configuration template
```

---

## Quickstart

### 1. Configure Environment

Copy `.env.example` to `.env` and add any required HuggingFace / Weights & Biases tokens.

### 2. Run the Training & Evaluation Notebook

```bash
jupyter notebook grpo_json_extraction.ipynb
```

> **Hardware Note:** Recommended to run on a CUDA GPU (16 GB+ VRAM) for Qwen3 LoRA/GRPO rollouts.

---

## Tech Stack

- **Model & RL:** Qwen3, GRPO (Group Relative Policy Optimization), PyTorch, Transformers, TRL / Unsloth
- **Evaluation & Data:** JSONL datasets, Matplotlib (`eval_chart.png`)

---

## Author

- **Ayush Rathi** (M.Sc. Data Science, Manipal Academy of Higher Education)
- **GitHub:** [@Ayush-Rathi85](https://github.com/Ayush-Rathi85) · **LinkedIn:** [ayush-rathi04](https://www.linkedin.com/in/ayush-rathi04) · **Kaggle:** [ayushrathi47](https://www.kaggle.com/ayushrathi47)
