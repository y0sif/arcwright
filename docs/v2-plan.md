# Arcwright v2 Fine-Tuning Plan

**Created**: 2026-04-07
**Goal**: Beat Qwen 2.5 Coder 7B (3.53) and approach Qwen 3 8B (4.63) on RustWebBench-15

## Current State (v1)

- **Model**: Gemma 4 E4B-it (QLoRA, r=16, alpha=16, dropout=0, 2 epochs)
- **Score**: 3.05/10 avg (regressed from base Gemma 3N at 3.44)
- **Training loss**: 0.77 | **Eval loss**: 0.79-0.80 (close gap = undertrained, not overfitting)
- **Dataset**: 3,525 pairs (Leptos 2,034 / Axum 715 / Rig 776) -- imbalanced
- **Key weaknesses**: Crate knowledge (2.13), correctness (2.40), idiomatic Rust (2.40)

## Targets

| Model | RustWebBench-15 | Status |
|-------|----------------|--------|
| Llama 3.1 8B | 1.97 | Already beaten |
| **Arcwright E4B v1** | **3.05** | Current |
| Gemma 3N E4B (base) | 3.44 | Must beat (regression fix) |
| Qwen 2.5 Coder 7B | 3.53 | **v2 target** |
| Qwen 3 8B | 4.63 | Stretch goal |
| Qwen 3 Coder 30B-A3B | 5.75 | 26B-A4B target |

## Two Training Tracks

### Track A: Gemma 4 E4B-it (lightweight, fast iteration)
- **Continue training** v1 checkpoint with more epochs (quick test)
- **Retrain from scratch** with improved hyperparams + dataset
- Runs on Colab L4 easily (batch_size=4, ~30-60 min/run)
- 4-bit GGUF runs on **any 8GB GPU** locally (RTX 3060, 4060, etc.)
- Goal: Beat Qwen 2.5 Coder 7B (3.53)

### Track B: Gemma 4 26B-A4B-it (higher ceiling)
- 77.1% LiveCodeBench vs E4B's 52% -- much stronger base
- MoE: 26B total, only 3.8B active per token (fast inference)
- **Must use 16-bit LoRA** (not QLoRA -- MoE + 4-bit interacts poorly)
- Colab L4: batch_size=1, grad_accum=8, max_seq_len=1024
- 4-bit GGUF runs on **RTX 4090/3090** (14-16 GB) locally
- Goal: Beat Qwen 3 Coder 30B-A3B (5.75)

### Local Inference VRAM Comparison

| Model | FP16 | 8-bit | 4-bit GGUF |
|-------|------|-------|------------|
| Gemma 4 E4B | 16 GB | 8 GB | 5-6 GB |
| Gemma 4 26B-A4B | 52 GB | 26 GB | 14-16 GB |
| Qwen 2.5 Coder 7B | 15 GB | 8 GB | 5-6 GB |
| Qwen 3 Coder 30B-A3B | 60 GB | 30 GB | 17-18 GB |

---

## Step-by-Step Plan

### Phase 1: Dataset Improvements

**Decision**: Skip general Rust data. Framework-specific data already covers Rust fundamentals
(ownership, traits, async, error handling) in context. The 26B-A4B already knows Rust deeply
(77.1% LiveCodeBench). Catastrophic forgetting will be addressed via hyperparams (dropout, weight decay).

#### Step 1: Generate More Axum & Rig Pairs -- DONE
- [x] Created `prepare_unused_batches.py` to select only unused chunks
- [x] Generated 623 new Axum pairs + 1,300 new Rig pairs via Haiku 4.5 sub-agents
- [x] Used `batches_v2/` directory to avoid overwriting original batches

#### Step 2: Validate & Rebuild Combined Dataset -- DONE
- [x] Ran `quality_filter.py` on all data (quality + exact + near dedup)
- [x] Final validated: Leptos 2,034 / Axum 1,153 / Rig 1,527 = **4,714 total**
- [x] Rebuilt combined_train.jsonl (4,242) and combined_test.jsonl (472)
- [x] Train distribution: Leptos 42.8% / Axum 24.6% / Rig 32.6% (much more balanced)

### Phase 2: Training Notebooks

#### Step 4: Update E4B Training Notebook -- DONE
- [x] Fixed model to `unsloth/gemma-4-E4B-it`
- [x] Applied v2 hyperparameters (r=32, alpha=32, dropout=0.1, 4 epochs, etc.)
- [x] Added data validation cell (tokenizer config, token length distribution)
- [x] Added bf16 assertion (fails gracefully if Colab gives T4)
- [x] Configured for Google Colab Pro with Google Drive persistence

#### Step 5: Create 26B-A4B Training Notebook -- DONE
- [x] Created `notebooks/training/arcwright_26b_finetune.ipynb`
- [x] 16-bit LoRA (load_in_4bit=False) — required for MoE
- [x] Conservative config: batch=1, grad_accum=8, r=16, 3 epochs
- [x] OOM notes in header (reduce seq_len to 768 if needed)

#### Step 6: Update Continue-Training Notebook
- [ ] Ensure it loads v1 checkpoint correctly
- [ ] Use lower LR (5e-5) for continued training
- [ ] Add 2-4 more epochs from v1 checkpoint
- [ ] Quick experiment to see if more epochs alone improve v1

### Phase 3: Training Runs

#### Step 7: Quick Wins (Continue Training v1)
- [ ] Run continue-training notebook on v1 E4B checkpoint
- [ ] 2-4 more epochs with LR=5e-5
- [ ] Evaluate -- does more training alone help?
- [ ] This tells us how much was undertrained vs dataset issues

#### Step 8: E4B v2 Full Retrain
- [ ] Train E4B from scratch with improved dataset + hyperparams
- [ ] Monitor train/eval loss gap (stop if eval loss diverges)
- [ ] Save best checkpoint based on eval loss
- [ ] Evaluate on RustWebBench-15

#### Step 9: 26B-A4B Training
- [ ] Train 26B-A4B with 16-bit LoRA on improved dataset
- [ ] Tighter epoch budget (3 epochs, ~2-3 hrs per run)
- [ ] Evaluate on RustWebBench-15

### Phase 4: Evaluation & Benchmarking

#### Step 10: Enhanced Evaluation
- [ ] Re-run RustWebBench-15 on all v2 models (ensure bf16 inference)
- [ ] Run **MultiPL-E** (Rust subset of HumanEval) -- standard code benchmark with Rust support
- [ ] Run **BigCodeBench** for practical coding task evaluation
- [ ] Try **LiveCodeBench** self-eval (open-source, pip-installable)
- [ ] Compare v2 results against all baselines

#### Step 11: Export & Publish
- [ ] Export best model(s) to GGUF (multiple quant levels)
- [ ] Upload to HuggingFace with updated model card
- [ ] Upload improved datasets to HuggingFace
- [ ] Include benchmark results in model card

---

## Colab Pro Budget (100 compute units)

| Run | GPU | Est. Time | Est. Units | Purpose |
|-----|-----|-----------|------------|---------|
| Continue v1 | L4 | 30 min | 2 | Quick test: more epochs |
| E4B v2 (attempt 1) | L4 | 60 min | 4 | Full retrain |
| E4B v2 (attempt 2) | L4 | 60 min | 4 | Hyperparams tweak |
| 26B-A4B (attempt 1) | L4 | 2-3 hrs | 10 | First 26B run |
| 26B-A4B (attempt 2) | L4 | 2-3 hrs | 10 | Tweaked run |
| Evaluation runs | L4 | 1-2 hrs | 6 | Benchmark all models |
| **Buffer** | - | - | **~64** | Additional experiments |

---

## Key Decisions

1. **E4B vs 26B-A4B**: Train both, compare. E4B is more accessible (8GB local), 26B-A4B has higher ceiling (needs 16GB+ local)
2. **LoRA vs QLoRA**: QLoRA for E4B, 16-bit LoRA for 26B-A4B (mandatory for MoE)
3. **DoRA**: Try on E4B as an upgrade over standard LoRA (minimal VRAM overhead)
4. **Dataset size**: Grow from 3.5K to ~5-6K with general Rust + more Axum/Rig
5. **Catastrophic forgetting prevention**: General Rust data + weight decay + dropout
