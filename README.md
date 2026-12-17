# Forgetting Lab

A hands-on study of **catastrophic forgetting**: what happens when a neural network learns tasks one after another, which methods prevent it, and whether large language models forget in the same way as small networks.

Everything is implemented from scratch in PyTorch and runs on a free Kaggle GPU.

## Highlights

- **Replay is the only classic method that works in class-incremental learning.** EWC and LwF keep task-incremental accuracy high (95% / 92% on Split MNIST) but stay near the fine-tuning baseline (about 20%) when the model is not told the task.
- **Generated samples can almost replace stored data.** Generative replay with a small VAE reaches 86.6% on Split MNIST without storing a single real image, close to replay with 500 stored images (87.7%), once the generated samples are filtered in a class-balanced way.
- **Vague generated samples hold the weakest memories.** Discarding uncertain samples made forgetting worse, because the classes that are fading are exactly the ones the model is unsure about.
- **A small LLM mostly hides what it "forgets".** After sequential fine-tuning on Split DBpedia, a per-label bias shift recovers class-incremental accuracy from 60% to 97% (LoRA) and from 48% to 90% (full fine-tuning). The same diagnostic barely helps an MLP on Split MNIST (19% to 23%), whose knowledge is genuinely erased.

## Repository structure

```
forgetting-lab/
├── README.md
├── research_log.md
├── forgetting-lab.ipynb                     # Phase 1 + Phase 2 on Split MNIST
├── forgetting-lab-cifar100.ipynb            # Phase 2 on Split CIFAR-100
├── forgetting-lab-generative-replay.ipynb   # Phase 3A
├── forgetting-lab-llm.ipynb                 # Phase 3B
└── results/                                 # figures and raw numbers (JSON)
```

## Background: three continual learning scenarios

Following van de Ven, Tuytelaars & Tolias (2022), every experiment is evaluated in the scenarios below.

| Scenario | At test time the model must... |
|---|---|
| Task-incremental (Task-IL) | solve the task it is told it is facing |
| Domain-incremental (Domain-IL) | solve the same kind of problem without being told the context |
| Class-incremental (Class-IL) | choose among all classes seen so far, without being told the task |

Results are summarised with the accuracy matrix `R[i][j]` (accuracy on task *j* after training task *i*) and the **average accuracy** after the last task. Unless stated otherwise, numbers are mean ± std over several seeds.

---

## Phase 1: Watching a network forget (Split MNIST)

**Setup.** MLP (784-256-64), Adam, 1 epoch per task, 5 tasks of 2 digits each, plain fine-tuning, 5 seeds.

| Scenario | Average accuracy after task 5 |
|---|---|
| Task-IL | 68.3 ± 5.9% |
| Domain-IL | 56.0 ± 1.9% |
| Class-IL | 19.5 ± 0.1% |
| Joint training (upper bound) | ~97.7% |

![Phase 1 heatmaps](results/scenarios_heatmap.png)

**Findings**
- In class-IL every old task drops to 0% as soon as the next task is trained. The model only predicts the classes of the most recent task (recency bias).
- The same trained model scores about three times higher in task-IL than in class-IL: the difficulty comes from choosing between tasks, not from learning each task.
- With a single seed, task-IL and domain-IL looked equal (59.9% vs 60.1%). Five seeds showed a clear gap, matching the ranking reported by van de Ven et al. (task > domain > class).

---

## Phase 2: Fighting forgetting with EWC, replay and LwF

### Split MNIST (5 seeds)

| Method | What it stores | Class-IL | Task-IL |
|---|---|---|---|
| Fine-tuning | nothing | 19.5 ± 0.0 | 60.3 ± 7.4 |
| EWC (λ = 10⁷) | weights + Fisher information | 19.9 ± 0.6 | 94.7 ± 1.4 |
| LwF (α = 10) | previous model | 19.6 ± 0.2 | 91.6 ± 4.6 |
| Experience replay | 100 images per task | **84.9 ± 0.3** | **98.3 ± 0.1** |
| Joint training | all data | 97.6 | |

![Split MNIST methods](results/methods_comparison.png)

**How much memory does replay need?** (class-IL, 3 seeds)

| Images per task | 10 | 50 | 100 | 500 | 1000 |
|---|---|---|---|---|---|
| Accuracy | 52.0 ± 2.0 | 78.5 ± 1.6 | 85.9 ± 0.3 | 92.1 ± 0.5 | 93.6 ± 0.1 |

![Replay buffer size](results/replay_buffer_size.png)

**Findings**
- Regularisation methods protect knowledge within a task but cannot teach the model to separate classes that were never seen together (e.g. "1" vs "2"). Replay can, because old and new classes appear in the same batch. This matches van de Ven et al. (EWC class-IL 20.6%, ER 88.8% with 100 samples per class).
- Ten stored images per task already lift class-IL from 19.5% to 52%, with strongly diminishing returns after that.

### Split CIFAR-100 (10 tasks x 10 classes, small CNN, 3 seeds)

| Method | Class-IL | Task-IL |
|---|---|---|
| Fine-tuning | 5.6 ± 0.1 | 14.6 ± 0.8 |
| EWC (λ = 10⁶) | 5.5 ± 0.3 | 21.4 ± 3.5 |
| LwF (α = 10) | 6.7 ± 0.1 | 49.1 ± 1.6 |
| Replay (100 per task) | 9.3 ± 0.8 | 40.4 ± 1.6 |
| Replay (500 per task) | **16.7 ± 1.1** | **52.2 ± 1.9** |
| Joint training (class-IL upper bound) | 40.7 | |

All methods trained with gradient clipping (max norm 1.0), 5 epochs per task. Chance level is 1% for class-IL and 10% for task-IL. λ and α were picked with a single-seed sweep, which turned out to be noisy (EWC task-IL ranged from 17% to 28% across λ = 10⁵–10⁷ in a re-run), so EWC may be under-tuned.

![Split CIFAR-100 methods](results/cifar100_methods_comparison_clip.png)

**Findings**
- The Split MNIST picture holds on a much harder benchmark: replay is the only method clearly above fine-tuning in class-IL, and more memory helps (9.3% → 16.7%). In task-IL, LwF (49.1%) beats replay with 100 images (40.4%), the opposite ranking to EWC vs. LwF on MNIST.
- Everything is far below the joint upper bound (40.7%), which is itself low for a small CNN without data augmentation.
- **A debugging story** (from exploratory runs, not part of the final notebook). Without gradient clipping, replay looked no better than fine-tuning (~3% class-IL) with very large error bars. The accuracy matrix showed why: in some runs the model *collapsed*, scoring at chance even on the task it had just learned. The loss spike at the start of each new task was destroying the network. With gradient clipping the collapse disappeared and replay's class-IL accuracy rose about five-fold, while EWC barely changed.
- The lesson: a low average can mean a weak method *or* broken training. Only the full accuracy matrix tells them apart.

---

## Phase 3A: Generative replay (Split MNIST)

**Question.** Can a model "dream" its old tasks with a generator (a VAE) instead of storing real images, and how good do the dreams need to be?

A separate classifier trained on all of MNIST is used as a **judge** to measure how recognizable the generated samples are. It is used for evaluation only, never for training.

| Method | Class-IL (3 seeds) |
|---|---|
| Fine-tuning | 19.4 ± 0.1 |
| Replay, 500 real images | **87.7 ± 0.4** |
| Generative replay (VAE, labels from the previous classifier) | 85.2 ± 0.7 |
| Conditional VAE, labels = requested class | 62.6 ± 0.6 |
| Conditional VAE, labels from the previous classifier | 83.8 ± 0.9 |
| Filter: keep confident samples (classifier only) | 80.4 ± 2.2 |
| Filter: keep confident samples (classifier and generator) | 82.0 ± 2.1 |
| **Class-balanced filtering** | **86.6 ± 0.3** |

![Generative replay methods](results/phase3a_methods.png)
![The photocopy effect](results/phase3a_photocopy_effect.png)

**Findings**
1. **Generated samples nearly match stored data.** Class-balanced filtering reaches about 99% of real replay without storing any real image.
2. **The photocopy effect.** The generator must replay its own samples to keep remembering, so later dreams are copies of copies. The share of recognizable samples drops from 38% after task 1 to about 20% after task 4.
3. **A hypothesis that did not hold.** Digits the generator rarely dreamed about were *not* the ones forgotten most; task age explained per-digit accuracy better.
4. **Labels must match what the image shows, not what was requested.** The conditional VAE produced the requested digit only 30–40% of the time, so using the requested label as ground truth injected massive label noise (62.6% vs 83.8%).
5. **Vague dreams hold the weakest memories.** Keeping only the samples the old classifier is sure about made forgetting worse, mostly for the oldest digits (digit 0: 73% → 41%), because fading classes are exactly the uncertain ones.
6. **Clean dreams help when coverage is kept balanced.** Selecting the most confident samples *per class* gave the best result and slowed the photocopy effect.

**Caveat.** The VAE (~650k parameters, ~2.6 MB) is larger than 500 stored MNIST images (~0.4 MB). On MNIST the benefit of generative replay is privacy (no raw data is kept), not memory.

---

## Phase 3B: Does an LLM forget like a small network?

**Model.** Qwen2.5-0.5B-Instruct, fine-tuned with LoRA (0.44% of the weights) or full fine-tuning.

### 1. Zero-shot: format vs. knowledge

| Task | Strict (answer starts with the label) | Lenient (label appears anywhere) |
|---|---|---|
| Sentiment (SST-2) | 75.0% | 81.0% |
| Topic (AG News) | 54.5% | 55.5% |
| Arithmetic (two-digit addition) | 0.0% | 94.5% |

The base model can add (it answers "The sum of 58 and 21 is 79"), it just uses the wrong format. Topic errors are a label-vocabulary mismatch ("Politics" for *world*).

### 2. Tasks with different prompt formats barely interfere

Sequential LoRA on sentiment → topic → arithmetic: sentiment drops only from 90% to 84%, and topic does not drop at all. Training on one-word answers also transferred the *format*: arithmetic strict accuracy rose from 0% to 62% before any arithmetic training.

### 3. Split DBpedia: class-incremental learning for an LLM

7 tasks x 2 categories, one shared prompt (`Text: ...\nCategory:`), no task information. Every label is scored directly, so formatting plays no role.

To separate *hidden* from *erased* knowledge, the final model is evaluated three ways:
- **raw** class-IL accuracy;
- **content-free calibration**: subtract the label preference measured on empty inputs such as `Text: N/A` (needs no old data);
- **oracle bias**: the best per-label shift, fitted on 20 old examples per label. This peeks at old data, so it is a diagnostic, not a continual learning method. It measures how much accuracy a bias shift alone could recover.

The same analysis is applied to the Split MNIST MLP as a control.

| Class-IL accuracy (%) | MLP (Split MNIST) | LLM, full fine-tuning | LLM, LoRA |
|---|---|---|---|
| Raw | 18.6 ± 0.2 | 48.4 ± 5.8 | 60.3 ± 7.7 |
| Content-free calibration | 10.8 ± 1.0 | 63.5 ± 0.3 | 79.6 ± 7.2 |
| **Oracle bias** | **22.6 ± 2.9** | **90.0 ± 2.0** | **96.8 ± 1.0** |
| Task-IL | — | 93.7 ± 2.1 | 93.5 ± 3.9 |

![Split DBpedia heatmaps](results/part3_heatmaps.png)

**Findings**
1. **The LLM's knowledge is mostly hidden, not erased.** A shift of 14 numbers (one per label) brings LoRA back to 97% and full fine-tuning to 90%. For the MLP the best possible shift recovers almost nothing.
2. **Forgotten tasks can come back without retraining.** In class-IL, an old task fell to 0% and later returned to 80% after an unrelated task, something never seen with the MLP.
3. **The bias is measurable.** On an empty input, the model's favourite labels were always those of the last one or two tasks (film, book, plant) in all six runs.
4. **Full fine-tuning erases more than LoRA.** About 7 points cannot be recovered by any bias shift, consistently across seeds.
5. **Raw accuracy is noisy** (± 6–8 points) while the oracle diagnostic is stable (± 1–2), so the raw number alone says little about what was really lost.

---

## Limitations

- Small models and small benchmarks: a 784-256-64 MLP, a small CNN, and a 0.5B-parameter LLM. Results may not hold at scale.
- 3–5 seeds per setting; GPU non-determinism shifts individual runs slightly.
- The MLP vs. LLM comparison differs in size, architecture, pre-training and modality at once, so attributing the difference to pre-training is a hypothesis.
- LoRA and full fine-tuning use different learning rates (2e-4 vs 1e-5), as is standard practice.
- The EWC Fisher information is approximated with per-batch gradients; the λ values are not comparable to the original paper.
- The oracle bias uses old data and is a diagnostic only.

## How to run

Each notebook is self-contained and runs on a free Kaggle (or Colab) GPU. Enable **GPU** and **Internet** (needed to download datasets and the LLM), then run all cells. Results are written to `results/`.

| Notebook | Approximate time (T4) |
|---|---|
| `forgetting-lab.ipynb` (Phase 1–2, Split MNIST) | < 15 min |
| `forgetting-lab-cifar100.ipynb` (Phase 2, Split CIFAR-100) | ~1.5 h |
| `forgetting-lab-generative-replay.ipynb` (Phase 3A) | ~30 min |
| `forgetting-lab-llm.ipynb` (Phase 3B) | ~3 h |

## References

- van de Ven, G. M., Tuytelaars, T., & Tolias, A. S. (2022). Three types of incremental learning. *Nature Machine Intelligence*.
- Kirkpatrick, J. et al. (2017). Overcoming catastrophic forgetting in neural networks. *PNAS*. (EWC)
- Li, Z., & Hoiem, D. (2017). Learning without Forgetting. *IEEE TPAMI*. (LwF)
- Shin, H. et al. (2017). Continual Learning with Deep Generative Replay. *NeurIPS*.
- Zhao, Z. et al. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. *ICML*.
- Wu, Y. et al. (2019). Large Scale Incremental Learning. *CVPR*. (bias correction, BiC)
