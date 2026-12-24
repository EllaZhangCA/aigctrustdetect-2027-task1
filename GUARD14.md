# Guard14

The main classifier and the challenger score overlapping windows over the entire document. A disagreement between human and refined writing opens a review. A label can change only if the script has training support and at least five of six reviewers favor the proposal. [The report](reports/Guard14/technical_report.pdf) gives the training setup and decision thresholds.

## Inference

Use the [environment and command](README.md#guard14) in the README. Restore the files listed under `hashes` in [the manifest](v45_main/guard14.json), relative to the repository root. The 39 entries include two small GGUF descriptors already tracked in this repository.

| Input | Location | Role |
| --- | --- | --- |
| Qwen3-4B-Base | `v37_train/models/qwen/` | Tokenizer and 4B backbone |
| Qwen3-8B and Qwen3-14B Q8_0 | `models/qwen3-official/` | Projections quantized to NF4 at load time |
| XLM-R, StyleDistance, Qwen2.5-0.5B-Instruct | [Encoder paths](v41_six/RUN.md#model-files) | Four frozen feature heads and one adapted encoder |
| Feature heads and XLM-R weights | `v37_train/cache/` | Five short-context channels |
| Short-input Qwen adapters | `v39_big/qlora8.pt`, `v39_big/qlora14.pt` | Two further short-context channels |
| Full-document 4B adapter | `v45_main/best4.pt` | Challenger |
| Continued 14B adapter | `v45_main/adapter14_12258.pt` | Initial prediction |

The runner processes one model at a time. It rebuilds all seven auxiliary scores directly from the text. It never calls the V41 final decision or uses M1 labels. To reproduce the numerical settings, keep the official input order, batches of 128 documents and the default length bucketing. BF16 roundoff can depend on the shape of a batch. No scores or statistics from neighboring documents enter the decision.

## Fitting the models

The [4B recipe](README.md#m1) trains the challenger. The 14B continuation starts from the original `v40_long/long14.pt` checkpoint, which was trained on 384 source triplets starting from a shorter-context 14B classifier. Restore that checkpoint, the base 14B GGUF and the tokenizer before running

```powershell
python -I -B -X utf8 v45_main/continuation14.py train.json output_continuation
```

The continuation script uses the first set of 4B training crops. It reads [continuation.txt](v45_main/continuation.txt) as one bit per training triplet followed by one bit per development triplet, in the order within each partition. A one marks prior source exposure. Exposed training groups run last and exposed development groups are excluded from checkpoint selection. The 14B run used 256-token crops for 120 groups, 384 through group 12,000 and 512 for the remainder. The original best checkpoint was the fifth. Refit calibration and review if training produces different weights.

## Fitting the review policy

[fit_guard14.py](v45_main/fit_guard14.py) takes training-side scores for a separate calibration set. The released inference script already includes the fitted parameters. To repeat this step, supply a NumPy archive with aligned arrays for 7,059 documents.

| Array | Contents |
| --- | --- |
| `q14`, `q4` | Pooled log scores before calibration, each N × 3 |
| `raw` | N × 7 × 3 array in the order returned by [channels.py](v41_six/channels.py), followed by the 8B and short 14B scores |
| `lengths`, `scripts` | Character counts and the Unicode proxy from `family(text)` |
| `labels`, `groups`, `proxy` | Training labels, source components and six language-proxy groups, each length N |

```powershell
python -I -B -X utf8 v45_main/fit_guard14.py panel.npz fitted_heads.json
```

For each omitted language proxy, remove all linked sources and recalibrate with five grouped folds. Fit the reviewer on out-of-fold evidence for the two relevant classes. Each retained language proxy receives equal total weight. The two final calibration heads use the full panel. A new fit outputs the four fields `primary`, `challenger`, `reviewers` and `support`. The labels and group metadata are used only for fitting.

The split assignments contain no text. Obtain all competition data from the [organizers](README.md#environment). Full replay requires the original task-specific checkpoints listed above. Training new models can produce different scores.
