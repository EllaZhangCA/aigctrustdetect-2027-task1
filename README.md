# AIGCTrustDetect 2027 · Task 1

We classify each document as human-written (0), generated (1), or human-written and then refined by a language model (2). Each system uses the document text alone. The output retains its original ID.

| System | Decision rule | Technical report |
| --- | --- | --- |
| Guard14 | Let a 4B model challenge the 14B decision on human versus refined writing. Five of six reviewers must agree to change it. | [Guard14 PDF](reports/Guard14/technical_report.pdf) |
| M1 | Average Qwen3-4B window scores in log space and calibrate the three classes. | [M1 PDF](reports/M1/technical_report.pdf) |
| V41 | Combine seven classifiers, then review disputed decisions using a longer context and local edit evidence. | [V41 PDF](reports/V41/technical_report.pdf) |

Guard14 is the Phase 2 candidate. M1 and V41 are reference systems. **Exact replay requires the trained weights.** We provide their checksums, the fitted Guard14 review coefficients and the inference code. Large model checkpoints are excluded from this release.

## Environment

We used Python 3.13.5 on Windows with an RTX 3090, CUDA 12.8 and the NVIDIA driver utility `nvidia-smi`. Run these commands from the repository root in a clean Python environment.

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -I -B tests/test_inference.py
```

The tests use synthetic inputs and require no model files. The model loaders read local files only. Download the [training data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1) and [Phase 2 data](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1) from the organizers. Keep the original file order and encoding.

| File | SHA-256 |
| --- | --- |
| `train.json` | `621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b` |
| `testp2.json` | `755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139` |

## Guard14

Install the extra dependencies for the auxiliary models and restore the files listed in [guard14.json](v45_main/guard14.json). See [model layout and training](GUARD14.md) for the role of each checkpoint. The runner checks SHA-256 digests before loading the models.

```powershell
python -m pip install -r requirements-v41.txt
python -I -B -m unittest discover -s tests -v
python -I -B -X utf8 v45_main/guard14.py testp2.json output_guard14
```

The result is `output_guard14/prediction.json`. Use the [Guard14 report](reports/Guard14/technical_report.pdf) for this run. The short 14B reader and the continued 14B classifier have separate weights.

### Data splits and validation

We grouped related source texts before assigning triplets to [training (T), development (D) and calibration (C)](v45_main/partition.txt). No source component spans two of these splits or overlaps the reserved fold. We checked the training lists for the document classifiers, their predecessor checkpoints and the auxiliary heads against C. We found no shared source components. This check covers task-specific supervision only.

**Checkpoint selection.** We selected each classifier by its own development macro-F1. The 4B model used all 600 development sources. For 14B, the [continuation mask](v45_main/continuation.txt) excluded 43 sources used in earlier training, leaving 557. Each of the four auxiliary feature heads had trained on 386 of the 600 sources, including 343 of those 557. Their scores played no part in checkpoint selection. D therefore cannot provide an independent evaluation of the full Guard14 system.

**Calibration and review.** C contains 7,059 documents from 2,334 source components. Each reviewer leaves out one language proxy and every source linked to it. We keep each remaining source together across [five-fold calibration](GUARD14.md#fitting-the-review-policy). Earlier experiments evaluated models on 798 of the 2,334 components, so we report cross-fitted results on C as internal validation.

The CPU tests use synthetic scores to check panel validation, source exclusion and voting thresholds. They also check that, for fixed scores, changing document IDs, order, batch size or neighboring documents leaves each decision unchanged.

## M1

Place [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) in `v37_train/models/qwen/`. The [manifest](v45_main/t4_release.json) lists the required shards, configuration, tokenizer and adapter. It also stores the exact scaler and multinomial regression coefficients, so inference can load them without deserializing a Python object.

**With the original adapter**, place it at `v45_main/best4.pt` and run

```powershell
python -I -B -X utf8 v45_main/t4_release.py predict testp2.json output_m1
```

**To fit a new adapter**, start in a fresh checkout with the base weights and the official training file.

```powershell
python -I -B -X utf8 v45_main/train.py train.json
python -I -B -X utf8 v45_main/t4_release.py predict testp2.json output_retrained --manifest v45_main/retrained.json
```

The [partition](v45_main/partition.txt) is a string of split assignments in the order of the official training triplets. Ignore line breaks. T marks 12,258 training triplets, D marks 600 for checkpoint selection, C marks 2,353 for calibration and a dash excludes a triplet. The training script samples windows for two epochs, selects by development macro-F1 and fits a new calibration head. Floating-point differences and training randomness can change the fitted weights and predictions.

At inference, a 512-token window advances by 416 tokens. Each window contributes in proportion to the number of tokens it covers for the first time. The model reads the last non-padding token of each window. The output directory contains the pooled scores, class probabilities and `prediction.json`.

## V41

See [V41 setup](v41_six/RUN.md) for the artifact layout and command. V41 can run independently of M1. It returns a hard label for each document.

All runners expect a JSON array of objects with fields `id` and `text`. Each output record has only `id` and an integer `label`. Use an empty output directory. The accompanying `predictions_only.zip` is an intermediate file. The competition package also requires the matching technical report and repository URL.
