# Replaying V41

Install the [common dependencies](../requirements.txt) and the extra packages below. Run all commands from the repository root.

```powershell
python -m pip install -r requirements-v41.txt
```

## Model files

The [artifact manifest](../v45_main/freeze.json) lists the required files and SHA-256 digests. All paths are relative to the repository root. The [source manifest](release.json) covers the inference modules.

| Directory | Contents |
| --- | --- |
| `v2_breakthrough/models/xlm-roberta-large` | XLM-R large encoder and tokenizer |
| `v2_breakthrough/models/mstyledistance` | StyleDistance/mstyledistance, revision `d66ed25e48225a503b21a65bc804caf06c886f96` |
| `v2_breakthrough/models/Qwen2.5-0.5B-Instruct` | Decoder and tokenizer for hidden-state statistics |
| `v37_train/models/qwen` | Qwen3-4B-Base tokenizer |
| `models/qwen3-official` | Qwen3-8B and Qwen3-14B in Q8_0 GGUF format |

The remaining task-specific files must come from the original training run. They are not bundled with this source release.

1. Restore the four feature heads and adapted XLM-R checkpoint in `v37_train/cache`.
2. Restore the two QLoRA checkpoints and stable head in `v39_big`, with the joint fusion head in `v39_big/cache`.
3. Restore `v40_long/long14.pt`, `v40_long/cal40.npz` and `v41_six/local41.npz`.
4. Place the official Phase 2 file at `v45_main/testp2.json` and run

```powershell
python -I -B -X utf8 v45_main/phase2_v41.py
```

The default output is `v45_main/phase2_v41/prediction.json`. To choose other paths, pass `--source` and `--out`.

## Decision path

[channels.py](channels.py) extracts the four frozen-feature scores, the adapted encoder scores and the two short-context Qwen scores. [one40.py](../v40_long/one40.py) decides whether to request a full read. When called, the long reader advances by 928 tokens and accounts for the 96-token overlap. [inference41.py](inference41.py) checks whether both the local edit scores and their combinations with the document margins support a change. When they disagree, the preceding decision stands.
