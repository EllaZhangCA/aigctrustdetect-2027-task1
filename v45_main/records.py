"""Input validation, file integrity and output serialization."""

from pathlib import Path
import hashlib
import json
import zipfile
import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
):
    os.environ[key] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
ROOT = Path(__file__).resolve().parents[1]


def require(check, why):
    if not check:
        raise RuntimeError(why)


def get(path):
    return json.loads(path.read_bytes())


def load_rows(source):
    rows = get(source)
    require(type(rows) == list and len(rows) > 0, "invalid input list")
    seen = set()
    for row in rows:
        require(type(row) == dict and set(row) == {"id", "text"}, "schema")
        i = row["id"]
        require(
            type(i) in (int, str) and i not in seen and type(row["text"]) == str and row["text"],
            "invalid row",
        )
        seen.add(i)
    return rows


def verify(hashes):
    for name, expected in hashes.items():
        with (ROOT / name).open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == expected,
                "Checksum mismatch for " + name,
            )


def output_dir(folder):
    require(__debug__, "Run without -O to enable model checks.")
    folder.mkdir(exist_ok=True, parents=True)
    require(not any(folder.iterdir()), "Choose an empty output directory.")


def write_predictions(folder, rows, labels):
    predictions = []
    for row, label in zip(rows, labels, strict=True):
        require(label in (0, 1, 2), "Unknown label")
        predictions.append(dict(id=row["id"], label=int(label)))
    data = json.dumps(predictions, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    (folder / "prediction.json").write_bytes(data)
    with zipfile.ZipFile(
        folder / "predictions_only.zip", "x", compression=zipfile.ZIP_DEFLATED
    ) as z:
        z.writestr("prediction.json", data)
