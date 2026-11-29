"""Measure how much each m1-dev-v1 sequence shares 32-char shingles with the global_data train split."""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "imatrix-data"))
import build_imatrix_inputs as b  # noqa: E402


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(b.SOURCE), local_files_only=True)
    data = json.loads((b.DATA / "global_data.json").read_text(encoding="utf-8"))
    train = set()
    for row in data["train"]:
        train.update(b.shingles(row["text"]))
    manifest = json.loads((ROOT / "DEV_MANIFEST.json").read_text(encoding="utf-8"))
    result = {
        "method": f"NFKC+lower+no-whitespace character {b.K}-gram; fraction of a sequence's shingles present in any train text",
        "train_sha256": b.sha256(b.DATA / "global_data.json"),
        "dev_manifest_sha256": b.sha256(ROOT / "DEV_MANIFEST.json"),
        "decision": "m1-dev-v1 stays frozen; any train-derived calibration/training data must drop train documents overlapping dev (imx_train does)",
        "languages": {},
    }
    for language in ("en", "ja"):
        rows = (ROOT / f"ids_{language}.txt").read_text(encoding="ascii").splitlines()
        overlaps = []
        for meta, row in zip(manifest["languages"][language]["sequences_meta"], rows):
            shingles = list(b.shingles(tokenizer.decode([int(x) for x in row.split()[1:]])))
            fraction = sum(h in train for h in shingles) / max(1, len(shingles))
            if fraction > 0:
                overlaps.append({"document_id": meta["document_id"], "chunk": meta["chunk"], "fraction": round(fraction, 4)})
        overlaps.sort(key=lambda x: -x["fraction"])
        result["languages"][language] = {"sequences": len(rows), "with_overlap": len(overlaps), "max_fraction": overlaps[0]["fraction"] if overlaps else 0.0, "overlapping": overlaps}
    (ROOT / "DEV_TRAIN_OVERLAP.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: {a: v[a] for a in ("sequences", "with_overlap", "max_fraction")} for k, v in result["languages"].items()})


if __name__ == "__main__":
    main()
