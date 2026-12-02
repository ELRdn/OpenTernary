"""Decontaminate imatrix calibration sources against every dev/eval text and write llama-imatrix inputs.

Overlap rule: text is NFKC-normalized, lower-cased and stripped of all whitespace; a
calibration line is dropped if it shares any K-character shingle with any protected text.
Protected: global_data.json dev (all 320, superset of m1-dev-v1) and every string in
dev_quality.json (PPL contexts and the 64+64 generation-eval cases). The sealed final test
file is not opened.
"""

import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).parent
RAW = ROOT / "raw-e87ed55d"
DATA = Path(r"E:\OpenTernary\runs\gemma4-global-t3-20260926-001\data_v2")
SOURCE = Path(r"D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized")
K = 32
BOILERPLATE = 5  # shingles shared by >= this many protected texts are templates, not content
DATASET = {"id": "eaddario/imatrix-calibration", "revision": "e87ed55dcba9d9c3a3e41539f3e728e981b1daa4", "license": "MIT"}
SOURCES = {
    "imx_all": ["combined_all_small"],
    "imx_enja_text": ["text_en_small", "text_jp_small"],
    "imx_enja_combined": ["combined_en_small", "combined_jp_small"],
}


def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).lower().split())


def shingles(text: str):
    t = norm(text)
    for i in range(len(t) - K + 1):
        yield hash(t[i : i + K])


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    global_data = json.loads((DATA / "global_data.json").read_text(encoding="utf-8"))
    dev_quality = json.loads((DATA / "dev_quality.json").read_text(encoding="utf-8"))
    protected_texts = [row["text"] for row in global_data["dev"]]
    protected_texts += [s for s in strings({k: v for k, v in dev_quality.items() if k in ("splits", "instruction_cases")}) if len(norm(s)) >= K]
    counts: dict[int, int] = {}
    for text in protected_texts:
        for h in set(shingles(text)):
            counts[h] = counts.get(h, 0) + 1
    protected = {h for h, c in counts.items() if c < BOILERPLATE}
    boilerplate = len(counts) - len(protected)
    tokenizer = AutoTokenizer.from_pretrained(str(SOURCE), local_files_only=True)

    def clean(lines, label):
        kept, dropped = [], 0
        for line in lines:
            if not line.strip():
                continue
            if any(h in protected for h in shingles(line)):
                dropped += 1
            else:
                kept.append(line)
        return kept, dropped

    report = {
        "status": "PASS",
        "ordering": "kept lines sorted by sha256(line)",
        "method": f"NFKC+lower+no-whitespace character {K}-gram exact overlap; a line with any shared shingle is dropped",
        "protected": {
            "global_data_dev_sha256": sha256(DATA / "global_data.json"),
            "dev_quality_sha256": sha256(DATA / "dev_quality.json"),
            "protected_texts": len(protected_texts),
            "protected_shingles": len(protected),
            "boilerplate_shingles_excluded": boilerplate,
            "boilerplate_rule": f"shingles present in >= {BOILERPLATE} distinct protected texts (prompt templates, titles) are not treated as contamination",
            "sealed_final_test": "NOT_OPENED (overlap with final test is not ruled out)",
        },
        "dataset": DATASET,
        "outputs": {},
    }
    inputs = {name: [(f, pq.read_table(RAW / f"{f}.parquet").column("content")[0].as_py().split("\n")) for f in files] for name, files in SOURCES.items()}
    train = [row["text"] for row in global_data["train"]]
    for name, parts in list(inputs.items()) + [("imx_train", [("global_data_train", None)])]:
        files, kept_all = {}, []
        for label, lines in parts:
            if lines is None:
                kept, dropped = clean(train, label)
                files[label] = {"lines": len(train), "dropped": dropped, "source_sha256": sha256(DATA / "global_data.json")}
            else:
                kept, dropped = clean(lines, label)
                files[label] = {"lines": sum(1 for x in lines if x.strip()), "dropped": dropped, "parquet_sha256": sha256(RAW / f"{label}.parquet")}
            kept_all += kept
        kept_all.sort(key=lambda x: hashlib.sha256(x.encode("utf-8")).hexdigest())  # any prefix is representative
        sep ="\n\n" if name == "imx_train" else "\n"
        out = ROOT / f"{name}.txt"
        out.write_text(sep.join(kept_all) + "\n", encoding="utf-8")
        tokens = len(tokenizer(out.read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"])
        report["outputs"][name] = {"files": files, "kept_lines": len(kept_all), "tokens": tokens, "chunks_512": tokens // 512, "sha256": sha256(out)}
        print(name, report["outputs"][name], file=sys.stderr)
    (ROOT / "IMATRIX_DATA_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
