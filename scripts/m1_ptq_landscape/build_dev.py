"""Build the M1 expanded PPL/KL dev (m1-dev-v1) as frozen Gemma 4 token IDs.

Sources: the audited global_data.json dev split (disjoint from its train split,
from dev_quality.json and from prior calibration files; final test unopened).
Only kind == "text" documents are used.

- ja: all 128 JSQuAD context documents, full length (no truncation needed).
- en: the 64 WikiText articles; each article contributes its first two
  consecutive non-overlapping chunks of CHUNK raw tokens (the second chunk may be
  shorter but must have >= MIN_TAIL raw tokens).

Every sequence is BOS + raw tokens. Targets follow bos-ppl-v3: raw positions
1..N-1 (BOS and the first raw token are not scored).
"""

import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).parent
SOURCE = Path(r"D:\AI\llm model\gemma-4-E2B-it-qat-q4_0-unquantized")
DATA = Path(r"E:\OpenTernary\runs\gemma4-global-t3-20260926-001\data_v2\global_data.json")
OLD_CORPUS = Path(r"E:\OpenTernary\runs\gemma4-qat-q4km-baseline-20260927-001")
OLD_IDS = Path(r"E:\OpenTernary\runs\gemma4-bos-matched-20260927-001")
CHUNK = 255
MIN_TAIL = 64
MAX_LEN = 512


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(SOURCE), local_files_only=True)
    bos = tokenizer.bos_token_id
    assert bos == 2

    # Tokenizer parity with the frozen v3 IDs.
    for language in ("en", "ja"):
        documents = (OLD_CORPUS / f"new_dev_{language}.txt").read_text(encoding="utf-8").split("\n\n")
        rows = [[bos, *tokenizer(d, add_special_tokens=False)["input_ids"]] for d in documents]
        text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
        expected = (OLD_IDS / f"ids_{language}.txt").read_text(encoding="ascii")
        if text != expected:
            raise SystemExit(f"tokenizer parity failed for {language}")

    data = json.loads(DATA.read_text(encoding="utf-8"))
    dev = [row for row in data["dev"] if row["kind"] == "text"]
    order = lambda row: hashlib.sha256(row["document_id"].encode()).hexdigest()  # noqa: E731
    manifest = {
        "status": "FROZEN",
        "name": "m1-dev-v1",
        "split": "dev",
        "final_test": "SEALED_NOT_ACCESSED",
        "protocol": "bos-ppl-v3-full-document-raw-targets (sequences are documents or fixed token chunks)",
        "source_file": str(DATA),
        "source_file_sha256": sha256(DATA),
        "source_audits": [
            "gemma4-global-t3-20260926-001/data_overlap_audit_v2.json (PASS)",
            "gemma4-global-t3-20260926-001/data_near_duplicate_audit_v2.json (PASS)",
        ],
        "source_tokenizer_sha256": sha256(SOURCE / "tokenizer.json"),
        "tokenizer_parity_with_v3_ids": "PASS (re-tokenized new_dev_{en,ja}.txt equals frozen ids_{en,ja}.txt)",
        "bos_token_id": bos,
        "ordering": "sha256(document_id)",
        "en_chunking": {"chunk_raw_tokens": CHUNK, "chunks_per_article": 2, "min_tail_raw_tokens": MIN_TAIL},
        "languages": {},
    }
    for language in ("en", "ja"):
        docs = sorted((r for r in dev if r["language"] == language), key=order)
        rows, meta = [], []
        for doc in docs:
            raw = tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
            if len(raw) < 3 or raw[0] == bos:
                raise SystemExit("unexpected tokenization")
            if language == "ja":
                if len(raw) + 1 > MAX_LEN:
                    raise SystemExit(f"ja document too long: {doc['document_id']}")
                pieces = [(0, raw)]
            else:
                pieces = [(0, raw[:CHUNK])]
                tail = raw[CHUNK : 2 * CHUNK]
                if len(tail) >= MIN_TAIL:
                    pieces.append((1, tail))
            for index, piece in pieces:
                rows.append([bos, *piece])
                meta.append({"document_id": doc["document_id"], "chunk": index, "raw_tokens": len(piece)})
        path = ROOT / f"ids_{language}.txt"
        path.write_text("".join(" ".join(map(str, r)) + "\n" for r in rows), encoding="ascii")
        manifest["languages"][language] = {
            "source_documents": len(docs),
            "sequences": len(rows),
            "scored_tokens": sum(m["raw_tokens"] - 1 for m in meta),
            "max_sequence_length_including_bos": max(len(r) for r in rows),
            "ids_sha256": sha256(path),
            "sequences_meta": meta,
        }
    (ROOT / "DEV_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {a: b for a, b in v.items() if a != "sequences_meta"} for k, v in manifest["languages"].items()}))


if __name__ == "__main__":
    main()
