"""M1 P7: QAT three-series comparison, per PREREGISTRATION_ADDENDUM_P7.json.

Per series (s0 = no QAT BF16, s2 = mobile QAT decoded F32):
  ref logits (save + self-compare, P1 stop rules) -> own imatrix (imx_all.txt, P2 command) ->
  comparison-B arms (KL vs own reference) -> P4-protocol generation for the preregistered arms.
s1 only gets the one missing generation arm (imx_all-Q2_K), regenerated from its recorded command (sha256 must match).
GGUFs are deleted after scoring/generation. Resumable; failures are recorded, never retried silently.
"""

import collections
import json
import shutil
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p2-ladder")
sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p4-gen")
import run_p4  # noqa: E402
from run_p2 import BIN, ENV, IMATRIX_CMD, RUN, SCORER, GGUFReader, run, sha256  # noqa: E402

P7 = RUN / "p7-qat"
ADD = json.loads((RUN / "PREREGISTRATION_ADDENDUM_P7.json").read_text(encoding="utf-8"))
assert ADD["status"] == "FROZEN_BEFORE_P7" and ADD["amendments"][0]["id"] == "v2-strip-dead-kv"
ORIG = {"s0": P7 / "s0" / "gemma4-e2b-it-bf16.gguf", "s2": P7 / "s2" / "gemma4-e2b-it-qat-mobile-f32.gguf"}
# amendment v2: ref-logits come from ORIG; every arm, imatrix and generation uses the dead-tensor-stripped file
REFS = {s: g.with_name(g.stem + "-stripped.gguf") for s, g in ORIG.items()}
TYPES = ADD["arms"]["types"]
NOIMX = {"Q8_0", "Q4_0", "Q4_K_M", "Q2_K", "TQ2_0"}
GEN = {"imx-Q4_0": "Q4_0", "noimx-Q4_K_M": "Q4_K_M", "imx-IQ3_M": "IQ3_M", "imx-Q2_K": "Q2_K",
       "imx-IQ2_M": "IQ2_M", "imx-IQ2_XXS": "IQ2_XXS", "noimx-TQ2_0": "TQ2_0"}  # fmt: skip
MIN_FREE = 20e9
LANGS = ("en", "ja")


def free_ok() -> None:
    if shutil.disk_usage("E:\\").free < MIN_FREE:
        raise SystemExit("free space below 20 GB: stop and ask before deleting anything")


def score(gguf: Path, lang: str, ref: Path, out_json: Path, extra: list[str]) -> dict:
    ids = RUN / "p1-dev" / f"ids_{lang}.txt"
    with out_json.open("w") as f, out_json.with_suffix(".log").open("w") as err:
        rc = subprocess.run([str(SCORER), str(gguf), str(ids), *extra], stdout=f, stderr=err, env=ENV).returncode
    if rc != 0:
        raise SystemExit(f"scorer failed: {gguf.name} {lang}")
    return json.loads(out_json.read_text())


def reference(s: str) -> None:
    d = P7 / s / "ref"
    if (d / "REF.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    g = ORIG[s]
    rec: dict = {"gguf": str(g), "bytes": g.stat().st_size, "sha256": sha256(g)}
    reader = GGUFReader(str(g))
    names = {t.name for t in reader.tensors}
    rec["tensor_types"] = dict(collections.Counter(t.tensor_type.name for t in reader.tensors))
    rec["has_output_weight"] = "output.weight" in names
    del reader
    if s == "s2" and not rec["has_output_weight"]:
        raise SystemExit("S2 GGUF has no output.weight (untied head dropped): stop")
    for lang in LANGS:
        otlg = d / f"ref_{lang}.otlg"
        t = time.time()
        sv = score(g, lang, ref=otlg, out_json=d / f"save_{lang}.json", extra=["--save", str(otlg)])
        sf = score(
            g, lang, ref=otlg, out_json=d / f"self_{lang}.json", extra=["--ref", str(otlg), str(d / f"self_{lang}.f32")]
        )
        (d / f"self_{lang}.f32").unlink(missing_ok=True)
        rec[lang] = {"ppl_save": sv["ppl"], "ppl_self": sf["ppl"], "self_kl_mean": sf["kl_mean"],
                     "scored_tokens": sv.get("scored_tokens"), "otlg_sha256": sha256(otlg), "seconds": round(time.time() - t)}  # fmt: skip
        if sv["ppl"] != sf["ppl"] or not sf["kl_mean"] < 1e-6:
            (d / "REF_FAILED.json").write_text(json.dumps(rec, indent=2) + "\n")
            raise SystemExit(f"reference stop rule failed: {s} {lang}")
        print(s, "ref", lang, sv["ppl"], sf["kl_mean"], flush=True)
    (d / "REF.json").write_text(json.dumps(rec, indent=2) + "\n")


def strip_verify(s: str) -> None:
    d = P7 / s / "ref"
    if (d / "STRIP_VERIFY.json").exists():
        return
    g = REFS[s]
    strip = [sys.executable, "-u", str(P7 / "strip_dead.py"), str(ORIG[s]), str(g)]
    if not g.exists() and run(strip, g.with_suffix(".strip.log")) != 0:
        raise SystemExit(f"strip failed: {s}")
    ref = json.loads((d / "REF.json").read_text(encoding="utf-8"))
    rec: dict = {
        "gguf": str(g),
        "bytes": g.stat().st_size,
        "sha256": sha256(g),
        "strip": json.loads(g.with_suffix(".strip.json").read_text()),
    }
    for lang in LANGS:
        r = score(
            g,
            lang,
            d / f"ref_{lang}.otlg",
            d / f"strip_{lang}.json",
            ["--ref", str(d / f"ref_{lang}.otlg"), str(d / f"strip_{lang}.f32")],
        )
        (d / f"strip_{lang}.f32").unlink(missing_ok=True)
        rec[lang] = {"ppl": r["ppl"], "ppl_ref_save": ref[lang]["ppl_save"], "kl_mean": r["kl_mean"]}
        if r["ppl"] != ref[lang]["ppl_save"] or not r["kl_mean"] < 1e-6:
            (d / "STRIP_FAILED.json").write_text(json.dumps(rec, indent=2) + "\n")
            raise SystemExit(f"stripped reference changed the logits: {s} {lang}")
        print(s, "strip verify", lang, r["ppl"], r["kl_mean"], flush=True)
    (d / "STRIP_VERIFY.json").write_text(json.dumps(rec, indent=2) + "\n")


def imatrix(s: str) -> Path:
    out = P7 / s / "imatrix" / "imx_all.gguf"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        cmd = [str(BIN / "llama-imatrix.exe"), "-m", str(REFS[s]), "-f", str(RUN / "imatrix-data" / "imx_all.txt"), "-o", str(out), *IMATRIX_CMD.split()]  # fmt: skip
        (out.parent / "command.txt").write_text(" ".join(cmd) + "\n")
        if run(cmd, out.with_suffix(".log")) != 0 or not out.exists():
            raise SystemExit(f"imatrix failed: {s}")
    return out


def cases() -> list[dict]:
    assert sha256(run_p4.CASES_FILE) == run_p4.CASES_SHA
    c = json.loads(run_p4.CASES_FILE.read_text(encoding="utf-8"))["instruction_cases"]["validation"]
    assert len(c) == 64
    return c


_post = run_p4.post
PARSE_ERROR = "does not match the expected peg-gemma4 format"


def post(path: str, body: dict, timeout: float = 600) -> dict:
    """amendment v3: a chat completion the server rejects because the model output does not parse as the
    Gemma 4 format is scored as a wrong answer (empty content, finish_reason server_parse_error)."""
    try:
        return _post(path, body, timeout)
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", errors="replace")
        if e.code == 500 and path == "/v1/chat/completions" and PARSE_ERROR in msg:
            print("server_parse_error", flush=True)
            return {"choices": [{"message": {"content": ""}, "finish_reason": "server_parse_error"}], "usage": None}
        raise urllib.error.HTTPError(e.url, e.code, msg, e.headers, None) from None


run_p4.post = post


def generate(s: str, label: str, gguf: Path) -> None:
    run_p4.ROOT = P7 / s / "gen"
    d = run_p4.ROOT / "responses" / label
    if (d / "GEN_FAILED.json").exists():  # recorded failure: not retried until a protocol decision is made
        return
    try:
        run_p4.generate(label, gguf, cases())
    except urllib.error.HTTPError as e:
        body = str(e.msg)
        done = sorted(p.stem for p in d.glob("*.jsonl"))
        (d / "GEN_FAILED.json").write_text(json.dumps({"series": s, "label": label, "gguf": str(gguf), "http_status": e.code, "body": body, "completed_runs": done}, indent=2) + "\n")  # fmt: skip
        print(s, label, "GEN_FAILED", e.code, body[:200], flush=True)


def arm(s: str, kind: str, qtype: str) -> None:
    name = f"{kind}-{qtype}"
    d = P7 / s / "arms" / name
    gen_label = GEN.get(name)
    done = (d / "ARM.json").exists()
    if done and (gen_label is None or (P7 / s / "gen" / "responses" / gen_label / "sampled_seed3.jsonl").exists()):
        return
    free_ok()
    d.mkdir(parents=True, exist_ok=True)
    out = P7 / "work" / f"{s}-{name}.gguf"
    out.parent.mkdir(exist_ok=True)
    if done:
        rec = json.loads((d / "ARM.json").read_text(encoding="utf-8"))
        if not out.exists() or sha256(out) != rec["sha256"]:
            cmd = rec["quantize_command"].split(" ")
            if run(cmd, d / "requantize.log") != 0 or sha256(out) != rec["sha256"]:
                raise SystemExit(f"regen sha mismatch: {s} {name}")
    else:
        rec = {"arm": name, "series": s, "kind": kind, "type": qtype, "reference": str(REFS[s])}
        cmd = [str(BIN / "llama-quantize.exe")]
        if kind == "imx":
            cmd += ["--imatrix", str(imatrix(s))]
        cmd += [str(REFS[s]), str(out), qtype, "12"]
        rec["quantize_command"] = " ".join(cmd)
        t = time.time()
        rc = run(cmd, d / "quantize.log")
        rec["quantize_seconds"] = round(time.time() - t, 1)
        if rc != 0 or not out.exists():
            rec["status"] = "QUANTIZE_FAILED"
            rec["log_tail"] = (d / "quantize.log").read_text(encoding="utf-8", errors="replace")[-1500:]
            out.unlink(missing_ok=True)
            (d / "ARM.json").write_text(json.dumps(rec, indent=2) + "\n")
            print(s, name, "QUANTIZE_FAILED", flush=True)
            return
        rec["bytes"] = out.stat().st_size
        rec["sha256"] = sha256(out)
        reader = GGUFReader(str(out))
        rec["tensor_types"] = dict(collections.Counter(t.tensor_type.name for t in reader.tensors))
        del reader
        rec["status"] = "COMPLETE"
        for lang in LANGS:
            ref = P7 / s / "ref" / f"ref_{lang}.otlg"
            r = score(out, lang, ref, d / f"{lang}.json", ["--ref", str(ref), str(d / f"{lang}.tokens.f32")])
            rec[lang] = {
                k: r[k] for k in ("scored_tokens", "ppl", "kl_mean", "kl_median", "kl_p99", "kl_max", "top1_agreement")
            }
        rec["kl_primary"] = (rec["en"]["kl_mean"] + rec["ja"]["kl_mean"]) / 2
        (d / "ARM.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(s, name, rec["bytes"], rec["kl_primary"], flush=True)
    if gen_label is not None:
        generate(s, gen_label, out)
    out.unlink(missing_ok=True)


def s1_q2k() -> None:
    if (P7 / "s1" / "gen" / "responses" / "Q2_K" / "sampled_seed3.jsonl").exists():
        return
    free_ok()
    rec = json.loads((RUN / "p2-ladder" / "arms" / "imx_all-Q2_K" / "ARM.json").read_text(encoding="utf-8"))
    out = P7 / "work" / "s1-imx-Q2_K.gguf"
    out.parent.mkdir(exist_ok=True)
    (P7 / "s1").mkdir(exist_ok=True)
    cmd = rec["quantize_command"].split(" ")
    cmd[len(cmd) - 3] = str(out)
    if run(cmd, P7 / "s1" / "regen_Q2_K.log") != 0 or sha256(out) != rec["sha256"]:
        raise SystemExit("s1 Q2_K regen sha mismatch")
    (P7 / "s1" / "REGEN.json").write_text(
        json.dumps({"Q2_K": {"sha256": rec["sha256"], "match": True}}, indent=2) + "\n"
    )
    generate("s1", "Q2_K", out)
    out.unlink(missing_ok=True)


def main() -> None:
    only = [a for a in sys.argv[1:] if not a.startswith("--")] or ["s0", "s2", "s1"]
    for s in only:
        if s == "s1":
            s1_q2k()
            continue
        reference(s)
        strip_verify(s)
        if "--ref-only" in sys.argv:
            continue
        generate(s, "reference", REFS[s])
        for qtype in TYPES:
            if qtype != "TQ2_0":
                arm(s, "imx", qtype)
        for qtype in TYPES:
            if qtype in NOIMX:
                arm(s, "noimx", qtype)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
