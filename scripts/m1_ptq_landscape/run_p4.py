"""M1 P4: generation eval (64 closed-answer cases) on llama-server/Vulkan, per PREREGISTRATION_ADDENDUM_P3P4.json.

Step 1 (regen): re-quantize deleted GGUFs with the recorded command; sha256 must match or P4 stops.
Step 2 (generate): per arm, start llama-server, run greedy (x1; Q4_K_M x2) and sampled seeds 1/2/3.
Resumable per (arm, decoding) file. Responses are stored verbatim with finish_reason and usage.
"""

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p2-ladder")
from run_p2 import BF16, BIN, ENV, RUN, run, sha256  # noqa: E402

ROOT = RUN / "p4-gen"
CASES_FILE = ROOT / "cases_source_dev_quality.json"
CASES_SHA = "236595cebf6e069bd821e18eb71ea48446ba45d0656b5435288fd4d2c843a26d"
ADD = json.loads((RUN / "PREREGISTRATION_ADDENDUM_P3P4.json").read_text(encoding="utf-8"))["p4_generation"]
PORT = 8091
SAMPLED = {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0}
GREEDY = {"temperature": 0.0}


def arm_sources() -> dict[str, dict]:
    """Label -> source info for every P4 arm; A-best is chosen by the frozen rule."""
    out: dict[str, dict] = {"BF16": {"gguf": BF16, "arm_json": None}}
    for label, spec in ADD["arms"].items():
        if label in ("BF16", "A-best-ternary-size"):
            continue
        name = spec.split(" ")[0]
        out[label] = {"name": name, "arm_json": RUN / "p2-ladder" / "arms" / name / "ARM.json"}
    a = [json.loads(p.read_text(encoding="utf-8")) for p in (RUN / "p3-compA" / "arms").glob("*/ARM.json")]
    a = [r for r in a if r["status"] == "COMPLETE"]
    tq2 = next(r for r in a if r["arm"] == "A-noimx-TQ2_0")
    best = min((r for r in a if r["bytes"] <= tq2["bytes"]), key=lambda r: r["kl_primary"])
    out["A-best-ternary-size"] = {
        "name": best["arm"],
        "arm_json": RUN / "p3-compA" / "arms" / best["arm"] / "ARM.json",
        "rule_limit_bytes": tq2["bytes"],
    }
    # Supplementary, NOT preregistered: same tensor bytes as A-TQ2_0 but 320 B more metadata, so the rule excludes it.
    out["supp-A-IQ2_XXS"] = {
        "name": "A-imx-IQ2_XXS",
        "arm_json": RUN / "p3-compA" / "arms" / "A-imx-IQ2_XXS" / "ARM.json",
        "preregistered": False,
    }
    for src in out.values():
        if src["arm_json"] is None:
            continue
        rec = json.loads(src["arm_json"].read_text(encoding="utf-8"))
        src["sha256"] = rec["sha256"]
        src["bytes"] = rec["bytes"]
        src["quantize_command"] = rec["quantize_command"]
        kept = RUN / "kept-gguf" / f"{src['name']}.gguf"
        src["gguf"] = kept if kept.exists() else ROOT / "gguf" / f"{src['name']}.gguf"
    return out


def regen(sources: dict[str, dict]) -> None:
    log: dict[str, dict] = {}
    for label, src in sources.items():
        if src["arm_json"] is None:
            continue
        g = Path(src["gguf"])
        entry = {"regenerated": False}
        if not g.exists():
            g.parent.mkdir(exist_ok=True)
            cmd = src["quantize_command"].split(" ")
            i = len(cmd) - 3  # ... BF16 OUT TYPE NTHREADS
            entry = {"regenerated": True, "recorded_out": cmd[i]}
            cmd[i] = str(g)
            if run(cmd, g.with_suffix(".quantize.log")) != 0:
                raise SystemExit(f"regen failed: {label}")
        got = sha256(g)
        entry.update(
            {
                "gguf": str(g),
                "sha256": got,
                "expected": src["sha256"],
                "match": got == src["sha256"],
                "bytes": g.stat().st_size,
            }
        )
        log[label] = entry
        print(label, "sha match" if entry["match"] else "SHA MISMATCH", flush=True)
        (ROOT / "REGEN.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        if not entry["match"]:
            raise SystemExit(f"sha mismatch: {label}")


def post(path: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc: subprocess.Popen) -> None:
    for _ in range(600):
        if proc.poll() is not None:
            raise SystemExit("llama-server exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("llama-server not ready")


def generate(label: str, gguf: Path, cases: list[dict]) -> None:
    d = ROOT / "responses" / label
    runs = [("greedy", None, GREEDY)]
    if label == "Q4_K_M":
        runs.append(("greedy_repeat", None, GREEDY))
    runs += [(f"sampled_seed{s}", s, SAMPLED) for s in (1, 2, 3)]
    if all((d / f"{r[0]}.jsonl").exists() for r in runs):
        return
    d.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(BIN / "llama-server.exe"),
        "-m",
        str(gguf),
        "-ngl",
        "99",
        "-np",
        "1",
        "-c",
        "4096",
        "--port",
        str(PORT),
        "--host",
        "127.0.0.1",
        "--reasoning",
        "off",
        "--chat-template-kwargs",
        '{"enable_thinking":false}',
        "--no-webui",
    ]
    (d / "server_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
    with (d / "server.log").open("w", encoding="utf-8", errors="replace") as slog:
        proc = subprocess.Popen(cmd, stdout=slog, stderr=subprocess.STDOUT, env=ENV)
        try:
            wait_ready(proc)
            rendered = post("/apply-template", {"messages": [{"role": "user", "content": cases[0]["prompt"]}]})
            (d / "rendered_prompt_case0.txt").write_text(rendered.get("prompt", json.dumps(rendered)), encoding="utf-8")
            for run_name, seed, params in runs:
                path = d / f"{run_name}.jsonl"
                if path.exists():
                    continue
                t0 = time.time()
                rows = []
                for c in cases:
                    body = {
                        "messages": [{"role": "user", "content": c["prompt"]}],
                        "max_tokens": 128,
                        "cache_prompt": False,
                        **params,
                    }
                    if seed is not None:
                        body["seed"] = seed
                    r = post("/v1/chat/completions", body)
                    ch = r["choices"][0]
                    rows.append(
                        {
                            "id": c["id"],
                            "response": ch["message"].get("content") or "",
                            "reasoning_content": ch["message"].get("reasoning_content"),
                            "finish_reason": ch.get("finish_reason"),
                            "usage": r.get("usage"),
                            "seed": seed,
                            "params": params,
                        }
                    )
                tmp = path.with_suffix(".tmp")
                tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
                tmp.replace(path)
                print(label, run_name, f"{time.time() - t0:.0f}s", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def main() -> None:
    assert sha256(CASES_FILE) == CASES_SHA
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))["instruction_cases"]["validation"]
    assert len(cases) == 64
    sources = arm_sources()
    (ROOT / "ARMS.json").write_text(
        json.dumps({k: {kk: str(vv) for kk, vv in v.items()} for k, v in sources.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    regen(sources)
    if "--regen-only" in sys.argv:
        return
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for label, src in sources.items():
        if not only or label in only:
            generate(label, Path(src["gguf"]), cases)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
