"""M1 P4 scoring + human review page. Run with E:\\OpenTernary\\tools\\venv-plot\\Scripts\\python.exe.

Writes P4_RESULT.json (metrics, CIs, paired diffs vs BF16, anomaly counts) and REVIEW.html
(per-question side-by-side responses for human checking). Scoring follows PREREGISTRATION_ADDENDUM_P3P4.json.
"""

import html
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

RUN = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001")
ROOT = RUN / "p4-gen"


def output_diagnostics(text: str, *, min_repetitions: int = 8, max_unit_length: int = 8) -> dict:
    """Verbatim logic of openternary.benchmark.quality.output_diagnostics (exact-repeat-v1); copied to avoid the package's pydantic import."""
    compact = "".join(text.split())
    flags = []
    if not compact:
        flags.append("empty")
    elif not any(character.isalnum() for character in compact):
        flags.append("symbols_only")
    for width in range(1, min(max_unit_length, len(compact) // min_repetitions) + 1):
        if len(compact) % width == 0 and compact == compact[:width] * (len(compact) // width):
            flags.append("repeated_unit")
            break
    return {"flags": flags, "detector_version": "exact-repeat-v1"}


ORDER = [
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q4_0",
    "Q4_K_M",
    "IQ4_XS",
    "IQ3_M",
    "IQ3_XXS",
    "supp-A-IQ2_XXS",
    "A-best-ternary-size",
    "IQ2_M",
    "IQ2_XXS",
    "TQ2_0",
]
SAMPLED = ["sampled_seed1", "sampled_seed2", "sampled_seed3"]
JA = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
STRIP = "\"'“”‘’「」『』()（）[]［］【】<>《》*` \t\r\n"
TRAIL = ".。,、!?！？"
B, SEED = 10_000, 20261129
DISPLAY = {"A-best-ternary-size": "A-IQ1_M (A-best)", "supp-A-IQ2_XXS": "A-IQ2_XXS (参考・事前登録外)"}


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip()
    prev = None
    while prev != s:
        prev = s
        s = s.strip(STRIP).rstrip(TRAIL).strip()
    return s.casefold()


def anomalies(case: dict, row: dict) -> list[str]:
    flags = list(output_diagnostics(row["response"])["flags"])
    if row["finish_reason"] == "length":
        flags.append("unterminated")
    if case["id"].startswith("jsquad") and JA.search(case["expected"]) and not JA.search(row["response"]):
        flags.append("no_japanese")
    return flags


def boot_ci(per_q: np.ndarray, idx: np.ndarray) -> list[float]:
    m = per_q[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load(label: str, run: str) -> dict[str, dict] | None:
    p = ROOT / "responses" / label / f"{run}.jsonl"
    if not p.exists():
        return None
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}


def main() -> None:
    cases = json.loads((ROOT / "cases_source_dev_quality.json").read_text(encoding="utf-8"))["instruction_cases"][
        "validation"
    ]
    ids = [c["id"] for c in cases]
    arms = json.loads((ROOT / "ARMS.json").read_text(encoding="utf-8"))
    kl = {}
    for label, src in arms.items():
        if src.get("arm_json") and src["arm_json"] != "None":
            r = json.loads(Path(src["arm_json"]).read_text(encoding="utf-8"))
            kl[label] = {"arm": r["arm"], "bytes": r["bytes"], "kl_primary": r["kl_primary"]}
    kl["BF16"] = {"arm": "BF16", "bytes": Path(arms["BF16"]["gguf"]).stat().st_size, "kl_primary": 0.0}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), size=(B, len(ids)))
    data: dict[str, dict] = {}
    result: dict[str, dict] = {}
    for label in ORDER:
        g = load(label, "greedy")
        if g is None:
            continue
        runs = {"greedy": g, **{s: load(label, s) for s in SAMPLED}}
        if label == "Q4_K_M":
            runs["greedy_repeat"] = load(label, "greedy_repeat")
        data[label] = runs
        res = {**kl.get(label, {}), "label": label}
        for run_name, rows in runs.items():
            if rows is None:
                continue
            strict = np.array([rows[c["id"]]["response"] == c["expected"] for c in cases], float)
            norm = np.array([normalize(rows[c["id"]]["response"]) == normalize(c["expected"]) for c in cases], float)
            flags = [anomalies(c, rows[c["id"]]) for c in cases]
            counts = {
                f: sum(f in fl for fl in flags)
                for f in ("empty", "symbols_only", "repeated_unit", "unterminated", "no_japanese")
            }
            res[run_name] = {
                "strict": float(strict.mean()),
                "strict_ci": boot_ci(strict, idx),
                "normalized": float(norm.mean()),
                "normalized_ci": boot_ci(norm, idx),
                "anomalies": counts,
                "anomaly_cases": sum(bool(fl) for fl in flags),
            }
            en = np.array([c["id"].startswith("squad") for c in cases])
            res[run_name]["strict_en"] = float(strict[en].mean())
            res[run_name]["strict_ja"] = float(strict[~en].mean())
            res[run_name]["normalized_en"] = float(norm[en].mean())
            res[run_name]["normalized_ja"] = float(norm[~en].mean())
        sampled = [runs[s] for s in SAMPLED if runs.get(s)]
        if len(sampled) == 3:
            pq = np.array(
                [
                    np.mean([normalize(r[c["id"]]["response"]) == normalize(c["expected"]) for r in sampled])
                    for c in cases
                ]
            )
            res["sampled_mean_normalized"] = float(pq.mean())
            res["sampled_mean_normalized_ci"] = boot_ci(pq, idx)
            res["sampled_anomaly_total"] = sum(res[s]["anomaly_cases"] for s in SAMPLED)
        result[label] = res
    if "Q4_K_M" in data and data["Q4_K_M"].get("greedy_repeat"):
        a, b = data["Q4_K_M"]["greedy"], data["Q4_K_M"]["greedy_repeat"]
        result["_determinism_check_Q4_K_M"] = {
            "identical_responses": sum(a[i]["response"] == b[i]["response"] for i in ids),
            "of": len(ids),
        }
    if "BF16" in data:
        ref = {
            k: np.array(vals)
            for k, vals in {
                "strict": [data["BF16"]["greedy"][c["id"]]["response"] == c["expected"] for c in cases],
                "normalized": [
                    normalize(data["BF16"]["greedy"][c["id"]]["response"]) == normalize(c["expected"]) for c in cases
                ],
            }.items()
        }
        for label in data:
            if label == "BF16":
                continue
            g = data[label]["greedy"]
            for metric, fn in (
                ("strict", lambda r, c: r == c["expected"]),
                ("normalized", lambda r, c: normalize(r) == normalize(c["expected"])),
            ):
                x = np.array([fn(g[c["id"]]["response"], c) for c in cases], float) - ref[metric].astype(float)
                result[label][f"greedy_{metric}_diff_vs_bf16"] = float(x.mean())
                result[label][f"greedy_{metric}_diff_vs_bf16_ci"] = boot_ci(x, idx)
            result[label]["greedy_same_as_bf16"] = sum(
                g[i]["response"] == data["BF16"]["greedy"][i]["response"] for i in ids
            )
    (ROOT / "P4_RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_review(cases, data, result)
    for label in ORDER:
        if label in result:
            r = result[label]
            print(
                f"{label:22s} {r.get('arm', ''):22s} strict {r['greedy']['strict']:.3f} norm {r['greedy']['normalized']:.3f} "
                f"sampled {r.get('sampled_mean_normalized', float('nan')):.3f} anomalies g{r['greedy']['anomaly_cases']} s{r.get('sampled_anomaly_total')}"
            )


def split_prompt(prompt: str) -> tuple[str, str]:
    for p_key, q_key in (("\nPassage: ", "\nQuestion: "), ("\n文章: ", "\n質問: ")):
        if p_key in prompt and q_key in prompt:
            passage = prompt.split(p_key, 1)[1].rsplit(q_key, 1)[0]
            return passage, prompt.rsplit(q_key, 1)[1]
    return prompt, ""


def verdict(resp: str, expected: str) -> tuple[str, str]:
    if resp == expected:
        return "ok", "完全一致"
    if normalize(resp) == normalize(expected):
        return "near", "正規化で一致"
    if normalize(expected) and normalize(expected) in normalize(resp):
        return "contains", "正解を含む"
    return "ng", "不一致"


def esc(s: str) -> str:
    return html.escape(s).replace("\n", "<span class=nl>&#8629;</span><br>") if s else "<span class=empty>(空)</span>"


def write_review(cases: list[dict], data: dict, result: dict) -> None:
    labels = [x for x in ORDER if x in data]
    rows_html = []
    for label in labels:
        r = result[label]
        g = r["greedy"]
        rows_html.append(
            f"<tr><td class=lab>{html.escape(DISPLAY.get(label, label))}</td><td>{html.escape(r.get('arm', ''))}</td><td class=num>{r.get('bytes', 0) / 1e9:.3f}</td>"
            f"<td class=num>{r.get('kl_primary', 0):.4f}</td><td class=num>{g['strict'] * 100:.1f}</td><td class=num>{g['normalized'] * 100:.1f}</td>"
            f"<td class=num>{g['normalized_en'] * 100:.0f} / {g['normalized_ja'] * 100:.0f}</td>"
            f"<td class=num>{r.get('sampled_mean_normalized', float('nan')) * 100:.1f}</td><td class=num>{g['anomaly_cases']} / {r.get('sampled_anomaly_total', '-')}</td></tr>"
        )
    cards = []
    for n, c in enumerate(cases, 1):
        passage, question = split_prompt(c["prompt"])
        lang = "ja" if c["id"].startswith("jsquad") else "en"
        greedy = {label: data[label]["greedy"][c["id"]]["response"] for label in labels}
        distinct = len({normalize(v) for v in greedy.values()})
        bf16_ok = "BF16" in greedy and verdict(greedy["BF16"], c["expected"])[0] != "ng"
        trs = []
        for label in labels:
            row = data[label]["greedy"][c["id"]]
            cls, txt = verdict(row["response"], c["expected"])
            flags = anomalies(c, row)
            samp = []
            for s in SAMPLED:
                srow = (data[label].get(s) or {}).get(c["id"])
                if srow:
                    scls, _ = verdict(srow["response"], c["expected"])
                    samp.append(f"<div class='s {scls}'>{esc(srow['response'])}</div>")
            trs.append(
                f"<tr class='{cls}'><td class=lab>{html.escape(DISPLAY.get(label, label))}</td><td><span class='badge {cls}'>{txt}</span>"
                + "".join(f"<span class='badge flag'>{html.escape(f)}</span>" for f in flags)
                + f"</td><td class=resp>{esc(row['response'])}</td><td class=samp>{''.join(samp)}</td></tr>"
            )
        cards.append(
            f"<section class=card data-lang={lang} data-distinct={distinct} data-bf16ok={int(bf16_ok)}>"
            f"<h3>#{n} <span class=lang>{lang.upper()}</span> <code>{html.escape(c['id'])}</code></h3>"
            f"<p class=q><b>質問</b> {html.escape(question)}</p><p class=exp><b>正解</b> {esc(c['expected'])}</p>"
            f"<details><summary>本文を表示</summary><p class=passage>{html.escape(passage)}</p></details>"
            f"<table class=resp-table><thead><tr><th>arm</th><th>判定（貪欲）</th><th>貪欲デコードの応答</th><th>サンプリング seed 1 / 2 / 3</th></tr></thead><tbody>{''.join(trs)}</tbody></table></section>"
        )
    det = result.get("_determinism_check_Q4_K_M")
    det_txt = (
        f"Q4_K_M の貪欲デコードを2回実行し、{det['identical_responses']}/{det['of']} 問で応答が完全に一致。"
        if det
        else ""
    )
    page = f"""<!doctype html><html lang=ja><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>P4 生成比較</title><style>
:root{{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#deded8;--card:#fff;--ok:#e3f3e6;--okf:#1f6b33;--near:#eef4dc;--nearf:#56661c;--con:#fdf2d8;--conf:#7a5600;--ng:#fbe5e3;--ngf:#9b2a1f;--flag:#ece6f7;--flagf:#4f3a86}}
@media (prefers-color-scheme:dark){{:root{{--bg:#181816;--fg:#e9e9e4;--mute:#9a9a92;--line:#34342f;--card:#20201d;--ok:#1d3a24;--okf:#9fe0ae;--near:#2e3618;--nearf:#cfe08f;--con:#3a3016;--conf:#f0cf7c;--ng:#43201c;--ngf:#f4a79c;--flag:#2d2640;--flagf:#c9b8f2}}}}
body{{background:var(--bg);color:var(--fg);font:14px/1.55 system-ui,"Segoe UI","Hiragino Sans","Yu Gothic UI",sans-serif;margin:0;padding:16px}}
main{{max-width:1200px;margin:auto}} h1{{font-size:20px}} h3{{font-size:15px;margin:0 0 6px}} code{{font-size:12px;color:var(--mute)}}
table{{border-collapse:collapse;width:100%}} th,td{{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}}
.num{{text-align:right;font-variant-numeric:tabular-nums}} .lab{{white-space:nowrap;font-weight:600}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}}
.lang{{font-size:11px;border:1px solid var(--line);border-radius:4px;padding:0 4px}} .q,.exp{{margin:4px 0}} .passage{{color:var(--mute);white-space:pre-wrap}}
.badge{{display:inline-block;border-radius:4px;padding:0 5px;margin:0 3px 2px 0;font-size:12px;white-space:nowrap}}
.badge.ok{{background:var(--ok);color:var(--okf)}} .badge.near{{background:var(--near);color:var(--nearf)}} .badge.contains{{background:var(--con);color:var(--conf)}} .badge.ng{{background:var(--ng);color:var(--ngf)}} .badge.flag{{background:var(--flag);color:var(--flagf)}}
.resp{{font-family:ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;max-width:420px}}
.samp{{font-family:ui-monospace,Consolas,monospace;font-size:12px;max-width:360px;word-break:break-word}} .s{{border-left:3px solid var(--line);padding-left:5px;margin-bottom:3px;max-height:4.8em;overflow:auto}}
.s.ok{{border-color:var(--okf)}} .s.near{{border-color:var(--nearf)}} .s.contains{{border-color:var(--conf)}} .s.ng{{border-color:var(--ngf)}}
.nl{{color:var(--mute)}} .empty{{color:var(--mute);font-style:italic}} .controls label{{margin-right:14px;white-space:nowrap}} .note{{color:var(--mute)}}
.table-wrap,.card{{overflow-x:auto}}
</style></head><body><main>
<h1>M1 P4：量子化 arm ごとの生成比較（64問）</h1>
<p class=note>SQuAD 32問（EN）と JSQuAD 32問（JA）。どれも本文から答えを抜き出す短答問題。各 arm は llama-server（Vulkan）で同じ条件で生成した。
主結果は貪欲デコード（temperature 0）。右の列は seed を変えたサンプリング3回（temperature 1.0, top_k 64, top_p 0.95）。{det_txt}</p>
<p class=note>判定：<span class='badge ok'>完全一致</span>は応答が正解と文字単位で同じ。<span class='badge near'>正規化で一致</span>は NFKC・前後の空白・引用符・括弧・末尾の句読点・大文字小文字を無視すると一致。
<span class='badge contains'>正解を含む</span>は参考表示（採点には使わない）。<span class='badge flag'>flag</span>は異常（empty / repeated_unit / unterminated = 128 token で止まらず / no_japanese = 日本語の答えに日本語が無い）。</p>
<div class=table-wrap><table><thead><tr><th>arm</th><th>GGUF</th><th class=num>GB</th><th class=num>KL主</th><th class=num>完全一致%</th><th class=num>正規化一致%</th><th class=num>EN / JA %</th><th class=num>サンプリング平均%</th><th class=num>異常 貪欲/サンプル計</th></tr></thead><tbody>{"".join(rows_html)}</tbody></table></div>
<p class=note>64問では、正答率の差が約10ポイントより小さいと区別できない。勝ちの判定は KL で行う。</p>
<div class=controls><label><input type=radio name=lang value=all checked> 全問</label><label><input type=radio name=lang value=en> EN</label><label><input type=radio name=lang value=ja> JA</label>
<label><input type=checkbox id=dis> arm 間で応答が割れた問題だけ</label><label><input type=checkbox id=bok> BF16 が正解した問題だけ</label> <span id=cnt class=note></span></div>
{"".join(cards)}
</main><script>
function f(){{const l=document.querySelector('input[name=lang]:checked').value,d=document.getElementById('dis').checked,b=document.getElementById('bok').checked;let n=0;
document.querySelectorAll('.card').forEach(c=>{{const s=(l==='all'||c.dataset.lang===l)&&(!d||+c.dataset.distinct>1)&&(!b||c.dataset.bf16ok==='1');c.style.display=s?'':'none';n+=s}});
document.getElementById('cnt').textContent=n+' 問を表示';}}
document.querySelectorAll('input').forEach(i=>i.addEventListener('change',f));f();
</script></body></html>"""
    (ROOT / "REVIEW.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
