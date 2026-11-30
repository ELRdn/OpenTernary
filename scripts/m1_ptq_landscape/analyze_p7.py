"""Aggregate P7 (QAT three series): table, preregistered interpretation tests, G1-QAT / G6-QAT / G2-QAT.

Run with E:/OpenTernary/tools/venv-plot (numpy + matplotlib).
"""

import json
import re
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p2-ladder")
sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p4-gen")
import score_p4 as sp  # noqa: E402
from analyze_p2 import RUN, boot, ci  # noqa: E402

P7 = RUN / "p7-qat"
FIG = P7 / "figures"
ADD = json.loads((RUN / "PREREGISTRATION_ADDENDUM_P7.json").read_text(encoding="utf-8"))
TYPES = ADD["arms"]["types"]
MOBILE = Path(r"E:\OpenTernary\models\gemma-4-E2B-it-qat-mobile-transformers@dd693ff4\model.safetensors")
SERIES = {
    "s0": ("S0 no QAT (gemma-4-E2B-it)", "tab:gray", "s"),
    "s1": ("S1 Q4_0 QAT (fixed source)", "tab:blue", "o"),
    "s2": ("S2 mobile QAT (2/4-bit, decoded)", "tab:red", "^"),
}
GEN_LABELS = ["reference", "Q4_0", "Q4_K_M", "IQ3_M", "Q2_K", "IQ2_M", "IQ2_XXS", "TQ2_0"]
LANGS = ("en", "ja")
YMAX = 3000.0


def native_text_bytes() -> int:
    with MOBILE.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    dead = re.compile(r".*\.layers\.(1[5-9]|2\d|3[0-4])\.self_attn\.(k_proj|v_proj|k_norm)\..*")  # amendment v2
    return sum(v["data_offsets"][1] - v["data_offsets"][0] for k, v in h.items()
               if ("language_model" in k or k.startswith("lm_head")) and not dead.fullmatch(k))  # fmt: skip


def arms(s: str) -> list[dict]:
    out = []
    if s == "s1":
        src = [
            (RUN / "p2-ladder" / "arms" / f"{'imx_all' if k == 'imx' else 'noimx'}-{t}", k, t)
            for t in TYPES
            for k in ("imx", "noimx")
        ]
    else:
        src = [(P7 / s / "arms" / f"{k}-{t}", k, t) for t in TYPES for k in ("imx", "noimx")]
    for d, kind, t in src:
        p = d / "ARM.json"
        if not p.exists():
            continue
        a = json.loads(p.read_text(encoding="utf-8"))
        if a["status"] != "COMPLETE":
            out.append({"series": s, "kind": kind, "type": t, "status": a["status"]})
            continue
        b = {lang: boot(d / f"{lang}.json", lang) for lang in LANGS}
        kb = (b["en"]["kl"] + b["ja"]["kl"]) / 2
        out.append({
            "series": s, "kind": kind, "type": t, "status": "COMPLETE", "bytes": a["bytes"], "gb": a["bytes"] / 1e9,
            "kl_own": a["kl_primary"], "kl_own_ci95": ci(kb), "_kb": kb,
            **{f"ppl_{lang}": a[lang]["ppl"] for lang in LANGS},
            **{f"ppl_{lang}_ci95": ci(np.exp(b[lang]["nll"])) for lang in LANGS},
            **{f"top1_{lang}": a[lang]["top1_agreement"] for lang in LANGS},
        })  # fmt: skip
    return out


def references(native: int) -> dict[str, dict]:
    r = {}
    for s in ("s0", "s2"):
        p = P7 / s / "ref" / "REF.json"
        if p.exists():
            x = json.loads(p.read_text())
            v = json.loads(
                (p.parent / "STRIP_VERIFY.json").read_text()
            )  # amendment v2: plotted size is the stripped file
            r[s] = {"gguf_bytes": v["bytes"], **{f"ppl_{lang}": x[lang]["ppl_save"] for lang in LANGS}}
    p1 = {lang: json.loads((RUN / "p1-baseline" / f"bf16_save_{lang}.json").read_text())["ppl"] for lang in LANGS}
    r["s1"] = {"gguf_bytes": 9273528416, **{f"ppl_{lang}": p1[lang] for lang in LANGS}}
    if "s2" in r:
        r["s2"]["native_bytes"] = native
    return r


def front(rows: list[dict], key: str) -> list[dict]:
    f, best = [], float("inf")
    for r in sorted(rows, key=lambda r: r["bytes"]):
        if r[key] < best:
            best = r[key]
            f.append(r)
    return f


def tests(rows: dict[str, list[dict]]) -> list[dict]:
    def get(s, kind, t):
        return next((r for r in rows[s] if r["kind"] == kind and r["type"] == t and r["status"] == "COMPLETE"), None)

    out = []
    for kind in ("imx", "noimx"):
        a, b = get("s1", kind, "Q4_0"), get("s0", kind, "Q4_0")
        if a and b:
            out.append({
                "claim": f"QAT makes Q4_0 strong ({kind})", "s1": a["kl_own_ci95"], "s0": b["kl_own_ci95"],
                "paired_s1_minus_s0_ci95": ci(a["_kb"] - b["_kb"]),
                "holds": a["kl_own_ci95"][1] < b["kl_own_ci95"][0],
            })  # fmt: skip
    for t in ("Q2_K", "IQ2_M", "IQ2_XS", "IQ2_XXS", "IQ1_M"):
        a, b = get("s2", "imx", t), get("s1", "imx", t)
        if a and b:
            out.append({
                "claim": f"2-bit QAT survives llama.cpp quantization ({t} imx)", "s2": a["kl_own_ci95"], "s1": b["kl_own_ci95"],
                "paired_s2_minus_s1_ci95": ci(a["_kb"] - b["_kb"]),
                "holds": a["kl_own_ci95"][1] < b["kl_own_ci95"][0],
            })  # fmt: skip
    return out


def generation() -> dict[str, dict]:
    cases = json.loads(sp.ROOT.joinpath("cases_source_dev_quality.json").read_text(encoding="utf-8"))[
        "instruction_cases"
    ]["validation"]
    idx = np.random.default_rng(sp.SEED).integers(0, len(cases), size=(sp.B, len(cases)))
    dirs = {
        "s0": {lab: P7 / "s0" / "gen" / "responses" / lab for lab in GEN_LABELS},
        "s1": {**{lab: RUN / "p4-gen" / "responses" / lab for lab in GEN_LABELS if lab not in ("reference", "Q2_K")},
               "reference": RUN / "p4-gen" / "responses" / "BF16", "Q2_K": P7 / "s1" / "gen" / "responses" / "Q2_K"},
        "s2": {lab: P7 / "s2" / "gen" / "responses" / lab for lab in GEN_LABELS},
    }  # fmt: skip
    res: dict[str, dict] = {}
    for s, labs in dirs.items():
        res[s] = {}
        for lab, d in labs.items():
            runs = {}
            for rn in ("greedy", *sp.SAMPLED):
                p = d / f"{rn}.jsonl"
                if p.exists():
                    runs[rn] = {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}
            if len(runs) < 4:
                continue
            g = np.array(
                [sp.normalize(runs["greedy"][c["id"]]["response"]) == sp.normalize(c["expected"]) for c in cases], float
            )
            pq = np.array(
                [
                    np.mean(
                        [
                            sp.normalize(runs[rn][c["id"]]["response"]) == sp.normalize(c["expected"])
                            for rn in sp.SAMPLED
                        ]
                    )
                    for c in cases
                ]
            )
            anom = sum(bool(sp.anomalies(c, runs[rn][c["id"]])) for rn in runs for c in cases)
            parse_err = sum(
                runs[rn][c["id"]]["finish_reason"] == "server_parse_error" for rn in runs for c in cases
            )  # amendment v3
            res[s][lab] = {"greedy_normalized": float(g.mean()), "greedy_normalized_ci": sp.boot_ci(g, idx),
                           "sampled_mean_normalized": float(pq.mean()), "sampled_mean_normalized_ci": sp.boot_ci(pq, idx),
                           "anomalous_responses_of_256": anom, "server_parse_errors_of_256": parse_err, "_g": g}  # fmt: skip
        if "reference" in res[s]:
            ref = res[s]["reference"]["_g"]
            for lab, r in res[s].items():
                if lab != "reference":
                    r["greedy_diff_vs_own_reference_ci"] = sp.boot_ci(r["_g"] - ref, idx)
    return res


def main() -> None:
    FIG.mkdir(exist_ok=True)
    native = native_text_bytes()
    rows = {s: arms(s) for s in SERIES}
    refs = references(native)
    gen = generation()
    t = tests(rows)
    clean = lambda x: {k: v for k, v in x.items() if not k.startswith("_")}  # noqa: E731
    table = {
        "references": refs,
        "arms": {s: [clean(r) for r in v] for s, v in rows.items()},
        "interpretation_tests": t,
        "generation": {s: {k: clean(v) for k, v in d.items()} for s, d in gen.items()},
    }
    (P7 / "P7_TABLE.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    md = [
        "| 系列 | arm | GB | KL自基準 (95%CI) | PPL EN | PPL JA | top1 EN | top1 JA |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for s in SERIES:
        ref = refs.get(s)
        if ref:
            md.append(
                f"| {s} | 基準 | {ref['gguf_bytes'] / 1e9:.3f} | 0 | {ref['ppl_en']:.3f} | {ref['ppl_ja']:.3f} | 100 | 100 |"
            )
        for r in sorted((r for r in rows[s] if r["status"] == "COMPLETE"), key=lambda r: r["bytes"]):
            md.append(
                f"| {s} | {r['kind']}-{r['type']} | {r['gb']:.3f} | {r['kl_own']:.4f} ({r['kl_own_ci95'][0]:.4f}–{r['kl_own_ci95'][1]:.4f}) | "
                f"{r['ppl_en']:.3f} | {r['ppl_ja']:.3f} | {100 * r['top1_en']:.1f} | {100 * r['top1_ja']:.1f} |"
            )
        md += [
            f"| {s} | {r['kind']}-{r['type']} | — | {r['status']} | | | | |"
            for r in rows[s]
            if r["status"] != "COMPLETE"
        ]
    md += [
        "",
        f"S2 の mobile 形式でのテキスト部サイズ: {native / 1e9:.3f} GB（llama.cpp ではこのサイズで動かない）",
        "",
    ]
    md += ["| 事前登録の判定 | 結果 | 片側 (95%CI) | もう片側 (95%CI) | 対応差 (95%CI) |", "|---|:-:|---|---|---|"]
    for x in t:
        a, b = [v for k, v in x.items() if k in ("s0", "s1", "s2")]
        d = next(v for k, v in x.items() if k.startswith("paired"))
        md.append(
            f"| {x['claim']} | {'成立' if x['holds'] else '不成立'} | {a[0]:.4f}–{a[1]:.4f} | {b[0]:.4f}–{b[1]:.4f} | {d[0]:+.4f}–{d[1]:+.4f} |"
        )
    md += [
        "",
        "| 系列 | 生成 arm | 貪欲 正規化EM (95%CI) | サンプリング3回平均 (95%CI) | 自基準との差 (貪欲) | 異常応答 /256 |",
        "|---|---|---|---|---|---:|",
    ]
    for s in SERIES:
        for lab in GEN_LABELS:
            r = gen.get(s, {}).get(lab)
            if r:
                dci = r.get("greedy_diff_vs_own_reference_ci")
                md.append(
                    f"| {s} | {lab} | {100 * r['greedy_normalized']:.1f} ({100 * r['greedy_normalized_ci'][0]:.1f}–{100 * r['greedy_normalized_ci'][1]:.1f}) | "
                    f"{100 * r['sampled_mean_normalized']:.1f} ({100 * r['sampled_mean_normalized_ci'][0]:.1f}–{100 * r['sampled_mean_normalized_ci'][1]:.1f}) | "
                    f"{'—' if dci is None else f'{100 * dci[0]:+.1f}–{100 * dci[1]:+.1f}'} | {r['anomalous_responses_of_256']} |"
                )
    (P7 / "P7_TABLE.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # G1-QAT: PPL vs bytes
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, lang in zip(axes, LANGS, strict=True):
        for s, (name, c, m) in SERIES.items():
            pts = [r for r in rows[s] if r["status"] == "COMPLETE"]
            if not pts:
                continue
            ax.scatter(
                [r["gb"] for r in pts], [min(r[f"ppl_{lang}"], YMAX) for r in pts], color=c, marker=m, s=18, alpha=0.6
            )
            for r in pts:
                if r[f"ppl_{lang}"] > YMAX:  # off-scale (TQ2_0, S2 IQ2_M JA): pinned at the top edge with its value
                    ax.annotate(
                        f"{r['type']} {r[f'ppl_{lang}']:.1e}",
                        (r["gb"], YMAX),
                        fontsize=6,
                        color=c,
                        rotation=90,
                        va="top",
                        ha="right",
                    )
            f = front(pts, f"ppl_{lang}")
            ax.step(
                [r["gb"] for r in f] + [5.6],
                [r[f"ppl_{lang}"] for r in f] + [f[-1][f"ppl_{lang}"]],
                where="post",
                color=c,
                lw=1.2,
                label=name,
            )
            ref = refs.get(s)
            if ref:
                ax.axhline(ref[f"ppl_{lang}"], color=c, ls=":", lw=0.8)
                if s == "s2":
                    ax.scatter(
                        [ref["native_bytes"] / 1e9],
                        [ref[f"ppl_{lang}"]],
                        color=c,
                        marker="*",
                        s=160,
                        zorder=5,
                        label="S2 at its mobile-native text size (not runnable in llama.cpp)",
                    )
        ax.set_yscale("log")
        ax.set_xlim(1.6, 5.6)
        ax.set_ylim(25, YMAX * 1.3)
        ax.set_xlabel(
            f"GGUF file size (GB); dotted = own reference PPL; PPL > {YMAX:.0f} pinned at top (S0/S1 TQ2_0 overlap)"
        )
        ax.set_ylabel(f"PPL on m1-dev-v1 {lang.upper()} (log)")
        ax.set_title(f"G1-QAT ({lang.upper()}): full-file PTQ ladder per checkpoint")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "G1_QAT_ppl_vs_bytes.png", dpi=150)
    plt.close(fig)

    # G6-QAT: KL vs own reference
    fig, ax = plt.subplots(figsize=(10, 6))
    for s, (name, c, m) in SERIES.items():
        pts = [r for r in rows[s] if r["status"] == "COMPLETE"]
        if not pts:
            continue
        yerr = np.array([[r["kl_own"] - r["kl_own_ci95"][0], r["kl_own_ci95"][1] - r["kl_own"]] for r in pts]).T
        ax.errorbar(
            [r["gb"] for r in pts],
            [r["kl_own"] for r in pts],
            yerr=yerr,
            fmt=m,
            color=c,
            ms=4,
            capsize=2,
            lw=0.7,
            alpha=0.8,
        )
        for r in pts:
            ax.annotate(
                r["type"] + ("*" if r["kind"] == "noimx" else ""),
                (r["gb"], r["kl_own"]),
                fontsize=6,
                color=c,
                xytext=(2, 2),
                textcoords="offset points",
            )
        f = front(pts, "kl_own")
        ax.step(
            [r["gb"] for r in f] + [5.6],
            [r["kl_own"] for r in f] + [f[-1]["kl_own"]],
            where="post",
            color=c,
            lw=1.2,
            label=name,
        )
    if "s2" in refs:
        ax.axvline(
            refs["s2"]["native_bytes"] / 1e9,
            color="tab:red",
            ls="--",
            lw=0.8,
            label="S2 mobile-native text size (KL 0 by definition)",
        )
    ax.set_yscale("log")
    ax.set_xlim(1.6, 5.6)
    ax.set_xlabel("GGUF file size (GB); * = no imatrix")
    ax.set_ylabel("KL(own reference || arm), mean of EN and JA (log)")
    ax.set_title("G6-QAT: how much llama.cpp PTQ damages each checkpoint")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G6_QAT_kl_vs_bytes.png", dpi=150)
    plt.close(fig)

    # G2-QAT: generation accuracy
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    x = np.arange(len(GEN_LABELS))
    for ax, key, title in (
        (axes[0], "greedy_normalized", "greedy"),
        (axes[1], "sampled_mean_normalized", "sampled x3 mean"),
    ):
        for i, (s, (name, c, _m)) in enumerate(SERIES.items()):
            v = np.array([gen.get(s, {}).get(lab, {}).get(key, np.nan) for lab in GEN_LABELS])
            lo = np.array([gen.get(s, {}).get(lab, {}).get(key + "_ci", [np.nan, np.nan])[0] for lab in GEN_LABELS])
            hi = np.array([gen.get(s, {}).get(lab, {}).get(key + "_ci", [np.nan, np.nan])[1] for lab in GEN_LABELS])
            ax.bar(
                x + (i - 1) * 0.27,
                100 * v,
                0.27,
                yerr=100 * np.vstack([v - lo, hi - v]),
                capsize=2,
                color=c,
                label=name,
            )
        ax.set_xticks(x, ["own ref." if lab == "reference" else lab for lab in GEN_LABELS], fontsize=8)
        ax.set_title(f"G2-QAT: normalized EM, {title} (64 cases, 95% CI)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy %")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G2_QAT_task_accuracy.png", dpi=150)
    plt.close(fig)
    print(json.dumps({"native_text_bytes": native, "tests": [dict(x) for x in t]}, indent=1))


if __name__ == "__main__":
    main()
