"""Aggregate P2 arms: table with cluster-bootstrap CIs, Pareto front, best-PTQ-at-bytes line, figures G1/G3/G5/G6.

Run with E:/OpenTernary/tools/venv-plot (numpy + matplotlib).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN = Path(r"E:\OpenTernary\runs\gemma4-ptq-landscape-001")
ROOT = RUN / "p2-ladder"
FIG = ROOT / "figures"
PRE = json.loads((RUN / "PREREGISTRATION.json").read_text(encoding="utf-8"))
ST = PRE["statistics"]
N_PARAMS = 4628569635
BF16_BYTES = 9273528416
COMPARISON_A_SIZES_GB = {"A-TQ1_0 (est.)": 2.71, "A-TQ2_0 (est.)": 2.79, "A-IQ3_M (est.)": 3.16}


def clusters(language: str) -> np.ndarray:
    meta = json.loads((RUN / "p1-dev" / "DEV_MANIFEST.json").read_text(encoding="utf-8"))["languages"][language]["sequences_meta"]
    ids = {d: i for i, d in enumerate(dict.fromkeys(m["document_id"] for m in meta))}
    return np.array([ids[m["document_id"]] for m in meta])


CL = {lang: clusters(lang) for lang in ("en", "ja")}
RNG_IDX = {}
for i, lang in enumerate(("en", "ja")):
    n = CL[lang].max() + 1
    RNG_IDX[lang] = np.random.default_rng(ST["seed"] + i).integers(0, n, size=(ST["resamples"], n))


def boot(path: Path, language: str) -> dict:
    docs = json.loads(path.read_text())["documents"]
    s = np.zeros((CL[language].max() + 1, 3))
    for c, d in zip(CL[language], docs, strict=True):
        s[c] += (d["nll_sum"], d["kl_sum"], d["scored_tokens"])
    r = s[RNG_IDX[language]].sum(axis=1)
    return {"nll": r[:, 0] / r[:, 2], "kl": r[:, 1] / r[:, 2]}


def ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main() -> None:
    FIG.mkdir(exist_ok=True)
    bf16 = {lang: boot(RUN / "p1-baseline" / f"bf16_self_{lang}.json", lang) for lang in ("en", "ja")}
    bf16_ppl = {lang: json.loads((RUN / "p1-baseline" / f"bf16_save_{lang}.json").read_text())["ppl"] for lang in ("en", "ja")}
    rows, other, kl_boot = [], [], {}
    for path in sorted((ROOT / "arms").glob("*/ARM.json")):
        a = json.loads(path.read_text(encoding="utf-8"))
        if a["status"] != "COMPLETE":
            other.append({"arm": a["arm"], "status": a["status"]})
            continue
        b = {lang: boot(path.parent / f"{lang}.json", lang) for lang in ("en", "ja")}
        kl_boot[(a["series"], a["type"])] = (b["en"]["kl"] + b["ja"]["kl"]) / 2
        row = {
            "arm": a["arm"], "series": a["series"], "type": a["type"], "bytes": a["bytes"],
            "gb": a["bytes"] / 1e9, "bpw": 8 * a["bytes"] / N_PARAMS, "kl_primary": a["kl_primary"],
            "kl_primary_ci95": ci((b["en"]["kl"] + b["ja"]["kl"]) / 2),
        }
        for lang in ("en", "ja"):
            row[f"ppl_pct_{lang}"] = 100 * (a[lang]["ppl"] / bf16_ppl[lang] - 1)
            row[f"ppl_pct_{lang}_ci95"] = ci(100 * (np.exp(b[lang]["nll"] - bf16[lang]["nll"]) - 1))
            row[f"kl_{lang}"] = a[lang]["kl_mean"]
            row[f"kl_p99_{lang}"] = a[lang]["kl_p99"]
            row[f"top1_{lang}"] = a[lang]["top1_agreement"]
        sp = a.get("speed_vulkan")
        row["pp512"] = sp["pp512"]["avg_ts"] if isinstance(sp, dict) else None
        row["tg128"] = sp["tg128"]["avg_ts"] if isinstance(sp, dict) else None
        rows.append(row)
    rows.sort(key=lambda r: r["bytes"])

    ladder = [r for r in rows if r["series"] in ("imx_all", "noimx")]
    front, best = [], float("inf")
    for r in ladder:
        if r["kl_primary"] < best:
            best = r["kl_primary"]
            front.append(r["arm"])
    for r in rows:
        r["pareto"] = r["arm"] in front
    line = [{"max_bytes": r["bytes"], "best_arm": r["arm"], "kl_primary": r["kl_primary"], "kl_primary_ci95": r["kl_primary_ci95"]} for r in ladder if r["pareto"]]
    g3 = PRE["arms"]["imatrix_source_comparison_g3"]
    g3_diff = []
    for qtype in g3["types"]:
        for source in g3["sources"]:
            if source != "imx_all" and (source, qtype) in kl_boot:
                diff = kl_boot[(source, qtype)] - kl_boot[("imx_all", qtype)]
                g3_diff.append({"type": qtype, "source": source, "minus": "imx_all", "kl_primary_diff_paired_ci95": ci(diff)})
    table = {"bf16_ppl": bf16_ppl, "arms": rows, "not_complete": other, "ptq_line": line, "g3_paired_vs_imx_all": g3_diff}
    (ROOT / "P2_TABLE.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    md = ["| arm | GB | bpw | KL主 (95%CI) | PPL% EN | PPL% JA | top1 EN | top1 JA | pp512 | tg128 | Pareto |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|:-:|"]
    for r in rows:
        md.append(
            f"| {r['arm']} | {r['gb']:.3f} | {r['bpw']:.2f} | {r['kl_primary']:.4f} ({r['kl_primary_ci95'][0]:.4f}–{r['kl_primary_ci95'][1]:.4f}) | "
            f"{r['ppl_pct_en']:+.2f} | {r['ppl_pct_ja']:+.2f} | {100 * r['top1_en']:.1f} | {100 * r['top1_ja']:.1f} | "
            f"{r['pp512'] or 0:.0f} | {r['tg128'] or 0:.0f} | {'*' if r['pareto'] else ''} |"
        )
    md += ["", "未完了の arm:"] + [f"- {o['arm']}: {o['status']}" for o in other]
    (ROOT / "P2_TABLE.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    style = {"imx_all": ("o", "tab:blue", "imatrix (imx_all)"), "noimx": ("s", "tab:orange", "no imatrix")}

    # G6: KL x bytes with the best-PTQ line and comparison-A size markers.
    fig, ax = plt.subplots(figsize=(10, 6))
    for series, (m, c, label) in style.items():
        pts = [r for r in ladder if r["series"] == series]
        if pts:
            ax.errorbar([r["gb"] for r in pts], [r["kl_primary"] for r in pts],
                        yerr=np.array([[r["kl_primary"] - r["kl_primary_ci95"][0], r["kl_primary_ci95"][1] - r["kl_primary"]] for r in pts]).T,
                        fmt=m, color=c, label=label, ms=5, capsize=2, lw=0.8)
    pf = [r for r in ladder if r["pareto"]]
    if pf:
        ax.step([r["gb"] for r in pf] + [5.1], [r["kl_primary"] for r in pf] + [pf[-1]["kl_primary"]], where="post", color="k", lw=1, alpha=0.6, label="best PTQ at <= bytes")
    for r in ladder:
        ax.annotate(r["type"], (r["gb"], r["kl_primary"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set_yscale("log")
    low = ax.get_ylim()[0]
    for label, gb in COMPARISON_A_SIZES_GB.items():
        ax.axvline(gb, ls=":", color="gray", lw=0.8)
        ax.text(gb, low, label, rotation=90, fontsize=6, va="bottom", color="gray")
    ax.set_xlim(2.2, 5.1)
    ax.set_xlabel("GGUF file size (GB); BF16 = 9.27 GB, KL 0")
    ax.set_ylabel("KL(BF16 || arm), mean of EN and JA (log)")
    ax.set_title("G6: Gemma 4 E2B PTQ ladder, full-vocab KL vs file size (m1-dev-v1, Vulkan)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G6_kl_vs_bytes.png", dpi=150)
    plt.close(fig)

    # G1: PPL change vs bpw, per language.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, lang in zip(axes, ("en", "ja"), strict=True):
        for series, (m, c, label) in style.items():
            pts = [r for r in ladder if r["series"] == series and r[f"ppl_pct_{lang}"] < 1e4]
            if pts:
                ax.plot([r["bpw"] for r in pts], [r[f"ppl_pct_{lang}"] for r in pts], m + "-", color=c, label=label, ms=4, lw=0.8)
                for r in pts:
                    ax.annotate(r["type"], (r["bpw"], r[f"ppl_pct_{lang}"]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        off = [r["arm"] for r in ladder if r[f"ppl_pct_{lang}"] >= 1e4]
        if off:
            ax.text(0.02, 0.98, "collapsed, off scale (>1e4%): " + ", ".join(off), transform=ax.transAxes, fontsize=7, va="top")
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_xlabel("bits per weight (file bytes x 8 / all params)")
        ax.set_title(f"G1: PPL change vs BF16 ({lang.upper()})")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("PPL change % (symlog)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G1_ppl_vs_bpw.png", dpi=150)
    plt.close(fig)

    # G5: speed vs size.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key in zip(axes, ("pp512", "tg128"), strict=True):
        for series, (m, c, label) in style.items():
            pts = [r for r in ladder if r["series"] == series and r[key]]
            ax.scatter([r["gb"] for r in pts], [r[key] for r in pts], marker=m, color=c, label=label, s=18)
            for r in pts:
                ax.annotate(r["type"], (r["gb"], r[key]), fontsize=5, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("GGUF file size (GB)")
        ax.set_ylabel(f"{key} tokens/s (Vulkan, RX 9070 XT)")
        ax.set_title(f"G5: {key} vs size")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G5_speed_vs_size.png", dpi=150)
    plt.close(fig)

    # G3: imatrix source comparison.
    by = {(r["series"], r["type"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / len(g3["sources"])
    for j, source in enumerate(g3["sources"]):
        xs, ys, err = [], [], []
        for i, qtype in enumerate(g3["types"]):
            r = by.get((source, qtype))
            if r:
                xs.append(i + j * width)
                ys.append(r["kl_primary"])
                err.append([r["kl_primary"] - r["kl_primary_ci95"][0], r["kl_primary_ci95"][1] - r["kl_primary"]])
        if xs:
            ax.bar(xs, ys, width, yerr=np.array(err).T, capsize=2, label=source)
    ax.set_xticks([i + 0.4 - width / 2 for i in range(len(g3["types"]))], g3["types"])
    ax.set_yscale("log")
    ax.set_ylabel("KL primary (log)")
    ax.set_title("G3: imatrix calibration source (800 chunks x 512 tokens each)")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "G3_imatrix_source.png", dpi=150)
    plt.close(fig)
    print(f"complete={len(rows)} other={len(other)} pareto={front}")


if __name__ == "__main__":
    main()
