"""Aggregate P3 comparison-A arms (CIs, A line) and draw G6 with comparison A overlaid on comparison B.

Run with E:/OpenTernary/tools/venv-plot (numpy + matplotlib).
"""

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, r"E:\OpenTernary\runs\gemma4-ptq-landscape-001\p2-ladder")
from analyze_p2 import N_PARAMS, RUN, boot, ci  # noqa: E402

ROOT = RUN / "p3-compA"
FIG = ROOT / "figures"


def main() -> None:
    FIG.mkdir(exist_ok=True)
    bf16_ppl = {
        lang: json.loads((RUN / "p1-baseline" / f"bf16_save_{lang}.json").read_text())["ppl"] for lang in ("en", "ja")
    }
    rows, other, kb = [], [], {}
    for path in sorted((ROOT / "arms").glob("*/ARM.json")):
        a = json.loads(path.read_text(encoding="utf-8"))
        if a["status"] != "COMPLETE":
            other.append(
                {"arm": a["arm"], "status": a["status"], "non_projection_identical": a.get("non_projection_identical")}
            )
            continue
        b = {lang: boot(path.parent / f"{lang}.json", lang) for lang in ("en", "ja")}
        kb[a["arm"]] = (b["en"]["kl"] + b["ja"]["kl"]) / 2
        row = {
            "arm": a["arm"],
            "series": a["series"],
            "type": a["type"],
            "bytes": a["bytes"],
            "gb": a["bytes"] / 1e9,
            "bpw": 8 * a["bytes"] / N_PARAMS,
            "projection_bytes": a["projection_bytes"],
            "projection_types": a["projection_types"],
            "projection_fallbacks": len(a["projection_fallbacks"]),
            "non_projection_identical": a["non_projection_identical"],
            "kl_primary": a["kl_primary"],
            "kl_primary_ci95": ci(kb[a["arm"]]),
        }
        for lang in ("en", "ja"):
            row[f"ppl_pct_{lang}"] = 100 * (a[lang]["ppl"] / bf16_ppl[lang] - 1)
            row[f"kl_{lang}"] = a[lang]["kl_mean"]
            row[f"top1_{lang}"] = a[lang]["top1_agreement"]
        sp = a.get("speed_vulkan")
        row["pp512"] = sp["pp512"]["avg_ts"] if isinstance(sp, dict) else None
        row["tg128"] = sp["tg128"]["avg_ts"] if isinstance(sp, dict) else None
        rows.append(row)
    rows.sort(key=lambda r: r["bytes"])
    front, best = [], float("inf")
    for r in rows:
        if r["kl_primary"] < best:
            best = r["kl_primary"]
            front.append(r["arm"])
    for r in rows:
        r["pareto"] = r["arm"] in front
    line = [
        {
            "max_bytes": r["bytes"],
            "best_arm": r["arm"],
            "kl_primary": r["kl_primary"],
            "kl_primary_ci95": r["kl_primary_ci95"],
        }
        for r in rows
        if r["pareto"]
    ]
    imx_vs_noimx = [
        {"type": t, "imx_minus_noimx_ci95": ci(kb[f"A-imx-{t}"] - kb[f"A-noimx-{t}"])}
        for t in ("Q4_K", "Q4_0", "Q8_0")
        if f"A-imx-{t}" in kb and f"A-noimx-{t}" in kb
    ]
    tq = {r["type"]: r for r in rows if r["type"] in ("TQ1_0", "TQ2_0")}
    targets = {}
    for t, r in tq.items():
        cands = [x for x in rows if x["bytes"] <= r["bytes"] and x["type"] not in ("TQ1_0", "TQ2_0")]
        if cands:
            bst = min(cands, key=lambda x: x["kl_primary"])
            targets[f"at_A-{t}_bytes"] = {
                "limit_bytes": r["bytes"],
                "best_arm": bst["arm"],
                "bytes": bst["bytes"],
                "kl_primary": bst["kl_primary"],
                "kl_primary_ci95": bst["kl_primary_ci95"],
            }
    p2 = json.loads((RUN / "p2-ladder" / "P2_TABLE.json").read_text(encoding="utf-8"))
    table = {
        "arms": rows,
        "not_complete": other,
        "a_line": line,
        "ternary_size_targets": targets,
        "imx_vs_noimx_paired": imx_vs_noimx,
    }
    (ROOT / "P3_TABLE.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    md = [
        "| arm | GB | 投影 GB | 投影の型 | KL主 (95%CI) | PPL% EN | PPL% JA | top1 EN | top1 JA | tg128 | Pareto |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|:-:|",
    ]
    for r in rows:
        types = ", ".join(f"{k}×{v}" for k, v in r["projection_types"].items())
        md.append(
            f"| {r['arm']} | {r['gb']:.3f} | {r['projection_bytes'] / 1e9:.3f} | {types} | {r['kl_primary']:.4f} ({r['kl_primary_ci95'][0]:.4f}–{r['kl_primary_ci95'][1]:.4f}) | "
            f"{r['ppl_pct_en']:+.2f} | {r['ppl_pct_ja']:+.2f} | {100 * r['top1_en']:.1f} | {100 * r['top1_ja']:.1f} | {r['tg128'] or 0:.0f} | {'*' if r['pareto'] else ''} |"
        )
    md += ["", "未完了・無効の arm:"] + ([f"- {o['arm']}: {o['status']}" for o in other] or ["- なし"])
    (ROOT / "P3_TABLE.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 6))
    b_rows = [r for r in p2["arms"] if r["series"] in ("imx_all", "noimx")]
    bf = [r for r in b_rows if r["pareto"]]
    ax.scatter(
        [r["gb"] for r in b_rows],
        [r["kl_primary"] for r in b_rows],
        s=14,
        color="tab:gray",
        alpha=0.5,
        label="B: full-file PTQ (all P2 arms)",
    )
    ax.step(
        [r["gb"] for r in bf] + [5.1],
        [r["kl_primary"] for r in bf] + [bf[-1]["kl_primary"]],
        where="post",
        color="tab:gray",
        lw=1,
        label="B: best PTQ at <= bytes",
    )
    for series, (m, c, label) in {
        "imx": ("o", "tab:blue", "A: projections only, imatrix"),
        "noimx": ("s", "tab:orange", "A: projections only, no imatrix"),
    }.items():
        pts = [r for r in rows if r["series"] == series]
        if pts:
            ax.errorbar(
                [r["gb"] for r in pts],
                [r["kl_primary"] for r in pts],
                yerr=np.array(
                    [
                        [r["kl_primary"] - r["kl_primary_ci95"][0], r["kl_primary_ci95"][1] - r["kl_primary"]]
                        for r in pts
                    ]
                ).T,
                fmt=m,
                color=c,
                label=label,
                ms=5,
                capsize=2,
                lw=0.8,
            )
            for r in pts:
                ax.annotate(
                    r["type"],
                    (r["gb"], r["kl_primary"]),
                    fontsize=7,
                    xytext=(3, 3),
                    textcoords="offset points",
                    color=c,
                )
    af = [r for r in rows if r["pareto"]]
    if af:
        ax.step(
            [r["gb"] for r in af] + [5.1],
            [r["kl_primary"] for r in af] + [af[-1]["kl_primary"]],
            where="post",
            color="tab:blue",
            lw=1.2,
            label="A: best at <= bytes",
        )
    for r in tq.values():
        ax.axvline(r["gb"], ls=":", color="tab:red", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlim(2.2, 5.1)
    ax.set_xlabel("GGUF file size (GB); dotted red = A-TQ1_0 / A-TQ2_0 sizes")
    ax.set_ylabel("KL(BF16 || arm), mean of EN and JA (log)")
    ax.set_title("G6: comparison A (205 projections only) over comparison B (full file)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "G6_kl_vs_bytes_AB.png", dpi=150)
    plt.close(fig)
    print(
        json.dumps({"complete": len(rows), "other": other, "targets": targets, "imx_vs_noimx": imx_vs_noimx}, indent=1)
    )


if __name__ == "__main__":
    main()
