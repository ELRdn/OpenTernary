"""Check P1 stop rules on m1-dev-v1 and summarize BF16/Q4_K_M with cluster-bootstrap CIs (PREREGISTRATION.json)."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
RUN = ROOT.parent
PRE = json.loads((RUN / "PREREGISTRATION.json").read_text(encoding="utf-8"))
STATS = PRE["statistics"]


def load(name: str) -> dict:
    obj = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
    if obj["status"] != "COMPLETE":
        raise SystemExit(f"incomplete: {name}")
    return obj


def clusters(language: str) -> np.ndarray:
    meta = json.loads((RUN / "p1-dev" / "DEV_MANIFEST.json").read_text(encoding="utf-8"))["languages"][language]["sequences_meta"]
    ids = {d: i for i, d in enumerate(dict.fromkeys(m["document_id"] for m in meta))}
    return np.array([ids[m["document_id"]] for m in meta])


def cluster_sums(obj: dict, cl: np.ndarray) -> np.ndarray:
    docs = obj["documents"]
    out = np.zeros((cl.max() + 1, 4))
    for c, d in zip(cl, docs, strict=True):
        out[c] += (d["nll_sum"], d["kl_sum"], d["scored_tokens"], d["top1"])
    return out


def bootstrap(sums_by_arm: dict[str, np.ndarray]) -> dict:
    rng = np.random.default_rng(STATS["seed"])
    n = next(iter(sums_by_arm.values())).shape[0]
    idx = rng.integers(0, n, size=(STATS["resamples"], n))
    out = {}
    for arm, s in sums_by_arm.items():
        r = s[idx].sum(axis=1)
        out[arm] = {"ppl": np.exp(r[:, 0] / r[:, 2]), "kl": r[:, 1] / r[:, 2], "top1": r[:, 3] / r[:, 2]}
    return out


def ci(x: np.ndarray) -> list[float]:
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main() -> None:
    result = {"status": "PASS", "dev": "m1-dev-v1", "backend": "Vulkan (PREREGISTRATION.json)", "checks": {}, "languages": {}}
    for language in ("en", "ja"):
        save = load(f"bf16_save_{language}")
        self_ = load(f"bf16_self_{language}")
        r1 = load(f"q4km_{language}_r1")
        r2 = load(f"q4km_{language}_r2")
        checks = {
            "bf16_ppl_identical_save_vs_self": save["ppl"] == self_["ppl"],
            "bf16_self_kl_mean": self_["kl_mean"],
            "bf16_self_kl_below_1e-6": self_["kl_mean"] < 1e-6 and self_["kl_max"] < 1e-6,
            "bf16_self_top1": self_["top1_agreement"],
            "q4km_repeat_identical": all(r1[k] == r2[k] for k in ("ppl", "kl_mean", "kl_p99", "top1_agreement")),
        }
        result["checks"][language] = checks
        if not (checks["bf16_ppl_identical_save_vs_self"] and checks["bf16_self_kl_below_1e-6"] and checks["q4km_repeat_identical"]):
            result["status"] = "STOP"
        cl = clusters(language)
        boot = bootstrap({"bf16": cluster_sums(self_, cl), "q4km": cluster_sums(r1, cl)})
        ratio = 100 * (boot["q4km"]["ppl"] / boot["bf16"]["ppl"] - 1)
        result["languages"][language] = {
            "scored_tokens": save["scored_tokens"],
            "clusters": int(cl.max() + 1),
            "bf16": {"ppl": save["ppl"], "ppl_ci95": ci(boot["bf16"]["ppl"])},
            "q4_k_m": {
                "ppl": r1["ppl"],
                "ppl_ci95": ci(boot["q4km"]["ppl"]),
                "ppl_change_pct": 100 * (r1["ppl"] / save["ppl"] - 1),
                "ppl_change_pct_paired_ci95": ci(ratio),
                "kl_mean": r1["kl_mean"],
                "kl_mean_ci95": ci(boot["q4km"]["kl"]),
                "kl_median": r1["kl_median"],
                "kl_p99": r1["kl_p99"],
                "kl_max": r1["kl_max"],
                "top1_agreement": r1["top1_agreement"],
                "top1_ci95": ci(boot["q4km"]["top1"]),
            },
        }
    en, ja = result["languages"]["en"]["q4_k_m"], result["languages"]["ja"]["q4_k_m"]
    result["q4_k_m_kl_primary"] = (en["kl_mean"] + ja["kl_mean"]) / 2
    (ROOT / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
