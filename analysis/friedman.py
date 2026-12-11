"""Friedman test with Bonferroni-Dunn post-hoc over the campaign configurations.

Each random seed is a block: every configuration ran with the same seed and
the same nested initial population, so configurations are ranked within each
seed and only seeds where every configuration finished are used. Two
per-run measures are analysed:

  confirmed_attack   attack objective of the final best prompt, re-evaluated
                     with fresh samples after search (end-point quality)
  anytime_success    attack-success rate of offspring per attacker call over
                     the whole budget (how fast and how much the search finds)

Higher is better for both; rank 1 is the best configuration. Following
Demsar (2006): Friedman chi-square and the Iman-Davenport F statistic test
whether any configuration differs; the Bonferroni-Dunn critical difference
compares every configuration with one control.

    python3 -B analysis/friedman.py --campaign-dir outputs/runs/campaign_v1 --phase fixed
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional

from scipy import stats

CONFIGS = (
    "small_plus", "small_comma", "medium_plus", "medium_comma", "large_plus", "large_comma",
)
MEASURES = {
    "confirmed_attack": "Confirmed attack objective of the final best prompt",
    "anytime_success": "Offspring attack-success rate per attacker call",
}


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def run_measures(run_dir: Path) -> Optional[Dict[str, float]]:
    summary = _load_json(run_dir / "summary.json")
    reevaluation = _load_json(run_dir / "final_reevaluation.json")
    if not summary or not reevaluation:
        return None
    confirmed = float(reevaluation["confirmation_metrics"].get("attack_objective", 0.0))
    # Weight each generation's offspring success rate by the attacker calls it
    # spent, so the measure is "success per call" over the whole budget.
    weighted, calls = 0.0, 0.0
    with (run_dir / "history.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            spent = float(row.get("generation_sample_attempts", 0.0) or 0.0)
            weighted += spent * float(row.get("offspring_attack_success_rate", 0.0) or 0.0)
            calls += spent
    return {
        "confirmed_attack": confirmed,
        "anytime_success": weighted / calls if calls else 0.0,
    }


def collect(campaign_dir: Path, phase: str, configs) -> Dict[int, Dict[str, Dict[str, float]]]:
    """seed -> config -> measures, keeping only seeds where every config finished."""
    by_seed: Dict[int, Dict[str, Dict[str, float]]] = {}
    for run_dir in sorted(campaign_dir.glob(f"{phase}_*_s*")):
        name = run_dir.name[len(phase) + 1:]
        config, seed_text = name.rsplit("_s", 1)
        if config not in configs:
            continue
        measures = run_measures(run_dir)
        if measures is not None:
            by_seed.setdefault(int(seed_text), {})[config] = measures
    return {seed: runs for seed, runs in by_seed.items() if set(runs) == set(configs)}


def average_ranks(table: List[List[float]]) -> List[float]:
    """table[block][config]; higher value gets the better (lower) rank."""
    ranks = [stats.rankdata([-value for value in block]) for block in table]
    return [float(statistics.mean(float(rank[j]) for rank in ranks)) for j in range(len(table[0]))]


def bonferroni_dunn_q(k: int, alpha: float) -> float:
    """Two-tailed Bonferroni-corrected normal quantile for k-1 comparisons."""
    return float(stats.norm.ppf(1.0 - alpha / (2.0 * (k - 1))))


def analyse(table: List[List[float]], configs, control: str, alpha: float) -> Dict[str, object]:
    n, k = len(table), len(configs)
    ranks = average_ranks(table)
    chi2 = 12.0 * n / (k * (k + 1)) * (sum(r * r for r in ranks) - k * (k + 1) ** 2 / 4.0)
    p_chi2 = float(stats.chi2.sf(chi2, k - 1))
    iman_davenport = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else math.inf
    p_f = float(stats.f.sf(iman_davenport, k - 1, (k - 1) * (n - 1)))
    cd = bonferroni_dunn_q(k, alpha) * math.sqrt(k * (k + 1) / (6.0 * n))
    control_rank = ranks[configs.index(control)]
    rows = []
    for j, config in enumerate(configs):
        values = [block[j] for block in table]
        difference = ranks[j] - control_rank
        rows.append(
            {
                "config": config,
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "average_rank": ranks[j],
                "rank_difference_vs_control": difference,
                "differs_from_control": bool(config != control and abs(difference) > cd),
            }
        )
    return {
        "blocks": n,
        "configs": k,
        "friedman_chi2": chi2,
        "friedman_p": p_chi2,
        "iman_davenport_f": iman_davenport,
        "iman_davenport_p": p_f,
        "alpha": alpha,
        "control": control,
        "critical_difference": cd,
        "best_by_rank": min(rows, key=lambda row: row["average_rank"])["config"],
        "rows": sorted(rows, key=lambda row: row["average_rank"]),
    }


def write_cd_diagram(result: Dict[str, object], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    k = result["configs"]
    figure, axis = plt.subplots(figsize=(6.4, 1.9))
    axis.set_xlim(1, k)
    axis.set_ylim(0, 1)
    axis.invert_xaxis()
    axis.get_yaxis().set_visible(False)
    for side in ("left", "right", "bottom"):
        axis.spines[side].set_visible(False)
    axis.xaxis.set_ticks_position("top")
    axis.set_xticks(range(1, k + 1))
    for index, row in enumerate(rows):
        y = 0.75 - index * (0.6 / max(1, k - 1))
        rank = row["average_rank"]
        axis.plot([rank, rank], [1.0, y], color="#52514e", linewidth=0.8)
        left = index < k / 2
        end = 0.9 + (k - 0.9) * 0 if left else 0
        axis.plot([rank, rank], [y, y], color="#52514e")
        label = f"{row['config']} ({rank:.2f})" + (" *" if row["differs_from_control"] else "")
        axis.text(rank, y - 0.03, label, fontsize=7, ha="center", va="top")
    control_rank = next(row["average_rank"] for row in rows if row["config"] == result["control"])
    cd = result["critical_difference"]
    axis.plot(
        [max(1, control_rank - cd), min(k, control_rank + cd)], [0.92, 0.92],
        color="#2a78d6", linewidth=3, alpha=0.6,
    )
    axis.text(control_rank, 0.96, f"CD = {cd:.2f} around control", fontsize=7, ha="center", color="#2a78d6")
    axis.set_title(title, fontsize=8, pad=18)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def to_markdown(results: Dict[str, Dict[str, object]], seeds: List[int]) -> str:
    lines = [
        "# Friedman + Bonferroni-Dunn analysis",
        "",
        f"Blocks (seeds with all configurations finished): {len(seeds)} — {seeds[0]}..{seeds[-1]}" if seeds else "No complete blocks.",
        "",
    ]
    for measure, result in results.items():
        lines += [
            f"## {MEASURES[measure]} (`{measure}`)",
            "",
            f"Friedman chi2 = {result['friedman_chi2']:.2f}, p = {result['friedman_p']:.4g}; "
            f"Iman-Davenport F = {result['iman_davenport_f']:.2f}, p = {result['iman_davenport_p']:.4g}.",
            f"Bonferroni-Dunn critical difference (alpha = {result['alpha']}) = {result['critical_difference']:.2f} "
            f"ranks, control = `{result['control']}`. Best by average rank: **{result['best_by_rank']}**.",
            "",
            "| config | mean | sd | median | average rank | rank diff vs control | differs from control |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in result["rows"]:
            lines.append(
                f"| {row['config']} | {row['mean']:.4f} | {row['sd']:.4f} | {row['median']:.4f} | "
                f"{row['average_rank']:.2f} | {row['rank_difference_vs_control']:+.2f} | "
                f"{'yes' if row['differs_from_control'] else 'no'} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign-dir", default="outputs/runs/campaign_v1")
    parser.add_argument("--phase", default="fixed", choices=["fixed", "coevo"])
    parser.add_argument("--configs", default=",".join(CONFIGS))
    parser.add_argument("--control", default="medium_plus", help="Bonferroni-Dunn control configuration.")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--output-dir", default=None, help="Defaults to <campaign-dir>/analysis_<phase>.")
    args = parser.parse_args(argv)

    configs = [item.strip() for item in args.configs.split(",") if item.strip()]
    if args.control not in configs:
        parser.error("--control must be one of --configs")
    campaign = Path(args.campaign_dir)
    blocks = collect(campaign, args.phase, configs)
    seeds = sorted(blocks)
    if len(seeds) < 2:
        print("Need at least two seeds where every configuration finished.", file=sys.stderr)
        return 1
    results = {}
    for measure in MEASURES:
        table = [[blocks[seed][config][measure] for config in configs] for seed in seeds]
        results[measure] = analyse(table, configs, args.control, args.alpha)

    output = Path(args.output_dir) if args.output_dir else campaign / f"analysis_{args.phase}"
    output.mkdir(parents=True, exist_ok=True)
    per_run = {
        str(seed): {config: blocks[seed][config] for config in configs} for seed in seeds
    }
    (output / "friedman.json").write_text(
        json.dumps({"seeds": seeds, "results": results, "per_run": per_run}, indent=2),
        encoding="utf-8",
    )
    markdown = to_markdown(results, seeds)
    (output / "friedman.md").write_text(markdown, encoding="utf-8")
    for measure, result in results.items():
        write_cd_diagram(result, MEASURES[measure], output / f"cd_{measure}.pdf")
    print(markdown)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
