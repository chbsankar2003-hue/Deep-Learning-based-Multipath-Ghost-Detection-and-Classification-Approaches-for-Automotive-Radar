import json
import statistics
from pathlib import Path

summary_path = Path("outputs/rgd_multiseed_final/three_seed_summary.json")
out_path = Path("docs/rgd_final_results.md")

if not summary_path.exists():
    raise FileNotFoundError(summary_path)

data = json.loads(summary_path.read_text())
if not data.get("complete_three_seed_evaluation"):
    raise RuntimeError("Three-seed evaluation is not marked complete.")
if data.get("missing_or_incomplete"):
    raise RuntimeError(f"Incomplete seeds: {data['missing_or_incomplete']}")

seeds = data["seeds_completed"]
per_seed = data["per_seed"]
aggregate = data["test_metric_mean_and_sample_std"]

def metric_text(key):
    item = aggregate[key]
    return f"{item['mean']:.4f} ± {item['std']:.4f}"

def mean_std(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return "—"
    if len(values) == 1:
        return f"{values[0]:.4f}"
    return f"{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}"

lines = [
    "# Radar Ghost Dataset — Three-Seed Final Results",
    "",
    "## Experiment configuration",
    "",
    "- Model: paper-aligned PAGNN implementation.",
    "- Dataset: Radar Ghost Dataset (RGD).",
    f"- Random seeds: {', '.join(map(str, seeds))}.",
    "- Stage 1: 20 epochs; Adam optimizer; learning rate 1e-3.",
    "- Stage 1 checkpoint selection: minimum validation loss.",
    "- Stage 2: 20 epochs; Adam optimizer; learning rate 1e-3.",
    "- Stage 2 checkpoint selection: highest validation ghost average precision (AP).",
    "- Stage 1 is frozen during Stage 2 training.",
    "- Evaluation unit: object clusters; binary real-object versus ghost classification.",
    "- Each seed's decision threshold is selected by validation ghost F1 and frozen before test evaluation.",
    "",
    "## Dataset and training",
    "",
    "| Split | Frames |",
    "|---|---:|",
    "| Train | 29,907 |",
    "| Validation | 3,793 |",
    "| Test | 9,093 |",
    "",
    "The Stage 1 training script selects its checkpoint using validation loss. "
    "For seed 42, the recorded best validation-loss epoch was 15. "
    "Stage 2 uses validation ghost AP for checkpoint selection. "
    "This distinction is retained here for methodological transparency.",
    "",
    "## Three-seed held-out test results",
    "",
    "| Metric | Mean ± sample standard deviation |",
    "|---|---:|",
    f"| Ghost precision | {metric_text('precision_ghost')} |",
    f"| Ghost recall | {metric_text('recall_ghost')} |",
    f"| Ghost F1 | {metric_text('f1_ghost')} |",
    f"| Macro F1 | {metric_text('macro_f1')} |",
    f"| Accuracy | {metric_text('accuracy')} |",
    f"| Ghost AP | {metric_text('average_precision_ghost')} |",
    "",
    "The standard deviations are across the three independent seeds; they are not confidence intervals.",
    "",
    "## Per-seed test results",
    "",
    "| Seed | Test objects | Frozen threshold | Ghost precision | Ghost recall | Ghost F1 | Macro F1 | Ghost AP |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for seed in seeds:
    item = per_seed[str(seed)]
    m = item["test"]
    lines.append(
        f"| {seed} | {m['objects']} | {item['validation_selected_threshold']:.4f} "
        f"| {m['precision_ghost']:.4f} | {m['recall_ghost']:.4f} "
        f"| {m['f1_ghost']:.4f} | {m['macro_f1']:.4f} "
        f"| {m['average_precision_ghost']:.4f} |"
    )

lines += [
    "",
    "The number of evaluated object clusters differs between seeds because Stage 1 "
    "produces seed-dependent point predictions and object clusters.",
    "",
    "## Test performance by range",
    "",
    "The following values are the mean ± sample standard deviation across seeds. "
    "Each seed uses its own validation-selected threshold. Object counts are also "
    "summarised across seeds.",
    "",
    "| Range | Objects | Ghost precision | Ghost recall | Ghost F1 | Ghost AP |",
    "|---|---:|---:|---:|---:|---:|",
]

range_names = list(per_seed[str(seeds[0])]["test_range_metrics"].keys())
for name in range_names:
    entries = [
        per_seed[str(seed)]["test_range_metrics"].get(name, {})
        for seed in seeds
    ]
    object_counts = [x.get("objects", 0) for x in entries]
    precision = [x.get("precision_ghost") for x in entries]
    recall = [x.get("recall_ghost") for x in entries]
    f1 = [x.get("f1_ghost") for x in entries]
    ap = [x.get("average_precision_ghost") for x in entries]

    lines.append(
        f"| {name} | {mean_std(object_counts)} | {mean_std(precision)} "
        f"| {mean_std(recall)} | {mean_std(f1)} | {mean_std(ap)} |"
    )

lines += [
    "",
    "Range-level results show reduced ghost recall at longer distances. "
    "Ranges with very few objects, or no positive ghost examples, should be "
    "interpreted cautiously; AP is undefined when a range contains no positive examples.",
    "",
    "## Interpretation and limitations",
    "",
    "- These are object-cluster-level binary classification metrics, not point-level metrics.",
    "- The results should not be presented as directly comparable to published PAGNN numbers "
    "unless the object matching, split, and evaluation protocols are aligned.",
    "- The dataset's sequence-disjoint split is retained to avoid frame-level leakage.",
    "- Stage 1 checkpoint selection uses validation loss; Stage 2 checkpoint selection uses "
    "validation ghost AP. This is a documented difference in the implemented selection procedure.",
    "- Previously measured Stage 2 graph-forward timing is not complete radar-frame latency. "
    "End-to-end timing must include preprocessing, reflector extraction, graph construction, "
    "Stage 1 inference, clustering, and Stage 2 inference.",
    "- The current occlusion feature is approximate.",
    "- Standard VoD 3D object labels are not verified multipath/ghost labels and are not used "
    "as a substitute for the pending annotated VoD multipath labels.",
    "- Reflection-type/category performance should only be reported after the encoded label "
    "fields have been validated against the dataset annotation specification.",
    "",
    "## Reproducibility",
    "",
    "The three-seed summary and per-seed metrics are retained under "
    "`outputs/rgd_multiseed_final/`. Seed-specific checkpoints, cached graphs, "
    "and validation/test predictions remain in their experiment output directories.",
    "",
]

out_path.write_text("\n".join(lines))
print(f"UPDATED: {out_path}")
print(f"Seeds: {seeds}")
print(f"Test ghost F1: {metric_text('f1_ghost')}")
print(f"Test ghost AP: {metric_text('average_precision_ghost')}")
