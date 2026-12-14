"""One-time formal evaluation of the corrected-manifest five-seed experiment.

All validation thresholds were fixed before this script may access test images.
The script verifies the frozen training artefacts, evaluates all 15 checkpoints,
and reports paired t-based 95% confidence intervals without tuning.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import torch


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
OUTPUT = PACKAGE_ROOT / "runs"
sys.path.insert(0, str(HERE))

import reproducibility_core as core  # noqa: E402
import evaluation_metrics as metric_impl  # noqa: E402
from run_training import CachedDataset, predict  # noqa: E402


PROTOCOL_PATH = PACKAGE_ROOT / "protocol" / "PROTOCOL_PORTABLE.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
MANIFEST = PACKAGE_ROOT / PROTOCOL["data"]["manifest"]
SEEDS = [int(value) for value in PROTOCOL["paired_seeds"]]
ARMS = list(PROTOCOL["arms"])
MEDIUM_CUT = 1.048888882001241
T_CRITICAL_95_DF4 = 2.7764451051977987
EIGHT = np.ones((3, 3), dtype=np.uint8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with (OUTPUT / "formal_evaluation.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def write_status(stage: str, **extra) -> None:
    payload = {"stage": stage, "unix_time": time.time(), **extra}
    temporary = OUTPUT / "formal_evaluation_status.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(OUTPUT / "formal_evaluation_status.json")


def records(split: str) -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.DictReader(handle) if row["formal_split"] == split]


def folder(seed: int, arm: str) -> Path:
    return OUTPUT / str(seed) / arm


def freeze_and_verify_inputs() -> dict:
    if sha256(MANIFEST) != PROTOCOL["data"]["manifest_sha256"]:
        raise RuntimeError("Manifest hash no longer matches the frozen protocol")
    runs = {}
    for seed in SEEDS:
        runs[str(seed)] = {}
        for arm in ARMS:
            run = folder(seed, arm)
            complete_path = run / "complete.json"
            checkpoint_path = run / "best.pt"
            probability_path = run / "validation_probabilities.npz"
            for path in (complete_path, checkpoint_path, probability_path):
                if not path.is_file():
                    raise RuntimeError(f"Missing frozen artefact: {path}")
            complete = json.loads(complete_path.read_text())
            if complete["manifest_sha256"] != PROTOCOL["data"]["manifest_sha256"]:
                raise RuntimeError(f"Manifest mismatch in {complete_path}")
            if complete.get("test_images_accessed") is not False:
                raise RuntimeError(f"Training record does not attest untouched test data: {complete_path}")
            runs[str(seed)][arm] = {
                "threshold": complete["validation_selected"]["threshold"],
                "best_epoch": complete["best_epoch"],
                "best_pt_sha256": sha256(checkpoint_path),
                "complete_json_sha256": sha256(complete_path),
                "validation_probabilities_sha256": sha256(probability_path),
            }
    frozen = {
        "created_before_test_access": True,
        "created_unix_time": time.time(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "manifest_sha256": sha256(MANIFEST),
        "evaluation_script_sha256": sha256(Path(__file__)),
        "seeds": SEEDS,
        "arms": ARMS,
        "runs": runs,
    }
    target = OUTPUT / "formal_inputs_frozen.json"
    if target.is_file():
        existing = json.loads(target.read_text())
        comparable_existing = {k: v for k, v in existing.items() if k != "created_unix_time"}
        comparable_new = {k: v for k, v in frozen.items() if k != "created_unix_time"}
        if comparable_existing != comparable_new:
            raise RuntimeError("Frozen formal input record exists but no longer matches")
        return existing
    target.write_text(json.dumps(frozen, indent=2))
    return frozen


def evaluation_arrays(split: str):
    rows = records(split)
    if any(row["is_augmented"] != "0" for row in rows):
        raise RuntimeError(f"Augmented record found in {split}")
    dataset = CachedDataset(rows, with_weights=False)
    truth = np.stack(dataset.masks).astype(bool)
    visibility = [
        core.visibility_weights(dataset.images[i].astype(np.float32) / 255.0, truth[i])[1]
        for i in range(len(rows))
    ]
    weak = np.stack([truth[i] & (visibility[i] <= core.WEAK_CUT) for i in range(len(rows))])
    high = np.stack([truth[i] & (visibility[i] > MEDIUM_CUT) for i in range(len(rows))])
    return rows, dataset, truth, weak, high


def add_metrics(result: dict, probability: np.ndarray, truth: np.ndarray,
                weak: np.ndarray, high: np.ndarray, threshold: float) -> None:
    prediction = probability >= threshold
    weak_total = int(np.count_nonzero(weak))
    high_total = int(np.count_nonzero(high))
    result["low_visibility_recall"] = float(np.count_nonzero(prediction & weak) / weak_total)
    result["high_visibility_recall"] = float(np.count_nonzero(prediction & high) / high_total)
    result["false_positive_pixels"] = int(np.count_nonzero(prediction & ~truth))
    negative_image_components = 0
    negative_images_with_any_fp = 0
    for index in range(len(truth)):
        if truth[index].any():
            continue
        _, count = ndi.label(prediction[index], structure=EIGHT)
        negative_image_components += int(count)
        negative_images_with_any_fp += int(count > 0)
    result["false_positive_components"]["negative_image_fp_components"] = negative_image_components
    result["false_positive_components"]["negative_images_with_any_fp"] = negative_images_with_any_fp


def score(probability: np.ndarray, truth: np.ndarray, weak: np.ndarray,
          high: np.ndarray, rows: list[dict[str, str]], threshold: float) -> dict:
    result = metric_impl.score(probability, truth, weak, rows, threshold)
    add_metrics(result, probability, truth, weak, high, threshold)
    return result


def validation_results() -> dict:
    rows, _, truth, weak, high = evaluation_arrays("validation")
    ids = [row["sample_id"] for row in rows]
    results = {}
    for seed in SEEDS:
        results[str(seed)] = {}
        for arm in ARMS:
            run = folder(seed, arm)
            complete = json.loads((run / "complete.json").read_text())
            data = np.load(run / "validation_probabilities.npz")
            if data["sample_ids"].tolist() != ids:
                raise RuntimeError(f"Validation order mismatch: {seed} {arm}")
            threshold = float(complete["validation_selected"]["threshold"])
            results[str(seed)][arm] = score(data["probabilities"], truth, weak, high, rows, threshold)
    return results


def test_results(device: torch.device) -> dict:
    rows, dataset, truth, weak, high = evaluation_arrays("test")
    if len(rows) != PROTOCOL["data"]["test_images"]:
        raise RuntimeError(f"Unexpected test count: {len(rows)}")
    ids = [row["sample_id"] for row in rows]
    results = {}
    total = len(SEEDS) * len(ARMS)
    index = 0
    for seed in SEEDS:
        results[str(seed)] = {}
        for arm in ARMS:
            index += 1
            write_status("formal_test_inference", run=index, total_runs=total, seed=seed, arm=arm)
            run = folder(seed, arm)
            saved = run / "formal_test_probabilities.npz"
            if saved.is_file():
                data = np.load(saved)
                if data["sample_ids"].tolist() != ids:
                    raise RuntimeError(f"Test order mismatch: {seed} {arm}")
                probability = data["probabilities"]
            else:
                model = core.model_from(run / "best.pt", device)
                probability, check_truth = predict(model, dataset, device)
                if not np.array_equal(check_truth, truth):
                    raise RuntimeError(f"Test truth mismatch: {seed} {arm}")
                np.savez_compressed(saved, sample_ids=np.array(ids), probabilities=probability)
                del model
                if device.type == "mps":
                    torch.mps.empty_cache()
            complete = json.loads((run / "complete.json").read_text())
            threshold = float(complete["validation_selected"]["threshold"])
            results[str(seed)][arm] = score(probability, truth, weak, high, rows, threshold)
            log(f"TEST {index}/{total} seed={seed} arm={arm} threshold={threshold:.2f}")
    return results


METRICS = {
    "average_precision": lambda x: x["ranking"]["average_precision"],
    "dice": lambda x: x["dice"],
    "precision": lambda x: x["precision"],
    "recall": lambda x: x["recall"],
    "low_visibility_recall": lambda x: x["low_visibility_recall"],
    "high_visibility_recall": lambda x: x["high_visibility_recall"],
    "boundary_f1": lambda x: x["boundary"]["boundary_f1_macro"],
    "false_positive_pixels": lambda x: x["false_positive_pixels"],
    "negative_image_fp_components": lambda x: x["false_positive_components"]["negative_image_fp_components"],
    "negative_group_fp_components": lambda x: x["false_positive_components"]["negative_group_fp_components"],
}


def describe(values: np.ndarray) -> dict:
    return {"mean": float(values.mean()), "sample_sd": float(values.std(ddof=1)), "values": values.tolist()}


def paired(differences: np.ndarray) -> dict:
    mean = float(differences.mean())
    sd = float(differences.std(ddof=1))
    margin = T_CRITICAL_95_DF4 * sd / math.sqrt(len(differences))
    return {
        "mean": mean,
        "sample_sd": sd,
        "ci95": [mean - margin, mean + margin],
        "values": differences.tolist(),
        "positive_directions": int(np.count_nonzero(differences > 0)),
        "negative_directions": int(np.count_nonzero(differences < 0)),
        "zero_directions": int(np.count_nonzero(differences == 0)),
    }


def summarise(results: dict, status: str) -> dict:
    summary = {"status": status, "arms": {}, "contrasts": {}}
    for metric, getter in METRICS.items():
        summary["arms"][metric] = {}
        arrays = {}
        for arm in ARMS:
            values = np.array([getter(results[str(seed)][arm]) for seed in SEEDS], dtype=float)
            arrays[arm] = values
            summary["arms"][metric][arm] = describe(values)
        summary["contrasts"][metric] = {
            "ue_minus_unet": paired(arrays["ue_lambda_0.05"] - arrays["unet_common_loss"]),
            "sr_minus_ue": paired(arrays["sr_lambda_0.05"] - arrays["ue_lambda_0.05"]),
            "sr_minus_unet": paired(arrays["sr_lambda_0.05"] - arrays["unet_common_loss"]),
        }
    return summary


def sensitivity(current: dict, previous_path: Path) -> dict:
    previous = json.loads(previous_path.read_text())
    report = {"previous_result": str(previous_path), "metrics": {}}
    shared_metrics = [metric for metric in METRICS if metric in previous["arms"]]
    for metric in shared_metrics:
        report["metrics"][metric] = {"arms": {}, "contrasts": {}}
        for arm in ARMS:
            old = previous["arms"][metric][arm]["mean"]
            new = current["arms"][metric][arm]["mean"]
            report["metrics"][metric]["arms"][arm] = {
                "previous_mean": old, "corrected_mean": new, "change": new - old
            }
        for contrast in ("ue_minus_unet", "sr_minus_ue", "sr_minus_unet"):
            old = previous["contrasts"][metric][contrast]["mean"]
            new = current["contrasts"][metric][contrast]["mean"]
            old_ci = previous["contrasts"][metric][contrast]["ci95"]
            new_ci = current["contrasts"][metric][contrast]["ci95"]
            report["metrics"][metric]["contrasts"][contrast] = {
                "previous_mean": old, "corrected_mean": new, "change": new - old,
                "previous_ci95": old_ci, "corrected_ci95": new_ci,
                "direction_preserved": (old > 0) == (new > 0) if old != 0 and new != 0 else old == new,
            }
    return report


def evidence_statement(summary: dict, split: str) -> dict:
    primary = {}
    for metric in ("low_visibility_recall", "average_precision"):
        primary[metric] = {}
        for contrast in ("sr_minus_ue", "sr_minus_unet"):
            item = summary["contrasts"][metric][contrast]
            primary[metric][contrast] = {
                "mean": item["mean"], "ci95": item["ci95"],
                "positive_directions": item["positive_directions"],
                "interval_excludes_zero_positive": item["ci95"][0] > 0,
            }
    protection = {}
    for metric in ("dice", "boundary_f1", "high_visibility_recall", "precision",
                   "false_positive_pixels", "negative_image_fp_components"):
        protection[metric] = summary["contrasts"][metric]["sr_minus_ue"]
    causal = primary["low_visibility_recall"]["sr_minus_ue"]
    return {
        "split": split,
        "primary": primary,
        "protection_sr_minus_ue": protection,
        "supports_spatial_selection_for_low_visibility_recall": causal["interval_excludes_zero_positive"],
        "interpretation_rule": "SR-minus-UE is the causal spatial-allocation contrast; SR-minus-U-Net mixes selective allocation with extra positive supervision.",
    }


def write_markdown(validation: dict, test: dict, sensitivity_report: dict) -> None:
    lines = [
        "# Corrected-manifest five-seed U-Net, UE and SR results", "",
        "All thresholds were selected on validation data before formal test access. No test-time threshold adjustment or retraining was performed.", "",
    ]
    for label, summary in (("Validation", validation), ("Held-out internal test", test)):
        lines.extend([f"## {label}", "", "| Metric | U-Net mean ± SD | UE mean ± SD | SR mean ± SD | SR−UE mean [95% CI] | SR−UE direction |", "|---|---:|---:|---:|---:|---:|"])
        for metric in METRICS:
            arms = summary["arms"][metric]
            contrast = summary["contrasts"][metric]["sr_minus_ue"]
            ci = contrast["ci95"]
            lines.append(
                f"| {metric} | {arms['unet_common_loss']['mean']:.6f} ± {arms['unet_common_loss']['sample_sd']:.6f} | "
                f"{arms['ue_lambda_0.05']['mean']:.6f} ± {arms['ue_lambda_0.05']['sample_sd']:.6f} | "
                f"{arms['sr_lambda_0.05']['mean']:.6f} ± {arms['sr_lambda_0.05']['sample_sd']:.6f} | "
                f"{contrast['mean']:+.6f} [{ci[0]:+.6f}, {ci[1]:+.6f}] | {contrast['positive_directions']}/5 positive |"
            )
        lines.append("")
    preserved = []
    changed = []
    for metric, item in sensitivity_report["metrics"].items():
        for contrast, values in item["contrasts"].items():
            label = f"{metric}/{contrast}"
            (preserved if values["direction_preserved"] else changed).append(label)
    lines.extend([
        "## Corrected-versus-original manifest sensitivity", "",
        f"Mean-effect direction preserved for {len(preserved)}/{len(preserved)+len(changed)} available metric/contrast combinations.",
        f"Changed directions: {', '.join(changed) if changed else 'none'}.", "",
        "The test set is held out under the frozen workflow, but it is an internal retrospective set rather than an independently blinded external cohort.",
    ])
    (OUTPUT / "formal_summary.md").write_text("\n".join(lines))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_status("verifying_frozen_inputs")
    frozen = freeze_and_verify_inputs()
    log("FROZEN_INPUTS_VERIFIED 15/15 checkpoints and thresholds")

    validation_detailed = validation_results()
    validation_summary = summarise(validation_detailed, "corrected_manifest_frozen_validation")
    (OUTPUT / "formal_validation_detailed.json").write_text(json.dumps(validation_detailed, indent=2))
    (OUTPUT / "formal_validation_summary.json").write_text(json.dumps(validation_summary, indent=2))
    log("VALIDATION_SUMMARY_COMPLETE")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type != "mps":
        raise RuntimeError("MPS unavailable; formal inference requires the approved Apple GPU environment")
    test_detailed = test_results(device)
    test_summary = summarise(test_detailed, "corrected_manifest_protocol_compliant_internal_test")
    (OUTPUT / "formal_test_detailed.json").write_text(json.dumps(test_detailed, indent=2))
    (OUTPUT / "formal_test_summary.json").write_text(json.dumps(test_summary, indent=2))
    log("TEST_SUMMARY_COMPLETE")

    old_validation = WORKSPACE / "outputs" / "ro1_matched_ue_five_seed" / "validation_summary.json"
    old_test = WORKSPACE / "outputs" / "ro1_matched_ue_five_seed" / "test_summary.json"
    sensitivity_validation = sensitivity(validation_summary, old_validation)
    sensitivity_test = sensitivity(test_summary, old_test)
    sensitivity_report = {"validation": sensitivity_validation, "test": sensitivity_test}
    (OUTPUT / "manifest_sensitivity_comparison.json").write_text(json.dumps(sensitivity_report, indent=2))

    formal = {
        "protocol_id": PROTOCOL["protocol_id"],
        "status": "formal_evaluation_complete",
        "frozen_inputs": frozen,
        "validation": validation_summary,
        "test": test_summary,
        "evidence": {
            "validation": evidence_statement(validation_summary, "validation"),
            "test": evidence_statement(test_summary, "test"),
        },
        "sensitivity": sensitivity_report,
        "limitations": [
            "Five seeds quantify training variability but are not independent test cohorts.",
            "The held-out test is internal and retrospective, not an independently blinded external cohort.",
            "No test-time threshold tuning or post-result retraining was performed.",
        ],
    }
    (OUTPUT / "formal_result.json").write_text(json.dumps(formal, indent=2))
    write_markdown(validation_summary, test_summary, sensitivity_test)
    write_status("formal_evaluation_complete", completed_runs=15, total_runs=15)
    log("FORMAL_EVALUATION_COMPLETE")


if __name__ == "__main__":
    main()
