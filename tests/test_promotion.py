import pytest
from pathlib import Path
import json
import mlflow
from utils.mlflow_utils import get_metrics_from_stage, get_run_by_stage, CHAMPION, CHALLENGER
from typing import Literal
from utils.mlflow_config import configure_mlflow


ROOT_DIR = Path(__file__).resolve().parent.parent
threshold_values_path = ROOT_DIR / "thresholds.json"

NOISE_MULTIPLIER = 2
MIN_METRICS_TO_PASS = 4


# Function to load thresholds from an existing JSON file, and return list of noise threshold values for each metric
def load_thresholds(thresholds_type: Literal["noise_thresholds","historical_thresholds"],thresholds_path: Path|str)-> dict:
    if isinstance(thresholds_path, str):
        thresholds_path = Path(thresholds_path)

    if thresholds_path.exists():
        with open(thresholds_path, "r") as file:
            thresholds = json.load(file)[thresholds_type]
            return thresholds

# Initialize dagshub and mlflow
#dagshub.init(repo_owner='ghoshsayani45', repo_name='llmops_rag_app', mlflow=True)

# set the tracking server
#mlflow.set_tracking_uri("https://dagshub.com/ghoshsayani45/llmops_rag_app.mlflow")
#mlflow.set_tracking_uri("http://127.0.0.1:5000/")
#mlflow.set_tracking_uri("arn:aws:sagemaker:ap-south-1:230191918380:mlflow-tracking-server/campusx-rag-mlflow-tracking-server")

configure_mlflow()

# Fetch the experiment id
experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id
print(experiment_id)

# Fetches metrics for the latest run tagges as CHALLENGER
latest_metrics = get_run_by_stage(CHALLENGER, experiment_id).data.metrics
print("latest_metrics:",latest_metrics)

# Load the noise thresholds from the thresholds.json file
noise_thresholds = load_thresholds(thresholds_type="noise_thresholds",
                                   thresholds_path=threshold_values_path)
print("noise_thresholds: ",noise_thresholds)

# Fetches metrics for the latest run tagged as CHAMPION
champion_metrics = get_metrics_from_stage(stage_name = CHAMPION, 
                                          experiment_id = experiment_id) 
print("champion_metrics: ",champion_metrics)

# Get the metric names for both CHAMPION and CHALLENGER runs to ensure they are the same before comparison
champion_metrics_names = list(champion_metrics.keys())
latest_metrics_names = list(latest_metrics.keys())

# Test to ensure that the metrics being compared are the same for both CHAMPION and CHALLENGER runs
def test_similar_metric_names():
    assert champion_metrics_names == latest_metrics_names,"comparison metrics are different, use only the same metrics for comparison"
    if not champion_metrics_names == latest_metrics_names:
        pytest.exit(reason ="Comparison metrics are different")

def test_promotion_majority_vote():
    print("Inside promotion function")
    verdicts=[]
    better_or_equal_count=0
    tolerance_breaches = []
    for metric in latest_metrics_names:
        stage_value = champion_metrics[metric]
        latest_value = latest_metrics[metric]
        tolerance = NOISE_MULTIPLIER * noise_thresholds[metric]
        delta = latest_value - stage_value
        is_better_or_equal = delta >= 0
        is_within_tolerance = delta >= -tolerance

        if is_better_or_equal:
            better_or_equal_count += 1
        if not is_within_tolerance:
            tolerance_breaches.append(metric)

        status = "BETTER" if is_better_or_equal else "NOISE" if is_within_tolerance else "FAIL"
        verdicts.append(
            f"  [{status}] {metric!r}: latest={latest_value:.4f} champion={stage_value:.4f} "
            f"delta={delta:+.4f} tolerance=+/-{tolerance:.4f}"
        )

    total = len(latest_metrics_names)
    detail = "\n".join(verdicts)

    assert not tolerance_breaches, (
        f"Promotion gate failed: metric(s) {tolerance_breaches} regressed beyond their noise "
        f"tolerance.\nPer-metric detail:\n{detail}"
    )
    assert better_or_equal_count >= MIN_METRICS_TO_PASS, (
        f"Promotion gate failed: {better_or_equal_count}/{total} metrics better-than-or-equal-to "
        f"champion (need >= {MIN_METRICS_TO_PASS}/{total}); remaining metrics must still fall "
        f"within noise tolerance.\nPer-metric detail:\n{detail}"
    )