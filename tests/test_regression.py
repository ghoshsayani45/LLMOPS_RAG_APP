import pytest
from pathlib import Path
import json
import mlflow
from utils.mlflow_config import configure_mlflow
from utils.mlflow_utils import get_metrics_from_stage, get_run_by_stage, CHAMPION, CHALLENGER
from typing import Literal

ROOT_DIR = Path(__file__).resolve().parent.parent
threshold_values_path = ROOT_DIR / "thresholds.json"

print("threshold_values_path:- ",threshold_values_path)

MULTIPLIER = 2

# Function to load thresholds from an existing JSON file, and return list of noise threshold values for each metric
def load_thresholds(thresholds_type: Literal["noise_thresholds"],thresholds_path: Path|str)-> dict:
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

print("experiment_id",experiment_id)

# Fetches metrics for the latest run tagges as CHALLENGER
latest_metrics = get_run_by_stage(CHALLENGER, experiment_id).data.metrics

print("latest_metrics: ",latest_metrics)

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

print("champion_metrics_name: ",champion_metrics_names)

latest_metrics_names = list(latest_metrics.keys())

print("latest_metrics_name: ",latest_metrics_names)

# Test to ensure that the metrics being compared are the same for both CHAMPION and CHALLENGER runs
def test_similar_metric_names():
    assert champion_metrics_names == latest_metrics_names,"comparison metrics are different, use only the same metrics for comparison"
    if not champion_metrics_names == latest_metrics_names:
        pytest.exit(reason ="Comparison metrics are different")

# Test to ensure that the latest run metrics do not regress beyond the noise threshold when compared to the champion run metrics
@pytest.mark.parametrize(argnames="metric",argvalues=latest_metrics_names)
def test_regression_on_metrics(metric: str):
    if metric not in noise_thresholds:
        pytest.fail(f"No noise threshold for metric {metric!r}; thresholds.json and the eval metrics are out of sync")
    noise_threshold = MULTIPLIER * noise_thresholds[metric]
    champion_value = champion_metrics[metric]
    latest_value = latest_metrics[metric]
    lower_bound = champion_value - noise_threshold
    assert latest_value>=lower_bound, (
        f"Metric {metric!r} regressed: challenger = {latest_value:.4f} < "
        f"champion = {champion_value:.4f} - {MULTIPLIER}*noise({noise_threshold}) = {lower_bound:.4f}"
    )