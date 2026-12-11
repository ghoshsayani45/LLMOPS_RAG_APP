import mlflow
from utils.mlflow_utils import get_metrics_from_runs
import numpy as np
from pathlib import Path
import json
from utils.mlflow_config import configure_mlflow

ROOT_DIR = Path(__file__).parent.parent.parent
THRES_PATH = ROOT_DIR / "thresholds.json"


# Function to save the historical thresholds to a JSON file
def save_thresholds(json_path, stds, noise_thresholds = None):
    # Read thresholds
    if json_path.exists():
        with open(json_path, "r") as file:
            thresholds = json.load(file)
            noise_thresholds = thresholds.get("noise_thresholds")
            historical_thresholds = thresholds.get("historical_thresholds")

    # new thresholds
    new_thresholds = {}
    new_thresholds["noise_thresholds"] = noise_thresholds
    new_thresholds["historical_thresholds"] = stds

    # Save thresholds
    with open(json_path, "w") as file:
        json.dump(new_thresholds, file, indent=4)

# Function to calculate the historical thresholds for each metric based on the standard deviation of the metrics across multiple runs
def calculate_historical_threshold(metrics: list[dict[str,float]]):
    all_metrics = []
    for metric in metrics:
        metric_names = list(metric.keys())
        metric_values = list(metric.values())
        all_metrics.append(metric_values)
    matrix = np.array(all_metrics)
    stds = np.std(matrix, axis=0,ddof=1).tolist()
    return {key: val for key,val in zip(metric_names,stds)}

# Initialize DagsHub and MLflow
#dagshub.init(repo_owner="ghoshsayani45",repo_name="llmops_rag_app",mlflow=True)

# Set the tracking server
#mlflow.set_tracking_uri("https://dagshub.com/ghoshsayani45/llmops-rag-app.mlflow")
#mlflow.set_tracking_uri("http://127.0.0.1:5000/")
#mlflow.set_tracking_uri("arn:aws:sagemaker:ap-south-1:230191918380:mlflow-tracking-server/campusx-rag-mlflow-tracking-server")

configure_mlflow()

experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

# Gets the metrics across noise threshold runs
all_metrics = get_metrics_from_runs(tag_name = "historical_threshold", experiment_id = experiment_id)

stds = calculate_historical_threshold(all_metrics)

print(stds)

save_thresholds(THRES_PATH,stds)
                

