import mlflow
from utils.mlflow_config import configure_mlflow

configure_mlflow()

with mlflow.start_run(
    run_name="campusx-rag-test"
):

    mlflow.log_param("chunk_size", 500)

    mlflow.log_param("embedding_model", "all-MiniLM-L6-v2")

    mlflow.log_metric("recall_at_5", 0.85)

    mlflow.log_metric("faithfulness", 0.91)

    mlflow.log_dict(
        {"status": "success"},
        "test_report.json"
    )

print("Experiment logged successfully!")