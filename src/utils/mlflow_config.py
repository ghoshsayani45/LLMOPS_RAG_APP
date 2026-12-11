import os
import mlflow
import boto3

def configure_mlflow():

    # AWS Region
    os.environ["AWS_DEFAULT_REGION"] = "ap-south-1"

    # Verify AWS credentials
    session = boto3.Session(
        region_name="ap-south-1"
    )

    print(
        "AWS Account:",
        session.client("sts").get_caller_identity()["Account"]
    )

    # Connect to SageMaker Managed MLflow
    tracking_arn = (
        "arn:aws:sagemaker:ap-south-1:230191918380:"
        "mlflow-tracking-server/campusx-rag-mlflow-tracking-server"
    )

    mlflow.set_tracking_uri(tracking_arn)

    # Create or select experiment
    mlflow.set_experiment("rag-app")

    print("Tracking URI:", mlflow.get_tracking_uri())
    print("Experiment:", mlflow.get_experiment_by_name(
        "rag-app"
    ).name)

    return mlflow