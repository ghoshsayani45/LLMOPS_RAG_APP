import os
import mlflow
import boto3

TRACKING_SERVER_ARN = os.getenv(
    "MLFLOW_TRACKING_SERVER_ARN",
    "arn:aws:sagemaker:ap-south-1:230191918380:mlflow-tracking-server/campusx-rag-mlflow-tracking-server"
)

def configure_mlflow():

    # AWS Region
    #os.environ["AWS_DEFAULT_REGION"] = "ap-south-1"

    # Verify AWS credentials
    # session = boto3.Session(
    #     region_name="ap-south-1"
    # )

    mlflow.set_tracking_uri(TRACKING_SERVER_ARN)
    mlflow.set_experiment("rag-app")

    # Connect to SageMaker Managed MLflow
    # tracking_arn = (
    #     "arn:aws:sagemaker:ap-south-1:230191918380:"
    #     "mlflow-tracking-server/campusx-rag-mlflow-tracking-server"
    # )

    #mlflow.set_tracking_uri(tracking_arn)

    # Create or select experiment
    #mlflow.set_experiment("rag-app")

    print("MLFlow server configured successfully")