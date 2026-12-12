aws sagemaker create-presigned-mlflow-tracking-server-url `
    --tracking-server-name campusx-rag-mlflow-tracking-server `
    --session-expiration-duration-in-seconds 1800 `
    --expires-in-seconds 300 `
    --region ap-south-1 `
    --query AuthorizedUrl `
    --output text