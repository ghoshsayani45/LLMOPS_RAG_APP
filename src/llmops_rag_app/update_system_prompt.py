from langfuse import get_client
from dotenv import load_dotenv

# Load the api keys
load_dotenv()

# Shifting the labels in dev
langfuse = get_client()

langfuse.update_prompt(
    name = "rag_app_system_prompt",
    version=4,
    new_labels=["production"]
)