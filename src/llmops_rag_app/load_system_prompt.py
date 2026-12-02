from langfuse import get_client
from dotenv import load_dotenv

# Load the api keys
load_dotenv()

langfuse = get_client()

system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    # label="staging"               # If label is not mentioned, then production labelled prompt is fetched
    label="latest"
)

print(system_prompt.version)
print(system_prompt.prompt)
print(system_prompt.config)
print(system_prompt.labels)