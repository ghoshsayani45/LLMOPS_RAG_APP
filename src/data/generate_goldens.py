from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path

# Load the Api key from the .env file
load_dotenv()

# Define Root Path of the project
ROOT_PATH = Path(__file__).resolve().parent.parent.parent
print("ROOT_PATH: ",ROOT_PATH)

# Defines the path to the goldens directory
GOLDENS_DIR= ROOT_PATH/"data"/"evaluation"/"goldens"
print("GOLDENS_DIR: ",GOLDENS_DIR)

DOCS_PATH = ROOT_PATH/"data"/"processed"

# Create the goldens directory if it doesn't exist
GOLDENS_DIR.mkdir(parents=True, exist_ok=True)

def get_docs_path(directory_path : Path | str) -> list[str]:
    # Converts string directory_path to Path object
    directory_path = Path(directory_path)
    if directory_path.exists() and directory_path.is_dir():
        paths = directory_path.glob("*.txt")
    return [path.as_posix() for path in paths]

# Create the configs
filtration_configs = FiltrationConfig(
    synthetic_input_quality_threshold = 0.6,
    max_quality_retries = 2,
    critic_model = "gpt-5-mini"
)

# Evolution config
evolution_configs = EvolutionConfig(
   num_evolutions = 2,
   evolutions = {
       Evolution.MULTICONTEXT:0.1,
       Evolution.CONCRETIZING: 0.3,
       Evolution.CONSTRAINED: 0.4,
       Evolution.COMPARATIVE: 0.2
   }
) 

# Context Config
context_config = ContextConstructionConfig(
    critic_model="gpt-5.4-mini",
    max_contexts_per_document=2,
    context_quality_threshold=0.7,
    max_retries=2
)

# create the synthesizer
synthesizer = Synthesizer(
    model = "gpt-5.4-mini",
    filtration_config = filtration_configs,
    evolution_config = evolution_configs
)

# Generate the goldens
goldens = synthesizer.generate_goldens_from_docs(
    document_paths=get_docs_path(DOCS_PATH),
    max_goldens_per_context=3,
    context_construction_config=context_config
)

# Save the goldens
# make the goldens directory
GOLDENS_DIR = ROOT_PATH/"data"/"evaluation"/"goldens"
GOLDENS_DIR.mkdir(exist_ok=True,parents=True)
synthesizer.save_as(
    file_type="json",
    directory=GOLDENS_DIR.as_posix(),
    file_name="golden_dataset"
    )

