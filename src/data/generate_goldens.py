from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from dotenv import load_dotenv
from pathlib import Path
from config.parameter_config import params_config

# Loading golden dataset related parameters
goldens_params = params_config.golden_dataset

# Load the Api key from the .env file
load_dotenv()

def generate_golden_dataset():

    # Define Root Path of the project
    ROOT_PATH = Path(__file__).resolve().parent.parent.parent
    print("ROOT_PATH: ",ROOT_PATH)

    # Defines the path to the goldens directory
    GOLDENS_DIR= ROOT_PATH/"data"/"evaluation"/"goldens"
    print("GOLDENS_DIR: ",GOLDENS_DIR)

    # Defines path of the processed text documents
    DOCS_PATH = ROOT_PATH/"data"/"processed"

    # Create the goldens directory if it doesn't exist
    GOLDENS_DIR.mkdir(parents=True, exist_ok=True)

    def get_docs_path(directory_path : Path | str) -> list[str]:
        # Converts string directory_path to Path object
        directory_path = Path(directory_path)
        if directory_path.exists() and directory_path.is_dir():
            paths = directory_path.glob("*.txt")
        return [path.as_posix() for path in paths]

    # load the config parameters
    filtration_params = goldens_params.filtration_config
    evolution_params = goldens_params.evolution_config
    context_params = goldens_params.context_construction_config

    # Create the configs
    filtration_configs = FiltrationConfig(
        synthetic_input_quality_threshold = filtration_params.filtration_threshold,
        max_quality_retries = filtration_params.max_quality_retires,
        critic_model = filtration_params.filtration_critic_model
    )

    # Evolution config
    evolution_configs = EvolutionConfig(
    num_evolutions = evolution_params.num_evolutions,
    evolutions = {
        Evolution.MULTICONTEXT:evolution_params.evolutions["multicontext"],
        Evolution.CONCRETIZING: evolution_params.evolutions["concretizing"],
        Evolution.CONSTRAINED: evolution_params.evolutions["constrained"],
        Evolution.COMPARATIVE: evolution_params.evolutions["comparative"]
    }
    ) 

    # Context Config
    context_config = ContextConstructionConfig(
        critic_model=context_params.context_critic_model,
        max_contexts_per_document=context_params.max_contexts_per_document,
        context_quality_threshold=context_params.context_threshold,
        max_retries=context_params.max_context_retries,
        chunk_size=context_params.context_chunk_size,
        chunk_overlap=context_params.context_chunk_overlap
    )

    # create the synthesizer
    synthesizer = Synthesizer(
        model = goldens_params.dataset_model,
        filtration_config = filtration_configs,
        evolution_config = evolution_configs
    )

    # Generate the goldens
    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=get_docs_path(DOCS_PATH),
        max_goldens_per_context=goldens_params.max_goldens_per_context,
        context_construction_config=context_config
    )

    # Save the goldens
    # make the goldens directory
    GOLDENS_DIR = ROOT_PATH/"data"/"evaluation"/"goldens"
    GOLDENS_DIR.mkdir(exist_ok=True,parents=True)
    synthesizer.save_as(
        file_type="json",
        directory=GOLDENS_DIR.as_posix(),
        file_name=goldens_params.golden_dataset_filename
        )

if __name__ == "__main__":
    generate_golden_dataset()
