from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv
from logging import getLogger, StreamHandler, Formatter, INFO
from pathlib import Path
from llmops_rag_app.rag_workflow import graph
from time import sleep
from config.parameter_config import params_config

# Load the API Key
load_dotenv()

evaluation_params = params_config.evaluation_dataset

def generate_evaluation_dataset():

    # create the logger
    logger = getLogger(name="Dataset Logger")

    # add stream handler
    handler = StreamHandler()
    logger.addHandler(handler)
    logger.setLevel(INFO)

    # add Formatter
    formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)

    # Create paths
    ROOT_DIR = Path(__file__).resolve().parent.parent.parent
    print(ROOT_DIR)

    GOLDENS_PATH = ROOT_DIR / "data" / "evaluation" / "goldens" / "golden_dataset_final.json"
    EVALUATION_DATA_DIR = GOLDENS_PATH.parent.parent / "eval_dataset"

    print("Goldens Path: ",GOLDENS_PATH)
    print("Eval dataset dir: ",EVALUATION_DATA_DIR)

    # create directory
    EVALUATION_DATA_DIR.mkdir(exist_ok=True,parents=True)

    # dataset to read goldens from
    golden_dataset = EvaluationDataset()
    golden_dataset.add_goldens_from_json_file(file_path=GOLDENS_PATH)
    print("golden_dataset loaded")

    # dataset to hold produced test cases
    evaluation_dataset = EvaluationDataset()


    # Invoke the RAG Application
    for count, golden in enumerate(golden_dataset.goldens,1):
        print("golden")
        final_state = graph.invoke({"query":golden.input})
        sleep(3)
        test_case = LLMTestCase(
            input = golden.input,
            actual_output=final_state.get("response"),
            expected_output=golden.expected_output,
            retrieval_context=[doc.page_content for doc in final_state.get("retrieved_docs")]
        )
        evaluation_dataset.add_test_case(test_case=test_case)
        logger.log(level=INFO, msg=f"Added test case no. {count}")

    

    # Save the dataset along with test cases
    evaluation_dataset.save_as(
        file_type="json",
        directory=EVALUATION_DATA_DIR,
        file_name=evaluation_params.evaluation_dataset_filename,
        include_test_cases=True
    )

if __name__ == "__main__":
    generate_evaluation_dataset()