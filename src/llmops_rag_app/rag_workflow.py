from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pathlib import Path
from dotenv import load_dotenv
from typing import TypedDict
from langfuse import get_client
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END,START,StateGraph 
from config.parameter_config import params_config

app_params = params_config.rag_app

# Load the api keys
load_dotenv()

# Langfuse Client
langfuse = get_client()

# Load the system prompt
system_prompt = langfuse.get_prompt(
    name="rag_app_system_prompt",
    type="text",
    label=app_params.prompt_label
)

print("System prompt fetched: ", system_prompt.prompt)

# Create the LLM and Embedder instances
llm=ChatOpenAI(model = app_params.llm)
embedder=OpenAIEmbeddings(model = app_params.embedding_model,dimensions = app_params.embedding_dimensions) # default = 1536

chunk_size = app_params.chunk_size
chunk_overlap = app_params.chunk_overlap

REPO_ROOT = Path(__file__).parent.parent.parent
PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
VECTOR_STORE_DIR = REPO_ROOT / "saved-embeddings"


# Load and update knowledge base
def upsert_documents(chunk_size: int, chunk_overlap: int):

        # Loads the documents from the processed data directory
        loader = DirectoryLoader(path=PROCESSED_TRANSCRIPTS_DIR.as_posix(), #Return string representation of the path
                         loader_cls=TextLoader,
                         show_progress=True,
                         )
        
        # load the documents
        docs = loader.load()

        # Displays the loaded document
        print(docs[0].page_content[0:1000])   # Display the first 1000 characters of the first document

        # Chunk the text
        chunker = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                                        chunk_size=chunk_size,
                                        chunk_overlap=chunk_overlap,
                                        encoding_name=app_params.tokenizer_encoding)
        

        chunks = chunker.split_documents(docs)

        print(f"Chunks: {len(chunks)}")

        # Vector Store
        vs = Chroma(collection_name=app_params.collection_name,
            embedding_function=embedder,
            persist_directory=VECTOR_STORE_DIR.as_posix())

        # Add the chunks to the vector store
        vs.add_documents(chunks)

        return vs

def load_knowledge_base():

    # Vector Store
    vs = Chroma(collection_name=app_params.collection_name,
    embedding_function=embedder,
    persist_directory=VECTOR_STORE_DIR.as_posix())

    return vs

if VECTOR_STORE_DIR.exists():
    vs = load_knowledge_base()
else:
    vs = upsert_documents(chunk_size,chunk_overlap)

# create the retriever
retriever = vs.as_retriever(search_type=app_params.search_type,
                            search_kwargs = {"k":app_params.k})


class RAGState(TypedDict):
    query: str
    retrieved_docs: list[Document]
    context: str
    prompt: ChatPromptTemplate
    response: str

def retrieve(state: RAGState) -> dict:
  query = state["query"]
  retrieved_docs = retriever.invoke(query)
  context = "\n\n".join([doc.page_content for doc in retrieved_docs])
  return {"retrieved_docs": retrieved_docs, "context": context}


def augmentation(state: RAGState) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt.prompt),
        ("human","context: {context}\n\nquery: {query}\n\n")
    ])
    return {"prompt": prompt}

def generation(state: RAGState) -> dict:
    query = state["query"]
    context = state["context"]
    prompt = state["prompt"]
    rag_chain = prompt |llm | StrOutputParser()
    response = rag_chain.invoke({"query": query, "context": context})
    return {"response": response}

# Create the graph
graph_builder = StateGraph(RAGState)
graph_builder.add_node("retrieve", retrieve)
graph_builder.add_node("augmentation", augmentation)
graph_builder.add_node("generation", generation)

graph_builder.add_edge(START, "retrieve")
graph_builder.add_edge("retrieve", "augmentation")
graph_builder.add_edge("augmentation", "generation")
graph_builder.add_edge("generation", END)

graph = graph_builder.compile()

result = graph.invoke({
    "query":"how much fine was imposed on the lawyer who used fake evidences from chatgpt"
})

print(result["response"])

result["context"]