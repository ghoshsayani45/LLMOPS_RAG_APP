from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pathlib import Path
from dotenv import load_dotenv
from typing import TypedDict
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END,START,StateGraph 

# Load the api keys
load_dotenv()

# Create the LLM and Embedder instances
llm=ChatOpenAI(model = "gpt-5-mini")
embedder=OpenAIEmbeddings(model = "text-embedding-3-small",dimensions = 1024) # default = 1536

# Loads the documents from the processed data directory
loader = DirectoryLoader(path=Path("../data/processed").as_posix(), #Return string representation of the path
                         loader_cls=TextLoader,
                         show_progress=True,
                         )
docs = loader.load()

# Displays the loaded document
docs[0].page_content[0:1000]    # Display the first 1000 characters of the first document

# Chunk the text
chunker = RecursiveCharacterTextSplitter(chunk_size=500,
                                        chunk_overlap=50)

chunks = chunker.split_documents(docs)

print(f"Chunks: {len(chunks)}")

# Vector Store
vs = Chroma(collection_name="rag-demo",
            embedding_function=embedder,
            persist_directory="../saved_embeddings")

# Add the chunks to the vector store
vs.add_documents(chunks)

# create the retriever
retriever = vs.as_retriever(search_kwargs = {"k":3})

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
        ("system", """You are a helpful assistant. Answer the user query
                      based on the given context only. If you do not know the answer
                      say I don't know. Do not add any preamble to the response"""),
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