from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings_model():
    return HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")

embeddings = get_embeddings_model()
