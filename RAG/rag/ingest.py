import os
import pandas as pd

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredWordDocumentLoader,
    UnstructuredPowerPointLoader
)

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

VECTOR_DB_PATH = os.path.join(
    BASE_DIR,
    "vector_db"
)


def load_file(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    print(f"Reading file: {file_path}")
    print(f"Extension: {extension}")

    try:
        if extension == ".pdf":
            return PyPDFLoader(file_path).load()

        elif extension == ".txt":
            return TextLoader(file_path).load()

        elif extension == ".csv":
            return CSVLoader(file_path).load()

        elif extension == ".docx":
            return UnstructuredWordDocumentLoader(file_path).load()

        elif extension == ".pptx":
            return UnstructuredPowerPointLoader(file_path).load()

        elif extension == ".xlsx":
            df = pd.read_excel(file_path)

            return [
                Document(
                    page_content=df.to_string(index=False)
                )
            ]

        elif extension == ".json":
            with open(file_path, "r", encoding="utf-8") as f:
                return [
                    Document(page_content=f.read())
                ]

        elif extension == ".md":
            with open(file_path, "r", encoding="utf-8") as f:
                return [
                    Document(page_content=f.read())
                ]

        else:
            print(f"Unsupported file type: {extension}")
            return []

    except Exception as e:
        print(f"Failed loading {file_path}")
        print(e)
        return []

def ingest_files(file_paths):

    all_docs = []

    for file_path in file_paths:
        print("Loading:", file_path)

        docs = load_file(file_path)

        # Skip empty files
        if docs:
            all_docs.extend(docs)
        else:
            print(f"Skipped unsupported/empty file: {file_path}")

    # Safety check
    if not all_docs:
        raise ValueError(
            "No readable content found in uploaded files."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(all_docs)

    # Safety check
    if not chunks:
        raise ValueError(
            "No text chunks generated from uploaded files."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(
        chunks,
        embeddings
    )

    db.save_local(VECTOR_DB_PATH)

    print("✅ Multi-format vector DB created")