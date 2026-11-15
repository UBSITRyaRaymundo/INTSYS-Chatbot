import os
import chromadb

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag import (vector_store, DATA_FOLDER_PATH, CHUNK_SIZE_IN_CHARACTERS,
                 CHUNK_OVERLAP_IN_CHARACTERS, NUMBER_OF_CHUNKS_PER_BATCH)

already_stored_file_names = {
    os.path.basename(stored_metadata["source"])
    for stored_metadata in vector_store.get()["metadatas"]
    if stored_metadata and "source" in stored_metadata
}

new_pages = []
for file_name in sorted(os.listdir(DATA_FOLDER_PATH)):
    if file_name in already_stored_file_names:
        continue
    file_path = os.path.join(DATA_FOLDER_PATH, file_name)
    if file_name.lower().endswith(".pdf"):
        new_pages += PyPDFLoader(file_path).load()
        print("Found new file:", file_name)
    elif file_name.lower().endswith(".md"):
        new_pages += TextLoader(file_path, encoding="utf-8").load()
        print("Found new file:", file_name)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE_IN_CHARACTERS,
    chunk_overlap=CHUNK_OVERLAP_IN_CHARACTERS,
)
new_text_chunks = [text_chunk for text_chunk in text_splitter.split_documents(new_pages)
                   if text_chunk.page_content.strip()]
print("New chunks:", len(new_text_chunks))

for batch_start_position in range(0, len(new_text_chunks), NUMBER_OF_CHUNKS_PER_BATCH):
    batch_end_position = batch_start_position + NUMBER_OF_CHUNKS_PER_BATCH
    vector_store.add_documents(new_text_chunks[batch_start_position:batch_end_position])
    print("Embedded", min(batch_end_position, len(new_text_chunks)), "of", len(new_text_chunks))
print("Done.")


client = chromadb.PersistentClient(path="chroma_db")

collections = client.list_collections()

if not collections:
    print("No collections found.")
else:
    for col in collections:
        print(f"Collection Name: '{col.name}' | Total Chunks: {col.count()}")

