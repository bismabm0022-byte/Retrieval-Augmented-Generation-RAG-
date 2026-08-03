import os
import pandas as pd
import matplotlib.pyplot as plt
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# Sample Technical Document
SAMPLE_TEXT = """# RAG Architecture and Document Processing

Retrieval-Augmented Generation (RAG) is an architectural pattern that enhances the accuracy and reliability of large language models (LLMs) by fetching relevant facts from an external knowledge base.

## Step 1: Document Loading & Preparation
Before any search can take place, raw source documents must be ingested, cleaned, and split. Unstructured documents such as PDF files, Markdown notes, or HTML pages contain headers, footers, and varying structural elements.

## Step 2: Text Chunking
Chunking is the process of breaking large texts into smaller, logical pieces. 
- Character Splitters split purely on length or single characters.
- Recursive Character Splitters attempt to keep paragraphs, sentences, and words together by trying multiple separator rules iteratively.

If a chunk is too large, the retrieved information contains excessive noise. If a chunk is too small, critical context is lost, resulting in poor LLM answers.

## Step 3: Embeddings & Vector Search
Once text is chunked, an embedding model converts each chunk into a high-dimensional dense vector. These vectors capture deep semantic relationships across dimensions.
"""

def run_chunking_experiment(text: str):
    """Splits text using Character and Recursive splitters across various sizes."""
    sizes = [100, 250, 500]
    overlap = 30
    results = []

    for size in sizes:
        # Character Splitter
        char_splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=size,
            chunk_overlap=overlap,
            length_function=len
        )
        char_chunks = char_splitter.split_text(text)

        # Recursive Character Splitter
        rec_splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len
        )
        rec_chunks = rec_splitter.split_text(text)

        results.append({
            "Target Size": size,
            "Char Splitter Chunks": len(char_chunks),
            "Char Avg Len": sum(len(c) for c in char_chunks) // max(len(char_chunks), 1),
            "Recursive Splitter Chunks": len(rec_chunks),
            "Recursive Avg Len": sum(len(c) for c in rec_chunks) // max(len(rec_chunks), 1),
        })

    return pd.DataFrame(results)

def generate_embeddings(chunks: list):
    """Generates dense vector embeddings using a local HuggingFace model."""
    print("\nLoading HuggingFace Embeddings (all-MiniLM-L6-v2)...")
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embedding_model.embed_documents(chunks)
    return embeddings

def plot_chunk_distribution(chunks: list, output_filename="chunk_distribution.png"):
    """Plots and saves the chunk character length distribution."""
    lengths = [len(c) for c in chunks]
    plt.figure(figsize=(8, 4))
    plt.bar(range(1, len(lengths) + 1), lengths, color="#3498db")
    plt.axhline(y=250, color="r", linestyle="--", label="Target Chunk Size (250)")
    plt.title("Chunk Length Distribution (Recursive Character Splitter)")
    plt.xlabel("Chunk Index")
    plt.ylabel("Character Count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_filename)
    print(f"Saved chunk distribution plot to '{output_filename}'.")

if __name__ == "__main__":
    print("=== Step 1: Loading Document ===")
    print(f"Total Source Characters: {len(SAMPLE_TEXT)}\n")

    print("=== Step 2: Comparing Text Splitters ===")
    df_results = run_chunking_experiment(SAMPLE_TEXT)
    print(df_results.to_string(index=False))

    print("\n=== Step 3: Selected Chunking & Embeddings ===")
    selected_splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=30)
    selected_chunks = selected_splitter.split_text(SAMPLE_TEXT)
    
    embeddings = generate_embeddings(selected_chunks)
    print(f"Generated {len(embeddings)} vectors with dimension size {len(embeddings[0])}.")

    print("\n=== Step 4: Visualizing Chunk Lengths ===")
    plot_chunk_distribution(selected_chunks)
    
    print("\n=== Pipeline Execution Complete ===")
