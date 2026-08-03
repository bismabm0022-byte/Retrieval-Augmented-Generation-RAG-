# Retrieval-Augmented-Generation-RAG-
[ Raw Document ] ➔ [ Normalization ] ➔ [ Text Splitting / Chunking ] ➔ [ Vector Embeddings ] ➔ [ Vector Database ]
This repository demonstrates how different chunking strategies and sizes impact text segmentation, structural integrity, and vector embedding quality.
## Core Concepts

### 1. What are Embeddings?
Embeddings are high-dimensional numerical vector representations of text strings. Unlike sparse one-hot encodings or keyword-based representations, dense embeddings map semantic meaning into a continuous vector space where semantically similar texts are geographically close (measured via Cosine Similarity, Euclidean Distance, or Dot Product).

### 2. Why Embeddings are Needed
- **Semantic Understanding:** LLMs and vector search engines cannot calculate mathematical similarity on raw text directly.
- **Beyond Keyword Matching:** Enables matching intent even when exact words differ (e.g., matching *"How to fix a flat tire"* with *"Punctured wheel repair guide"*).
- **Efficient Retrieval:** High-dimensional vector indexing (e.g., HNSW, IVF) enables millisecond-level similarity searches across millions of document chunks.

### 3. Chunking Strategies
Chunking is the process of breaking long unstructured documents into smaller, coherent blocks. Key parameters include:
- **Chunk Size:** Maximum number of characters or tokens per chunk.
- **Chunk Overlap:** Number of overlapping characters/tokens between adjacent chunks to maintain context across split boundaries.

### 4. Text Splitters
- **CharacterTextSplitter:** Splits strictly on a single user-defined delimiter (e.g., `\n\n`).
- **RecursiveCharacterTextSplitter:** Recursively tries a hierarchy of delimiters (`["\n\n", "\n", " ", ""]`) to split text while preserving document structure (paragraphs, sentences, words).

### 5. Preparing Documents for RAG
1. **Load:** Ingest raw documents (PDF, Markdown, HTML, TXT).
2. **Clean:** Normalize whitespace, remove headers/footers or corrupted markup.
3. **Chunk:** Apply text splitters tailored to document type and model context limits.
4. **Embed:** Convert text chunks into dense floating-point vectors using an embedding model (e.g., `all-MiniLM-L6-v2`, `text-embedding-3-small`).
5. **Index:** Store vectors alongside original text metadata in a Vector Store (Chroma, FAISS, Pinecone).

---

## 📁 Project Structure

```text
rag-chunking-embeddings/
│
├── rag_chunking_experiment.py  # Main Python execution script
├── requirements.txt            # Python dependencies
├── chunk_distribution.png      # Generated chunk length visualization plot
└── README.md                   # Complete documentation and findings
