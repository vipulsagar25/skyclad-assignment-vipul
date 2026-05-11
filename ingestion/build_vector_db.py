import os
import json
import concurrent.futures
from multiprocessing import cpu_count
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models
from FlagEmbedding import BGEM3FlagModel

load_dotenv()

# CHANGE 1 & 2: Smaller chunks with paragraph-first separators
TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""]
)


def process_single_paper(paper_data):
    """
    Worker function to parse a single PDF and return chunks with per-chunk metadata.
    Runs in parallel via ProcessPoolExecutor.
    """
    paper_id = paper_data["paper_id"]
    pdf_path = f"data/pdfs/{paper_id}.pdf"

    if not os.path.exists(pdf_path):
        return []

    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        # Attach paper-level metadata to each page document
        for doc in docs:
            doc.metadata.update({
                "paper_id": paper_id,
                "title": paper_data["title"],
                "authors": paper_data["authors"],
                "url": paper_data["url"],
            })

        chunks = TEXT_SPLITTER.split_documents(docs)

        # CHANGE 3 & 5: Add chunk_index, total_chunks, page_number per chunk
        total = len(chunks)
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["total_chunks"] = total
            # PyPDFLoader stores the page number (0-indexed) in doc.metadata["page"]
            chunk.metadata["page_number"] = chunk.metadata.get("page", 0)
            chunk.metadata["section"] = "body"   # default — not reliably detectable from raw PDF

        return chunks

    except Exception as e:
        print(f"Error processing {paper_id}: {e}")
        return []


def build_vector_db():
    print("Initializing Qdrant client (local embedded mode)...")
    client = QdrantClient(path="local_qdrant")
    collection_name = "arxiv_papers"

    # CHANGE 4: Always delete and recreate to ensure clean chunk sizes
    if client.collection_exists(collection_name):
        print(f"Deleting existing collection to rebuild with new chunks...")
        client.delete_collection(collection_name)

    print(f"Creating collection '{collection_name}' with dense and sparse vectors...")
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
        }
    )

    metadata_file = "data/metadata.json"
    if not os.path.exists(metadata_file):
        print("Metadata file not found. Please run fetch_papers.py first.")
        return

    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"Loaded metadata for {len(metadata)} papers.")

    # --- PHASE 1: Parallel PDF Parsing ---
    print(f"Phase 1: Parsing {len(metadata)} PDFs using {cpu_count()} CPU cores...")
    all_chunks = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_count()) as executor:
        future_to_paper = {
            executor.submit(process_single_paper, paper): paper
            for paper in metadata
        }
        for future in concurrent.futures.as_completed(future_to_paper):
            paper = future_to_paper[future]
            try:
                chunks = future.result()
                if chunks:
                    all_chunks.extend(chunks)
                    print(f"  [{len(all_chunks)} total] Parsed {paper['paper_id']} -> {len(chunks)} chunks")
            except Exception as e:
                print(f"  [ERROR] {paper['paper_id']}: {e}")

    print(f"\nPhase 1 complete. Total chunks: {len(all_chunks)}")
    if not all_chunks:
        print("No chunks created — check PDF paths and metadata.")
        return

    # --- PHASE 2: Batched Embedding Generation ---
    print("\nPhase 2: Loading BGE-M3 model (FP16)...")
    bge_m3 = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

    texts = [chunk.page_content for chunk in all_chunks]
    metadatas = [chunk.metadata for chunk in all_chunks]

    # Store chunk text in payload so retriever can return it directly
    for i, meta in enumerate(metadatas):
        meta["chunk_text"] = texts[i]

    print(f"Generating embeddings and uploading {len(texts)} chunks (batch_size=128)...")
    batch_size = 128
    total_uploaded = 0

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_metadatas = metadatas[i:i + batch_size]

        embeddings = bge_m3.encode(batch_texts, return_dense=True, return_sparse=True)
        dense_vecs = embeddings["dense_vecs"]
        lexical_weights = embeddings["lexical_weights"]

        points = []
        for j in range(len(batch_texts)):
            sparse_dict = lexical_weights[j]
            points.append(
                models.PointStruct(
                    id=total_uploaded + j + 1,
                    vector={
                        "dense": dense_vecs[j].tolist(),
                        "sparse": models.SparseVector(
                            indices=[int(k) for k in sparse_dict.keys()],
                            values=[float(v) for v in sparse_dict.values()]
                        )
                    },
                    payload=batch_metadatas[j]
                )
            )

        client.upload_points(collection_name=collection_name, points=points)
        total_uploaded += len(batch_texts)
        print(f"  Uploaded {total_uploaded}/{len(texts)} chunks")

    print("\nVector DB build complete!")
    print(f"  Collection : {collection_name}")
    print(f"  Total docs : {total_uploaded}")
    print(f"  Chunk size : 512 tokens, overlap 50")


if __name__ == "__main__":
    build_vector_db()
