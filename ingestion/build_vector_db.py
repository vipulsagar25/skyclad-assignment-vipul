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

def process_single_paper(paper_data):
    """
    Worker function to parse a single PDF and return chunks.
    This runs in parallel.
    """
    paper_id = paper_data['paper_id']
    pdf_path = f"data/pdfs/{paper_id}.pdf"
    
    if not os.path.exists(pdf_path):
        return []
        
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        
        for doc in docs:
            doc.metadata.update({
                "paper_id": paper_id,
                "title": paper_data['title'],
                "authors": paper_data['authors'],
                "url": paper_data['url']
            })
            
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200
        )
        return text_splitter.split_documents(docs)
    except Exception as e:
        print(f"Error processing {paper_id}: {e}")
        return []

def build_vector_db():
    print("Initializing Qdrant client (local embedded mode)...")
    client = QdrantClient(path="local_qdrant")
    collection_name = "arxiv_papers"
    
    # Setup collection
    if not client.collection_exists(collection_name):
        print(f"Creating collection '{collection_name}'...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(size=1024, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            }
        )
    else:
        print(f"Collection '{collection_name}' already exists.")
        
    metadata_file = "data/metadata.json"
    if not os.path.exists(metadata_file):
        print("Metadata file not found.")
        return
        
    with open(metadata_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    # --- PHASE 1: Parallel PDF Parsing ---
    print(f"Phase 1: Parsing {len(metadata)} PDFs using {cpu_count()} cores...")
    all_chunks = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=cpu_count()) as executor:
        future_to_paper = {executor.submit(process_single_paper, paper): paper for paper in metadata}
        for future in concurrent.futures.as_completed(future_to_paper):
            chunks = future.result()
            if chunks:
                all_chunks.extend(chunks)
                if len(all_chunks) % 100 == 0:
                    print(f"Created {len(all_chunks)} chunks so far...")

    print(f"Total chunks created: {len(all_chunks)}")
    if not all_chunks:
        return
        
    # --- PHASE 2: Batched Embedding Generation ---
    print("Phase 2: Generating BGE-M3 hybrid embeddings (FP16)...")
    # Initialize model once for the whole batch
    bge_m3 = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)
    
    texts = [chunk.page_content for chunk in all_chunks]
    metadatas = [chunk.metadata for chunk in all_chunks]
    for i, meta in enumerate(metadatas):
        meta["chunk_text"] = texts[i]
    
    batch_size = 128 # Increased for better throughput
    total_uploaded = 0
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]
        batch_metadatas = metadatas[i:i+batch_size]
        
        embeddings = bge_m3.encode(batch_texts, return_dense=True, return_sparse=True)
        dense_vecs = embeddings['dense_vecs']
        lexical_weights = embeddings['lexical_weights']
        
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
        print(f"Uploaded {total_uploaded}/{len(texts)} chunks")
        
    print("Vector DB build complete!")

if __name__ == "__main__":
    build_vector_db()
