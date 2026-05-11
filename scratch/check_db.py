from qdrant_client import QdrantClient

client = QdrantClient(path="local_qdrant")
collection_name = "arxiv_papers"

if client.collection_exists(collection_name):
    count = client.count(collection_name).count
    print(f"Collection '{collection_name}' exists with {count} points.")
    
    # Scroll a few points to check payload
    points, _ = client.scroll(collection_name=collection_name, limit=5, with_payload=True)
    for i, point in enumerate(points):
        print(f"\nPoint {i+1}:")
        payload = point.payload
        text = payload.get("chunk_text", "")
        print(f"  Text length: {len(text)} characters")
        print(f"  Metadata: { {k: v for k, v in payload.items() if k != 'chunk_text'} }")
else:
    print(f"Collection '{collection_name}' does not exist.")
