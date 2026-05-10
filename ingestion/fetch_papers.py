import os
import json
import time
import arxiv
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def fetch_arxiv_papers(max_results: int = 100):
    """
    Step 1: Fetch recent cs.AI papers from arXiv.
    Downloads PDFs and saves metadata to data/metadata.json.
    """
    # Ensure directories exist
    os.makedirs("data/pdfs", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    
    metadata_file = "data/metadata.json"
    
    # Load existing metadata if any
    existing_metadata = []
    if os.path.exists(metadata_file):
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                existing_metadata = json.load(f)
        except json.JSONDecodeError:
            pass
    
    # Map for easy updates and avoiding duplicates
    metadata_map = {item['paper_id']: item for item in existing_metadata}
    
    print(f"Searching for up to {max_results} recent cs.AI papers on arXiv...")
    
    # Construct the default API client
    client = arxiv.Client()

    # Search for cs.AI category, sorted by submitted date (most recent first)
    search = arxiv.Search(
        query="cat:cs.AI",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )
    
    downloaded_count = 0
    results = list(client.results(search))
    total_results = len(results)
    
    for i, paper in enumerate(results):
        try:
            # Extract paper ID from entry ID
            paper_id = paper.get_short_id()
            pdf_path = f"data/pdfs/{paper_id}.pdf"
            
            # 5. Skip papers that are already downloaded (check if file exists)
            if os.path.exists(pdf_path):
                print(f"Skipping {i+1}/{total_results}: {paper.title} (Already downloaded)")
                continue
                
            # 6. Print progress
            print(f"Downloading {i+1}/{total_results}: {paper.title}")
            
            # Download PDF
            paper.download_pdf(dirpath="data/pdfs", filename=f"{paper_id}.pdf")
            
            # Prepare metadata
            paper_metadata = {
                "paper_id": paper_id,
                "title": paper.title,
                "authors": [author.name for author in paper.authors],
                "abstract": paper.summary,
                "published_date": paper.published.isoformat(),
                "url": paper.entry_id,
                "categories": paper.categories
            }
            
            metadata_map[paper_id] = paper_metadata
            
            # Write updated metadata to file immediately so we don't lose data on crash
            with open(metadata_file, "w", encoding="utf-8") as f:
                json.dump(list(metadata_map.values()), f, indent=4)
                
            downloaded_count += 1
            
            # 7. Add a 1 second sleep between downloads to avoid rate limiting
            time.sleep(1)
            
        except Exception as e:
            # 8. Handle exceptions per paper
            print(f"Error downloading {paper.title}: {e}")
            continue

    print(f"Finished. Downloaded {downloaded_count} new papers.")

if __name__ == "__main__":
    fetch_arxiv_papers()
