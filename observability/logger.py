import logging
import json
import os
from datetime import datetime

# Create logs directory if it doesn't exist
os.makedirs("logs", exist_ok=True)

# Configure logging with FileHandler and StreamHandler
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler("logs/agent_traces.log"),
        logging.StreamHandler()
    ]
)

def log_trace(query_id: str, event: dict) -> None:
    """
    Logs structured trace data for an agent event.
    """
    log_entry = {
        "query_id": query_id,
        "timestamp": datetime.now().isoformat(),
        **event
    }
    logging.info(json.dumps(log_entry))
