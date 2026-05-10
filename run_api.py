import uvicorn
import os

if __name__ == "__main__":
    # Explicitly define which directories to watch to avoid venv and data loops
    # This prevents the "Got unexpected extra arguments" shell error
    watch_dirs = ["agent", "api", "frontend"]
    
    print(f"Starting Skyclad API...")
    print(f"Watching directories: {watch_dirs}")
    
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=watch_dirs,
        timeout_keep_alive=60
    )
