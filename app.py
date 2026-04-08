"""
Hugging Face Spaces entrypoint.
Delegates to the FastAPI server via uvicorn.
"""
import uvicorn
from server.main import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860, workers=1)
