"""Entry point for Hugging Face Spaces / Render / local run."""
import os

from webapp.dashboard import demo

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
