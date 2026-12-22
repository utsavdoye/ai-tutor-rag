import os

# Tests must run without Ollama, so switch on the offline stand-ins before app.config loads.
os.environ["FAKE_MODELS"] = "1"
