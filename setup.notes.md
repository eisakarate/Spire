
## install qdrant

`docker run -d --name qdrant-local --restart unless-stopped -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant`

## install ollama using powershell

`irm https://ollama.com/install.ps1 | iex`

Check it by navigating to `http://localhost:11434.`

Open Start → Edit environment variables for your account and add these two User variables so Ollama caches the model efficiently and caps context memory:

OLLAMA_KEEP_ALIVE = 15m (keeps the model warm in RAM during active editing sessions)

OLLAMA_CONTEXT_LENGTH = 8192 (prevents over-allocating KV cache RAM)

Right-click the Ollama icon in your Windows system tray → Quit Ollama, then relaunch Ollama from the Start menu so the new variables take effect.