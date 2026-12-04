
## install qdrant

`docker run -d --name qdrant-local --restart unless-stopped -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant`

## install ollama using powershell

`irm https://ollama.com/install.ps1 | iex`

Check it by navigating to `http://localhost:11434.`

## install models

use `Command Prompt` to avoid powershell issue.

`cmd /c "ollama pull nomic-embed-text && ollama pull qwen3:8b"`

This will take a while because `qwen3:8b` is 5GB

Verify the installation using PowerShell

`Invoke-RestMethod -Uri "http://localhost:11434/api/tags" | Select-Object -ExpandProperty models | Select-Object name, size`

Following should appear:

```text
name                          size
----                          ----
qwen3:8b                5225388164
nomic-embed-text:latest  274302450
```