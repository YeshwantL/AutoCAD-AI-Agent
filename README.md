# AutoCAD Agentic AI MVP

## Install

```powershell
pip install -r requirements.txt
```

## Run (Mock Mode)

```powershell
python -m src.cli "make a 2-bed room layout with a balcony" --mock --out-dir out
```

## Remote Linux GPU Server over SSH Tunnel

### 1. Start the LLM server on the remote Linux host

**Option A: vLLM (dual GPU, bound to localhost)**
```bash
vllm serve Qwen/Qwen2.5-32B-Instruct-AWQ \
  --tensor-parallel-size 2 \
  --host 127.0.0.1 \
  --port 8000
```

**Option B: Ollama**
```bash
OLLAMA_HOST=127.0.0.1:11434 ollama serve
ollama pull qwen2.5:32b
```

### 2. Open the SSH tunnel from Windows

For vLLM (`8000`):
```powershell
ssh -N -L 8000:localhost:8000 user@server
```

For Ollama (`11434`):
```powershell
ssh -N -L 11434:localhost:11434 user@server
```

### 3. Verify the tunnel and run the agent (Windows PowerShell)

For vLLM:
```powershell
$env:OPENAI_BASE_URL="http://localhost:8000/v1"
$env:OPENAI_MODEL="Qwen/Qwen2.5-32B-Instruct-AWQ"
$env:OPENAI_API_KEY="local"
$env:OPENAI_TIMEOUT="120"
python scripts/check_llm.py
python -m src.cli "make a 2-bed room layout with a balcony" --out-dir out
```

For Ollama:
```powershell
$env:OPENAI_BASE_URL="http://localhost:11434/v1"
$env:OPENAI_MODEL="qwen2.5:32b"
$env:OPENAI_API_KEY="local"
$env:OPENAI_TIMEOUT="120"
python scripts/check_llm.py
python -m src.cli "make a 2-bed room layout with a balcony" --out-dir out
```

## Run (OpenAI Cloud API)

```powershell
$env:OPENAI_API_KEY="sk-..."
$env:OPENAI_MODEL="gpt-4o-mini"
python -m src.cli "make a 2-bed room layout with a balcony" --out-dir out
```

Optional flags: `--bridge scr|oda|all`.

## MCP Server (stdio)

Run directly:
```powershell
python -m src.mcp_server
```

Example MCP client config:
```json
{
  "mcpServers": {
    "autocad-agent": {
      "command": "python",
      "args": ["D:/AutoCAD Agent/src/mcp_server.py"]
    }
  }
}
```
