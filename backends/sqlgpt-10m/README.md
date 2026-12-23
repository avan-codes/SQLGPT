# SQLGPT SQLGPT-10M Backend

FastAPI text-to-SQL backend serving the trained **SQLGPT-10M** model from Hugging Face
(`pranjalsaini/SQLGPT-10M`).

## Endpoints

### `GET /health`
Health check. Returns model name and device.

### `POST /generate`
Generate SQL from a natural-language question.

Request body:
```json
{{
  "question": "What are the notes for South Australia?",
  "schema": "table(c0 TEXT, c1 TEXT, c2 TEXT)",
  "max_new_tokens": 60,
  "temperature": 0.7,
  "top_k": 50
}}
```

Response:
```json
{{
  "question": "What are the notes for South Australia?",
  "schema": "table(c0 TEXT, c1 TEXT, c2 TEXT)",
  "sql": "SELECT Notes FROM table WHERE Country = south australia",
  "raw": "...",
  "model": "SQLGPT-10M"
}}
```

## Run

```bash
pip install -r requirements.txt
python app.py
# Server on http://0.0.0.0:8010
```

## Example

```bash
curl -X POST http://localhost:8010/generate \
  -H 'Content-Type: application/json' \
  -d '{{"question":"What are the notes for South Australia?"}}'
```

## Model

Weights loaded from Hugging Face Hub: `pranjalsaini/SQLGPT-10M` (MIT license).
Trained from scratch on WikiSQL (`shahrukhkhan/wikisql`).

Prompt format:
```
### Instruction:
<question>
### SQL:
```
