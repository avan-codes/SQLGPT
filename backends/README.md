# SQLGPT Backends

Three self-contained FastAPI backends serving trained SQLGPT models from Hugging Face
(`pranjalsaini/SQLGPT-10M`, `pranjalsaini/SQLGPT-15M`, `pranjalsaini/SQLGPT-30M`).

## Layout

| Backend | Model | Port | Dir |
|---------|-------|------|-----|
| sqlgpt-10m | SQLGPT-10M (35M params) | 8010 | `sqlgpt-10m/` |
| sqlgpt-15m | SQLGPT-15M (49M params) | 8015 | `sqlgpt-15m/` |
| sqlgpt-30m | SQLGPT-30M (77M params) | 8030 | `sqlgpt-30m/` |

## Run one backend

```bash
cd backends/sqlgpt-10m
pip install -r requirements.txt
python app.py
# POST http://localhost:8010/generate
```

## Run all three

```bash
./start_all.sh
```

## Example request

```bash
curl -X POST http://localhost:8010/generate \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the notes for South Australia?"}'
```

## License

MIT. Model weights from `pranjalsaini` on Hugging Face Hub.
