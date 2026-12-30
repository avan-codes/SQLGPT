import math
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
import uvicorn


# Model architecture (matches all SQL_GPT_Models checkpoints)
class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class LN(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.s = nn.Parameter(torch.ones(d))
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.s * (x - mean) / torch.sqrt(var + self.eps) + self.b


class FF(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c["emb_dim"], 4 * c["emb_dim"]),
            GELU(),
            nn.Linear(4 * c["emb_dim"], c["emb_dim"]),
        )

    def forward(self, x):
        return self.net(x)


class Attn(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["emb_dim"]
        h = c["n_heads"]
        hd = d // h
        self.h = h
        self.hd = hd
        self.wq = nn.Linear(d, d, bias=c["qkv_bias"])
        self.wk = nn.Linear(d, d, bias=c["qkv_bias"])
        self.wv = nn.Linear(d, d, bias=c["qkv_bias"])
        self.drop = nn.Dropout(c["drop_rate"])
        self.register_buffer("mask", torch.triu(torch.ones(c["context_length"], c["context_length"]), 1))
        self.out = nn.Linear(d, d)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.h, self.hd).transpose(1, 2)
        k = self.wk(x).view(b, t, self.h, self.hd).transpose(1, 2)
        v = self.wv(x).view(b, t, self.h, self.hd).transpose(1, 2)
        s = q @ k.transpose(2, 3)
        s.masked_fill_(self.mask.bool()[:t, :t], -float("inf"))
        w = torch.softmax(s / math.sqrt(self.hd), dim=-1)
        w = self.drop(w)
        cc = (w @ v).transpose(1, 2).contiguous().view(b, t, self.h * self.hd)
        return self.out(cc)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.att = Attn(c)
        self.ff = FF(c)
        self.n1 = LN(c["emb_dim"])
        self.n2 = LN(c["emb_dim"])
        self.do = nn.Dropout(c["drop_rate"])

    def forward(self, x):
        s = x
        x = self.n1(x)
        x = self.att(x)
        x = self.do(x)
        x = x + s
        s = x
        x = self.n2(x)
        x = self.ff(x)
        x = self.do(x)
        x = x + s
        return x


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.tok = nn.Embedding(c["vocab_size"], c["emb_dim"])
        self.pos = nn.Embedding(c["context_length"], c["emb_dim"])
        self.do = nn.Dropout(c["drop_rate"])
        self.blocks = nn.Sequential(*[Block(c) for _ in range(c["n_layers"])])
        self.fn = LN(c["emb_dim"])
        self.head = nn.Linear(c["emb_dim"], c["vocab_size"], bias=False)

    def forward(self, idx):
        b, t = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        x = self.do(x)
        x = self.blocks(x)
        x = self.fn(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Backend with on-demand model loading
# ---------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS_DIR = os.path.join(ROOT, "SQL_GPT_Models")
DEVICE = os.environ.get("SQLGPT_DEVICE", "cpu")
PORT = int(os.environ.get("SQLGPT_PORT", "8010"))

# label -> checkpoint path
AVAILABLE_MODELS: List[Dict[str, str]] = [
    {"label": "SQLGPT-10M (instruction-tuned)", "path": os.path.join(MODELS_DIR, "10M_finetuned.pt")},
    {"label": "SQLGPT-15M (instruction-tuned)", "path": os.path.join(MODELS_DIR, "15M_finetuned.pt")},
    {"label": "SQLGPT-30M (instruction-tuned)", "path": os.path.join(MODELS_DIR, "30M_finetuned.pt")},
]
AVAILABLE_MODELS = [m for m in AVAILABLE_MODELS if os.path.exists(m["path"])]


class SQLGPTModel:
    """Single loaded checkpoint with its own config-derived architecture."""
    def __init__(self, checkpoint_path: str, device=DEVICE):
        self.device = torch.device(device)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["c"]
        state = ckpt["m"]

        self.model = GPT(self.cfg)
        # Drop the causal mask buffer so loading is robust regardless of context length;
        # it is re-created in GPT.__init__.
        state = {k: v for k, v in state.items() if k != "att.mask" and not k.endswith(".att.mask")}
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.tok = tiktoken.get_encoding("gpt2")
        self.eos = 50256

    @torch.no_grad()
    def generate(self, question, db_schema=None, max_new_tokens=60, temperature=0.0, top_k=50):
        if db_schema and db_schema.strip():
            prompt = f"### Instruction:\n{question}\nSchema: {db_schema}\n### SQL:\n"
        else:
            prompt = f"### Instruction:\n{question}\n### SQL:\n"

        ids = self.tok.encode(prompt, allowed_special={"<|endoftext|>"})
        if len(ids) == 0:
            ids = [self.eos]
        seq = torch.tensor([ids], device=self.device)
        max_ctx = self.cfg["context_length"]
        generated = seq

        for _ in range(max_new_tokens):
            context = generated[:, -max_ctx:]
            logits = self.model(context)
            ntl = logits[:, -1, :]
            if temperature and temperature > 0:
                ntl = ntl / temperature
            if top_k and top_k > 0:
                top_k = min(top_k, ntl.size(-1))
                vals, _ = torch.topk(ntl, top_k, dim=-1)
                ntl = ntl.masked_fill(ntl < vals[:, -1:], -float("inf"))
            probs = F.softmax(ntl, dim=-1)
            if temperature and temperature > 0:
                nt = torch.multinomial(probs, num_samples=1)
            else:
                nt = torch.argmax(ntl, dim=-1, keepdim=True)
            generated = torch.cat((generated, nt), dim=1)
            if nt.item() == self.eos:
                break

        text = self.tok.decode(generated[0].tolist())
        if "### SQL:" in text:
            sql = text.split("### SQL:")[-1]
        elif "SQL:" in text:
            sql = text.split("SQL:")[-1]
        else:
            sql = text
        sql = sql.replace("<|endoftext|>", "").strip()
        return sql, text


class ModelStore:
    """Lazy-load checkpoints on demand and cache them (they are large)."""
    def __init__(self):
        self._loaded: Dict[str, SQLGPTModel] = {}

    def list_models(self) -> List[Dict[str, object]]:
        return [{"label": m["label"], "loaded": m["label"] in self._loaded} for m in AVAILABLE_MODELS]

    def get(self, label: str) -> Optional[SQLGPTModel]:
        if label in self._loaded:
            return self._loaded[label]
        for m in AVAILABLE_MODELS:
            if m["label"] == label:
                model = SQLGPTModel(m["path"])
                self._loaded[label] = model
                return model
        return None


store = ModelStore()

app = FastAPI(title="SQLGPT Multi-Model Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    question: str
    db_schema: Optional[str] = None
    model: str = "SQLGPT-10M (instruction-tuned)"
    max_new_tokens: int = 60
    temperature: float = 0.0
    top_k: int = 50


class GenerateResponse(BaseModel):
    question: str
    db_schema: Optional[str]
    sql: str
    raw: str
    model: str
    latency_ms: float


@app.get("/models")
def list_models():
    return {"models": store.list_models(), "default": AVAILABLE_MODELS[0]["label"] if AVAILABLE_MODELS else None}


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "models": [m["label"] for m in AVAILABLE_MODELS]}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if not req.question or not req.question.strip():
        return GenerateResponse(
            question=req.question, db_schema=req.db_schema, sql="", raw="",
            model=req.model, latency_ms=0.0,
        )

    model = store.get(req.model)
    if model is None:
        return GenerateResponse(
            question=req.question, db_schema=req.db_schema, sql="", raw="",
            model=req.model, latency_ms=0.0,
        )

    start = time.perf_counter()
    sql, raw = model.generate(
        question=req.question.strip(),
        db_schema=req.db_schema.strip() if req.db_schema else None,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return GenerateResponse(
        question=req.question,
        db_schema=req.db_schema,
        sql=sql,
        raw=raw,
        model=req.model,
        latency_ms=round(latency_ms, 1),
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
