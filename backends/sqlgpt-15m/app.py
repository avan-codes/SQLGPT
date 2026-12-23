
import math
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
from huggingface_hub import hf_hub_download
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import uvicorn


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


class SQLGPTBackend:
    def __init__(self, model_name, hf_user="pranjalsaini", device="cpu"):
        self.model_name = model_name
        self.device = torch.device(device)
        self.repo_id = f"{hf_user}/{model_name}"

        cfg_path = hf_hub_download(repo_id=self.repo_id, filename="config.json")
        ckpt_path = hf_hub_download(repo_id=self.repo_id, filename="pytorch_model.bin")

        with open(cfg_path) as f:
            self.cfg = json.load(f)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("m", ckpt)

        self.model = GPT(self.cfg)
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

        self.tok = tiktoken.get_encoding("gpt2")
        self.eos = 50256

    @torch.no_grad()
    def generate(self, question, schema=None, max_new_tokens=60, temperature=0.7,
                 top_k=50, beam_size=1):
        if schema and schema.strip():
            prompt = f"### Instruction:\n{question}\nSchema: {schema}\n### SQL:\n"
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
            ntl = logits[:, -1, :] / temperature
            if top_k > 0:
                top_k = min(top_k, ntl.size(-1))
                vals, _ = torch.topk(ntl, top_k, dim=-1)
                ntl = ntl.masked_fill(ntl < vals[:, -1:], -float("inf"))
            probs = F.softmax(ntl, dim=-1)
            if beam_size <= 1:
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


MODEL_NAME = "SQLGPT-15M"
PORT = 8015
backend = SQLGPTBackend(MODEL_NAME)

app = FastAPI(title=f"SQLGPT {MODEL_NAME} Backend", version="1.0.0")


class GenerateRequest(BaseModel):
    question: str
    schema: Optional[str] = None
    max_new_tokens: int = 60
    temperature: float = 0.7
    top_k: int = 50


class GenerateResponse(BaseModel):
    question: str
    schema: Optional[str]
    sql: str
    raw: str
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "device": str(backend.device)}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    sql, raw = backend.generate(
        question=req.question,
        schema=req.schema,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
    )
    return GenerateResponse(
        question=req.question,
        schema=req.schema,
        sql=sql,
        raw=raw,
        model=MODEL_NAME,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
