\
\
\
\
   

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict

import torch


def set_seed(seed: int = 42) -> None:
                                                                                  
    random.seed(seed)
    try:
        import numpy as np                

        np.random.seed(seed)
    except Exception:                                     
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
                                                                              
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str, indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)


def count_parameters(model: torch.nn.Module, non_embedding: bool = True) -> int:
                                                 
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total


def format_num_params(n: int) -> str:
    for unit in ["", "K", "M", "B"]:
        if abs(n) < 1000.0:
            return f"{n:,.0f}{unit}".rstrip(",")
        n /= 1000.0
    return f"{n:,.0f}T"
