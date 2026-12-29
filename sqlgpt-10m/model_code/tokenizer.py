\
\
\
\
\
\
\
\
   

from __future__ import annotations

import os
from typing import Dict, List, Optional, Union

import tiktoken


class SQLTokenizer:
\
\
\
\
\
\
\
\
       

    def __init__(
        self,
        tokenizer: Optional[tiktoken.Encoding] = None,
        is_bpe: bool = False,
        eos_id: int = 50256,
        pad_id: int = 50256,
        encoder_dir: Optional[str] = None,
    ) -> None:
        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif encoder_dir is not None:
            self.tokenizer = self._load_from_encoder_dir(encoder_dir)
        else:
            self.tokenizer = tiktoken.get_encoding("gpt2")
        self.is_bpe = is_bpe
        self.eos = eos_id
        self.pad = pad_id

                                                                          
                  
                                                                          
    @classmethod
    def from_tiktoken(
        cls,
        name: str = "gpt2",
        eos_id: int = 50256,
        pad_id: int = 50256,
    ) -> "SQLTokenizer":
                                                                 
        enc = tiktoken.get_encoding(name)
        return cls(tokenizer=enc, is_bpe=False, eos_id=eos_id, pad_id=pad_id)

    @classmethod
    def from_encoder_dir(
        cls,
        encoder_dir: str,
        eos_id: int = 50256,
        pad_id: int = 50256,
    ) -> "SQLTokenizer":
\
\
\
           
        return cls(encoder_dir=encoder_dir, eos_id=eos_id, pad_id=pad_id)

    @staticmethod
    def _load_from_encoder_dir(encoder_dir: str) -> tiktoken.Encoding:
        encoder_json = os.path.join(encoder_dir, "encoder.json")
        vocab_bpe = os.path.join(encoder_dir, "vocab.bpe")
        if not os.path.isfile(encoder_json):
            raise FileNotFoundError(f"encoder.json not found in {encoder_dir}")
        if not os.path.isfile(vocab_bpe):
            raise FileNotFoundError(f"vocab.bpe not found in {encoder_dir}")
        return tiktoken.get_encoding(
            "gpt2"
        )                                                                         

                                                                          
                     
                                                                          
    def encode(self, text: str, allowed_special: Optional[Union[set, str]] = None) -> List[int]:
\
\
\
\
           
        if allowed_special is None:
            allowed_special = {"<|endoftext|>"}
        if self.is_bpe:
            return self.tokenizer.encode(text).ids
        return self.tokenizer.encode(text, allowed_special=allowed_special)

    def decode(self, token_ids: List[int]) -> str:
                                                       
        return self.tokenizer.decode(token_ids)

                                                                          
                
                                                                          
    @property
    def vocab_size(self) -> int:
        return self.tokenizer.n_vocab

    def validate_against_config(self, config_vocab_size: int) -> None:
                                                                                 
        if self.vocab_size != config_vocab_size:
            raise ValueError(
                f"Tokenizer vocab size ({self.vocab_size}) does not match "
                f"model config vocab size ({config_vocab_size})."
            )

    def save_pretrained(self, save_dir: str) -> Dict[str, str]:
\
\
\
\
\
\
           
        os.makedirs(save_dir, exist_ok=True)
        config = {
            "tokenizer_class": "SQLTokenizer",
            "encoding_name": "gpt2",
            "is_bpe": self.is_bpe,
            "eos_id": self.eos,
            "pad_id": self.pad,
            "vocab_size": self.vocab_size,
        }
        import json

        config_path = os.path.join(save_dir, "tokenizer_config.json")
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return {"tokenizer_config.json": config_path}

    @classmethod
    def load_pretrained(cls, save_dir: str) -> "SQLTokenizer":
                                                                                  
        import json

        config_path = os.path.join(save_dir, "tokenizer_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls.from_tiktoken(
            name=config.get("encoding_name", "gpt2"),
            eos_id=config.get("eos_id", 50256),
            pad_id=config.get("pad_id", 50256),
        )
