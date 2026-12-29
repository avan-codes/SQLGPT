\
\
\
\
\
   

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from .checkpoint import CheckpointInfo, load_checkpoint, load_tokenizer_for_checkpoint
from .generation import GenerationConfig, GenerationOutput, generate
from .modeling_sqlgpt import GPT, GPTConfig
from .tokenizer import SQLTokenizer


@dataclass
class InferenceResult:
    question: str
    schema: str
    generated_text: str
    extracted_sql: str
    generation: GenerationOutput


def extract_sql(generated_text: str) -> str:
\
\
\
\
\
       
    eos_token = "<|endoftext|>"
    if "### SQL:" in generated_text:
        sql_part = generated_text.split("### SQL:")[-1]
    elif "SQL:" in generated_text:
        sql_part = generated_text.split("SQL:")[-1]
    else:
        sql_part = generated_text
    return sql_part.replace(eos_token, "").strip()


class SQLGPT:
\
\
\
\
\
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
        model: GPT,
        tokenizer: SQLTokenizer,
        config: GPTConfig,
        device: str = "cpu",
        checkpoint_info: Optional[CheckpointInfo] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = device
        self.checkpoint_info = checkpoint_info

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        device: str = "cpu",
        config: Optional[GPTConfig] = None,
        tokenizer_assets_dir: Optional[str] = None,
        strict: bool = True,
    ) -> "SQLGPT":
\
\
\
\
\
\
\
\
\
\
\
\
\
           
        model, info = load_checkpoint(
            checkpoint_path,
            device=device,
            config=config,
            strict=strict,
        )
        tokenizer = load_tokenizer_for_checkpoint(tokenizer_assets_dir)
        tokenizer.validate_against_config(model.config.vocab_size)

        return cls(
            model=model,
            tokenizer=tokenizer,
            config=model.config,
            device=device,
            checkpoint_info=info,
        )

    def generate(
        self,
        question: str,
        schema: Optional[str] = None,
        use_instruction_format: bool = True,
        config: Optional[GenerationConfig] = None,
    ) -> InferenceResult:
\
\
\
\
\
\
\
\
\
\
\
\
           
        if use_instruction_format:
            prompt = f"### Instruction:\n{question}\n### SQL:\n"
            if schema:
                prompt = f"### Instruction:\n{question}\nSchema: {schema}\n### SQL:\n"
        else:
            prompt = f"Question: {question}\nSQL:"
            if schema:
                prompt = f"Question: {question}\nSchema: {schema}\nSQL:"

        generation = generate(
            self.model,
            self.tokenizer,
            prompt,
            config=config,
            device=self.device,
        )
        extracted = extract_sql(generation.text)

        return InferenceResult(
            question=question,
            schema=schema or "",
            generated_text=generation.text,
            extracted_sql=extracted,
            generation=generation,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                                                                
        return self.model(input_ids)

    @property
    def num_params(self) -> int:
        return self.model.get_num_params(non_embedding=True)
