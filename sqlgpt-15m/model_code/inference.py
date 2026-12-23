"""High-level inference interface for SQLGPT.

Provides the ``SQLGPT`` class with a ``from_pretrained`` constructor and a
``generate`` convenience method that wraps prompt construction, generation, and
SQL extraction — matching the original notebook's behavior.
"""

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
    """Extract the SQL portion from generated text.

    Mirrors ``extract_sql_query`` from the notebook: splits on ``"### SQL:"``
    or ``"SQL:"`` if present, otherwise returns the full text, and strips the
    ``<|endoftext|>`` token.
    """
    eos_token = "<|endoftext|>"
    if "### SQL:" in generated_text:
        sql_part = generated_text.split("### SQL:")[-1]
    elif "SQL:" in generated_text:
        sql_part = generated_text.split("SQL:")[-1]
    else:
        sql_part = generated_text
    return sql_part.replace(eos_token, "").strip()


class SQLGPT:
    """Convenience wrapper around a loaded SQLGPT model and tokenizer.

    Example::
        from sqlgpt import SQLGPT
        model = SQLGPT.from_pretrained(
            checkpoint_path="path/to/SQLGPT_10M.pt",
            device="cpu",
        )
        result = model.generate(
            question="Find all customers from India",
            schema="customers(id, name, country)",
        )
        print(result.extracted_sql)
    """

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
        """Load a model and tokenizer from a local checkpoint.

        Args:
            checkpoint_path: Path to the ``.pt`` checkpoint file.
            device: ``"cpu"`` or ``"cuda"``.
            config: Optional model config (recovered from checkpoint if absent
                and the checkpoint carries one).
            tokenizer_assets_dir: Optional directory with saved tokenizer
                assets. Falls back to tiktoken GPT-2.
            strict: Whether to strictly match state_dict keys.

        Returns:
            An initialized :class:`SQLGPT` ready for inference.
        """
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
        """Generate SQL for a natural-language question.

        Args:
            question: Natural-language question.
            schema: Optional database schema string.
            use_instruction_format: If True, use the instruction-tuning prompt
                format (``### Instruction:\\n...\\n### SQL:\\n``). Otherwise use
                the base format (``Question: ...\\nSQL:``).
            config: Generation settings.

        Returns:
            An :class:`InferenceResult` with raw text and extracted SQL.
        """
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
        """Run a forward pass; mainly for testing/inspection."""
        return self.model(input_ids)

    @property
    def num_params(self) -> int:
        return self.model.get_num_params(non_embedding=True)
