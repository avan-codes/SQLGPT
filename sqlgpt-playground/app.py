"""SQLGPT Gradio demo for Hugging Face Spaces.

CPU-only, loads a single checkpoint at startup. Does NOT accept user database
credentials and does NOT connect to arbitrary external databases.
"""

import os
import sys
import time

import gradio as gr

# Make the local sqlgpt package importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from sqlgpt import SQLGPT  # noqa: E402
from sqlgpt.inference import extract_sql  # noqa: E402


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
DEFAULT_CKPT = os.environ.get(
    "SQLGPT_CKPT",
    os.path.join("..", "..", "10M_inst.pt"),
)
DEVICE = os.environ.get("SQLGPT_DEVICE", "cpu")
AVAILABLE_CKPTS = [
    ("SQLGPT-10M (instruction-tuned)", os.path.join("..", "..", "10M_inst.pt")),
    ("SQLGPT-15M (instruction-tuned)", os.path.join("..", "..", "15M_inst.pt")),
    ("SQLGPT-30M (instruction-tuned)", os.path.join("..", "..", "30M_inst.pt")),
]
# Keep only checkpoints that actually exist.
AVAILABLE_CKPTS = [(name, p) for name, p in AVAILABLE_CKPTS if os.path.exists(p)]


# --------------------------------------------------------------------------- #
# Model loading (once at startup)
# --------------------------------------------------------------------------- #
class ModelStore:
    def __init__(self):
        self.model = None
        self.current_ckpt = None

    def load(self, ckpt_path: str):
        if self.model is not None and self.current_ckpt == ckpt_path:
            return self.model
        model = SQLGPT.from_pretrained(checkpoint_path=ckpt_path, device=DEVICE)
        self.model = model
        self.current_ckpt = ckpt_path
        return model


store = ModelStore()


EXAMPLES = [
    ["Find all customers from India", "customers(id, name, country)"],
    ["List the names of employees in the sales department", "employees(id, name, department)"],
    ["Show products with price greater than 100", "products(id, name, price)"],
    ["Count orders per customer", "orders(id, customer_id, total)"],
    ["Find the average salary by department", "employees(id, name, salary, department)"],
]


def generate_sql(question: str, schema: str, model_label: str):
    if not question or not question.strip():
        return "", "Please enter a question.", "", 0.0, ""

    # Resolve checkpoint path from label.
    ckpt_path = None
    for label, path in AVAILABLE_CKPTS:
        if label == model_label:
            ckpt_path = path
            break
    if ckpt_path is None:
        return "", "Selected model not available.", "", 0.0, ""

    try:
        model = store.load(ckpt_path)
    except Exception as e:
        return "", f"Failed to load model: {e}", "", 0.0, ""

    start = time.perf_counter()
    try:
        result = model.generate(question=question.strip(), schema=schema.strip() if schema else None)
        latency_ms = (time.perf_counter() - start) * 1000.0
    except Exception as e:
        return "", f"Generation failed: {e}", "", 0.0, model_label

    sql = result.extracted_sql or ""
    status = "Valid SQL keyword" if sql.upper().startswith(("SELECT", "WITH")) else "Check syntax"
    return (
        sql,
        status,
        result.generated_text,
        round(latency_ms, 1),
        model_label,
    )


def copy_to_clipboard(sql: str):
    return sql


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #
with gr.Blocks(title="SQLGPT Playground") as demo:
    gr.Markdown("# SQLGPT Playground")
    gr.Markdown(
        "Generate SQL from a natural-language question and a database schema. "
        "CPU-only demo; only the 10M checkpoint is guaranteed to fit in low-RAM "
        "environments. **Syntax validity is not semantic correctness.**"
    )

    with gr.Row():
        with gr.Column():
            question = gr.Textbox(
                label="Natural-language question",
                placeholder="e.g. Find all customers from India",
                lines=2,
            )
            schema = gr.Textbox(
                label="Database schema (optional)",
                placeholder="e.g. customers(id, name, country)",
                lines=2,
            )
            model_choice = gr.Dropdown(
                choices=[name for name, _ in AVAILABLE_CKPTS]
                or ["No checkpoints found"],
                value=AVAILABLE_CKPTS[0][0] if AVAILABLE_CKPTS else None,
                label="Checkpoint",
            )
            submit = gr.Button("Generate SQL", variant="primary")
        with gr.Column():
            sql_out = gr.Code(
                label="Generated SQL",
                language="sql",
            )
            copy_btn = gr.Button("Copy SQL")
            latency_out = gr.Textbox(label="Latency (ms)", interactive=False)
            model_out = gr.Textbox(label="Model used", interactive=False)
            status_out = gr.Textbox(label="Status", interactive=False)
            raw_out = gr.Textbox(label="Raw model output", lines=4, interactive=False)

    gr.Markdown("### Example prompts")
    gr.Examples(
        examples=EXAMPLES,
        inputs=[question, schema],
    )

    gr.Markdown(
        "### Limitations\n"
        "- Small model (10M parameters); SQL may be invalid or incorrect.\n"
        "- No SQL execution against user databases.\n"
        "- No user-supplied database credentials accepted.\n"
        "- Context length limited to 512 tokens."
    )

    submit.click(
        generate_sql,
        inputs=[question, schema, model_choice],
        outputs=[sql_out, status_out, raw_out, latency_out, model_out],
    )
    copy_btn.click(copy_to_clipboard, inputs=[sql_out], outputs=[sql_out])


if __name__ == "__main__":
    demo.launch()
