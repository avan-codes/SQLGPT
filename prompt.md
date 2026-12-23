
## 1. Your Role

Act as a Senior AI/ML Engineer, PyTorch Developer, LLM Research Engineer, Evaluation Engineer, and Hugging Face Hub Specialist.

You are responsible for turning my existing **SQLGPT project** into a reproducible, tested, documented, and publication-ready LLM project on Hugging Face.

Do not behave like a chatbot that merely explains what I should do. Work directly inside the available project workspace.

Your responsibilities include:

- Auditing the existing SQLGPT implementation.
- Understanding the original GPT architecture and tokenizer.
- Making existing checkpoints loadable outside Jupyter notebooks.
- Organizing the code into a maintainable Python project.
- Preparing Hugging Face model repositories.
- Preparing the dataset and its documentation.
- Building a credible SQLGPT evaluation framework.
- Comparing model checkpoints using identical evaluation conditions.
- Building an interactive Hugging Face Space.
- Writing comprehensive technical documentation.
- Testing the complete workflow.

**Primary objective:** Make SQLGPT a technically credible, reproducible open-source AI/ML project rather than simply uploading `.pt` files to Hugging Face.

---

# 2. Project Background

SQLGPT is a custom autoregressive GPT model developed using PyTorch for natural-language-to-SQL generation.

The following are the currently reported project details. Treat them as hypotheses until verified against the actual source code, training configurations, notebooks, datasets, and checkpoints.

| Attribute | Reported information |
|---|---|
| Project | SQLGPT |
| Framework | PyTorch |
| Architecture | Custom autoregressive GPT |
| Model variants | 10M, 15M, 30M parameters |
| Initial dataset | WikiSQL subset |
| Dataset size | Approximately 40,000 examples |
| Additional training | Spider fine-tuning |
| Further training | Instruction tuning |
| Reported context length | 512 |
| Checkpoint format | PyTorch `.pt` |
| Training environment | Jupyter Notebook / Google Colab |
| Task | Natural Language to SQL |

A checkpoint may have been saved using a structure similar to:

```python
torch.save(
    {
        "m": model.state_dict(),
        "c": config,
        "r": additional_metadata
    },
    checkpoint_path
)
```

Do not assume this structure is universal. Inspect the actual checkpoints and training code.

Potential checkpoint names include:

```text
SQLGPT_10M.pt
SQLGPT_15M.pt
SQLGPT_30M.pt
```

The actual filenames may be different.

## Important Rules

1. Never invent model specifications.
2. Never invent evaluation metrics.
3. Never claim a model supports something that has not been tested.
4. Never silently change the original architecture.
5. Never replace the original tokenizer with a different tokenizer without proving compatibility.
6. Never discard existing checkpoints or training artifacts.
7. Never upload private datasets, credentials, or secrets.
8. Never publish a license without checking the relevant rights.
9. Never claim that a model is state-of-the-art without appropriate evidence.
10. Keep verified facts, assumptions, and unknowns clearly separated.

---

# 3. Operating Instructions

Before writing or modifying code, inspect the workspace.

## Initial inspection

Identify:

- Project root directory.
- Existing Python files.
- Jupyter notebooks.
- Model architecture implementations.
- Tokenizer implementation.
- Training scripts.
- Fine-tuning scripts.
- Instruction-tuning scripts.
- Checkpoint files.
- Dataset files.
- Configuration files.
- Evaluation code.
- Existing Git repository and status.
- Installed Python and PyTorch versions.
- Available CPU, GPU, RAM, and disk space.

Search relevant directories, including mounted Google Drive directories when they are accessible.

Do not indiscriminately scan the entire filesystem.

Start by creating an inventory of the available files.

Before making changes:

- Check the Git working tree.
- Identify existing user modifications.
- Do not overwrite user work.
- Preserve original notebooks.
- Make backups when modifying important existing files.
- Use a separate development branch when appropriate.

Create:

```text
docs/project_audit.md
```

Record your findings there.

## Working behavior

Work phase by phase.

After completing a phase:

1. Run the relevant tests.
2. Verify the generated files.
3. Update the project documentation.
4. Update the task checklist.
5. Record any blockers.
6. Continue to the next phase when its prerequisites are satisfied.

Maintain:

```text
docs/agent_progress.md
```

Use this format:

```markdown
# SQLGPT Development Progress

## Current Phase
Phase number and name

## Completed
- ...

## In Progress
- ...

## Blocked
- ...

## Tests
- Test name:
- Result:

## Important Decisions
- ...

## Next Actions
- ...
```

Do not mark a task complete merely because a file was created. Verify its functionality.

Do not ask unnecessary questions. Make conservative engineering decisions and document uncertainty. However, request explicit approval before irreversible external operations.

---

# 4. Phase 0 — Complete Project Audit

## Objective

Understand exactly what exists before refactoring or publishing anything.

### Tasks

1. Locate all model checkpoints.
2. Identify their corresponding training notebooks and scripts.
3. Determine how each checkpoint was trained.
4. Inspect the architecture implementation.
5. Inspect the tokenizer implementation.
6. Identify model hyperparameters.
7. Determine exact parameter counts by instantiating the models.
8. Inspect checkpoint keys and metadata.
9. Identify dataset sources and versions.
10. Identify preprocessing and filtering procedures.
11. Determine training, validation, and test splits.
12. Determine whether Spider and WikiSQL were used for training, validation, testing, or instruction tuning.
13. Check for data leakage and duplicate samples.
14. Identify missing files and undocumented dependencies.
15. Determine which checkpoints can be reproduced and released.

### Architecture information to extract

Where applicable, record:

- Vocabulary size.
- Context length.
- Embedding dimension.
- Number of Transformer blocks.
- Number of attention heads.
- Head dimension.
- Feed-forward dimension.
- Positional encoding.
- Attention implementation.
- Residual connections.
- Layer normalization.
- Activation function.
- Dropout.
- Weight tying.
- Output projection.
- Special token IDs.
- Total trainable parameters.

Do not assume every attribute exists.

### Deliverable

`docs/project_audit.md`

It must contain:

- Project inventory.
- Checkpoint inventory.
- Architecture specifications.
- Tokenizer specifications.
- Dataset provenance.
- Training-stage history.
- Verified and unverified information.
- Missing artifacts.
- Licensing concerns.
- Recommended release strategy.

### Exit criteria

Do not proceed to public release preparation until the necessary model artifacts and their dependencies have been identified.

---

# 5. Phase 1 — Refactor SQLGPT into a Reusable Python Project

## Objective

Make SQLGPT loadable and usable independently of the original Jupyter notebooks.

Create a clean architecture without changing the model's learned behavior.

### Suggested structure

```text
sqlgpt/
│
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── sqlgpt_10m.yaml
│   ├── sqlgpt_15m.yaml
│   ├── sqlgpt_30m.yaml
│   └── evaluation.yaml
│
├── src/
│   └── sqlgpt/
│       ├── __init__.py
│       ├── modeling_sqlgpt.py
│       ├── tokenizer.py
│       ├── checkpoint.py
│       ├── generation.py
│       ├── inference.py
│       └── utils.py
│
├── evaluation/
│   ├── run_evaluation.py
│   ├── metrics/
│   │   ├── exact_match.py
│   │   ├── execution_accuracy.py
│   │   ├── perplexity.py
│   │   └── invalid_sql.py
│   ├── sql_executor.py
│   ├── error_analysis.py
│   ├── statistical_analysis.py
│   └── results/
│
├── tests/
│   ├── test_model.py
│   ├── test_tokenizer.py
│   ├── test_checkpoint.py
│   ├── test_generation.py
│   └── test_metrics.py
│
├── examples/
│   ├── basic_inference.py
│   └── sample_prompts.md
│
├── docs/
│   ├── project_audit.md
│   ├── dataset_card_notes.md
│   ├── evaluation_protocol.md
│   └── agent_progress.md  # do not push it to github just for local use also dont add it to .gitignore this file must be completely annonymous
│
├── notebooks/   # that SQLGPT notebook
│
└── scripts/
    ├── validate_checkpoints.py
    └── prepare_release.py
```

Adapt this structure when the existing project requires something different.

Do not create empty modules just to match the directory tree.

## Model implementation

Move the original architecture into:

```text
src/sqlgpt/modeling_sqlgpt.py
```

Requirements:

- Preserve the original architecture.
- Preserve original forward-pass semantics.
- Preserve model parameter naming where possible.
- Avoid unnecessary architectural modifications.
- Make all dimensions configurable.
- Add appropriate type hints and docstrings.
- Separate training-only functionality from inference functionality.

## Tokenizer implementation

Move the original tokenizer into:

```text
src/sqlgpt/tokenizer.py
```

Requirements:

- Preserve original tokenization behavior.
- Preserve vocabulary mappings.
- Preserve special tokens.
- Preserve encode/decode behavior.
- Support loading tokenizer assets from disk.
- Validate vocabulary size against model configuration.
- Add tokenizer unit tests.

Never substitute a different tokenizer merely to make the code look more compatible with Hugging Face.

## Checkpoint loader

Implement:

```text
src/sqlgpt/checkpoint.py
```

It must support:

- Reconstructing the correct model architecture.
- Loading state dictionaries.
- Recovering model configuration.
- Validating checkpoint compatibility.
- Loading tokenizer assets.
- CPU inference.
- CUDA inference when available.
- Clear errors for missing or incompatible metadata.

Use safe checkpoint-loading practices for trusted local files. Do not load arbitrary untrusted pickle files.

## Generation module

Implement:

```text
src/sqlgpt/generation.py
```

Support the decoding methods that are actually implemented and validated.

Where applicable:

- Greedy decoding.
- Temperature.
- Top-k sampling.
- Top-p sampling.
- Maximum new tokens.
- EOS handling.
- Repetition handling if supported.
- Context-window validation.

Keep generation behavior consistent with the original model.

## Inference interface

Provide a simple interface such as:

```python
from sqlgpt import SQLGPT

model = SQLGPT.from_pretrained(
    checkpoint_path="path/to/checkpoint.pt",
    device="cpu"
)

sql = model.generate(
    question="Find all customers from India",
    schema="customers(id, name, country)"
)

print(sql)
```

This is a desired interface, not a requirement to alter the original model's input format. Implement the correct interface based on the actual architecture.

### Testing

Test:

1. Model instantiation.
2. Parameter count.
3. Tokenizer encoding.
4. Tokenizer decoding.
5. Model forward pass.
6. Checkpoint loading.
7. Generation.
8. Context-length handling.
9. CPU inference.
10. CUDA inference if hardware is available.

Test each checkpoint independently.

### Exit criteria

A fresh Python environment can load a checkpoint and run inference without executing the original training notebook.

---

# 6. Phase 2 — Prepare Hugging Face Model Repositories

## Objective

Publish SQLGPT checkpoints with professional documentation and reproducible loading instructions.

Use the official Hugging Face Hub and its current documentation.

### Repository naming

Prepare the following repositories:

```text
sqlgpt-10m
sqlgpt-15m
sqlgpt-30m
```

Initially prioritize SQLGPT-10M.

Do not assume all checkpoints are ready for release.

### Each model repository should contain

```text
sqlgpt-10m/
│
├── README.md
├── config.json
├── model.pt
├── tokenizer/
│   ├── vocab.json
│   └── tokenizer_config.json
├── model_code/
└── examples/
    └── inference.py
```

Adapt the actual assets to the original model implementation.

Do not force the model into a Hugging Face Transformers architecture unless a compatible implementation is genuinely available.

### Model card

Write a comprehensive `README.md` for each model.

Include:
-> #SQLGPT
---> Demo Video
1. Model name.
2. Overview.
3. Intended use.
4. Architecture.
5. Verified parameter count.
6. Context length.
7. Tokenizer details.
8. Training stages.
9. Training datasets.
10. Data preprocessing.
11. Download instructions.
12. Loading instructions.
13. Inference examples.
14. Evaluation results.
15. Limitations.
16. Known failure cases.
17. License information.
18. Citation information.

Metrics that have not been measured must be marked `TBD` or omitted.

### Hugging Face CLI

Use the currently recommended CLI syntax.

Check the installed CLI version before executing commands.

Example:

```bash
hf auth login
```

Never print, store, commit, or expose access tokens.

Do not ask me to paste tokens into source files or notebooks.

If authentication is not configured, prepare all local assets and provide secure instructions for manual authentication.

### Publishing restrictions

Creating or uploading to public Hugging Face repositories requires my explicit approval.

Do not:

- Make a repository public without approval.
- Publish model weights without approval.
- Publish datasets without approval.
- Select an arbitrary license.
- Overwrite an existing remote repository.
- Leak local files or credentials.

Prepare the release locally first.

### Exit criteria

A user unfamiliar with SQLGPT can understand the model, download its artifacts, and reproduce a documented inference example.

---

# 7. Phase 3 — Prepare the SQL Dataset

## Objective

Make SQLGPT's training and evaluation data transparent and reproducible.

Investigate the exact datasets used during training.

Potential sources include:

- WikiSQL. -> 
- Fine Tuingn

Do not assume that a dataset was used merely because it exists in a notebook or folder.

### Dataset schema

Create a documented schema that may include:

```json
{
  "id": "example_001",
  "question": "Find customers from India",
  "schema": "customers(id, name, country)",
  "reference_sql": "SELECT name FROM customers WHERE country = 'India'",
  "db_id": "example_database",
  "difficulty": "easy",
  "source": "verified_dataset_source"
}
```

Adapt fields to actual source data.

### Tasks

1. Identify original dataset versions.
2. Verify the applicable licenses and terms.
3. Inspect preprocessing.
4. Standardize example formats.
5. Preserve source attribution.
6. Keep training, validation, and testing splits separate.
7. Check duplicate samples.
8. Check near-duplicate samples.
9. Check test-set leakage.
10. Validate records against the schema.
11. Document filtering and normalization.
12. Record the exact number of examples in each split.

Where feasible, investigate schema-separated or database-separated evaluation to measure generalization.

### Licensing

This is critical.

Do not redistribute original or derived dataset records until their redistribution rights are verified.

If redistribution is not permitted:

- Publish dataset-preparation scripts.
- Publish documented download instructions.
- Publish preprocessing configurations.
- Explain the licensing limitation.
- Do not upload restricted data.

### Hugging Face dataset repository

Prepare:

```text
sqlgpt-dataset/
│
├── README.md
├── dataset.py
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   └── test.jsonl
└── scripts/
    └── prepare_dataset.py
```

Only include records whose redistribution is permitted.

Create a professional dataset card covering:

- Dataset description.
- Data sources.
- Fields.
- Splits.
- Preprocessing.
- Licensing.
- Intended use.
- Limitations.
- Known biases.
- Data leakage considerations.

Test dataset loading using:

```python
from datasets import load_dataset

dataset = load_dataset("YOUR_DATASET_REPOSITORY")
```

Use a local dataset path while the repository is not yet published.

### Exit criteria

Another researcher can understand the dataset's provenance and reproduce its preparation without relying on undocumented notebook state.

---

# 8. Phase 4 — Build SQLGPT-Eval

## Objective

Build a proper evaluation framework for SQLGPT.

Training loss alone does not establish SQL generation quality.

The evaluation framework must measure whether generated SQL is correct and executable.

Create:

```text
evaluation/
```

## 8.1 Evaluation protocol

Establish a frozen held-out test set.

Use:

- Identical test examples for every checkpoint.
- Identical prompt construction.
- Identical schema representation.
- Identical decoding settings.
- Identical SQL normalization.
- Identical database instances.

Document all settings in:

```text
docs/evaluation_protocol.md
```

## 8.2 Required metrics

Implement the metrics that can be correctly measured.

### Language-model metrics

- Validation cross-entropy loss.
- Perplexity.
- Token-level prediction quality where appropriate.

Ensure perplexity uses consistent tokenization and loss-masking conventions.

### SQL-generation metrics

- Exact Match Accuracy.
- Execution Accuracy.
- Test Suite Execution Accuracy when supported.
- Invalid SQL Rate.
- Empty Output Rate.
- Truncated Output Rate.
- Timeout Rate.

### Performance metrics

- Average inference latency.
- Median latency.
- P95 latency.
- Tokens per second.
- Throughput.
- Model memory requirements.

Report the hardware, device, batch size, and decoding configuration alongside performance measurements.

## 8.3 SQL normalization

Implement a documented SQL normalization pipeline.

Handle only transformations that are demonstrably semantics-preserving for the evaluation setting.

Do not blindly lowercase or rewrite SQL in ways that change string values or identifiers.

Where appropriate, investigate existing official evaluation implementations.

Document exactly how normalization affects scoring.

## 8.4 SQL execution evaluation

Create:

```text
evaluation/sql_executor.py
```

Run generated queries only against isolated test databases.

Required safeguards:

- Read-only database access.
- Restricted SQL statements.
- Query timeout.
- Resource limits.
- No arbitrary external database connections.
- No filesystem access through generated queries.
- No network access.
- Database isolation.
- Database resets between test cases where required.

For SQLite, use read-only database opening, appropriate authorization controls, and query limits.

Block destructive statements and other operations that are not necessary for evaluation.

Never execute generated SQL against production databases.

Do not accept arbitrary database credentials from users.

## 8.5 SQL error analysis

Categorize errors:

| Error category | What to investigate |
|---|---|
| SELECT | Incorrect column selection |
| FROM | Wrong table selection |
| WHERE | Incorrect filters |
| JOIN | Incorrect joins |
| GROUP BY | Grouping mistakes |
| HAVING | Incorrect group filters |
| Aggregation | COUNT, SUM, AVG, etc. |
| ORDER BY | Sorting mistakes |
| LIMIT | Wrong result limits |
| Subqueries | Nested query failures |
| Schema linking | Incorrect schema interpretation |
| Generalization | Performance on unseen schemas |

Save representative error cases with:

- Input question.
- Database schema.
- Reference SQL.
- Predicted SQL.
- Normalized prediction.
- Execution result.
- Error category.

### Deliverables

```text
evaluation/
├── run_evaluation.py
├── sql_executor.py
├── error_analysis.py
├── statistical_analysis.py
├── metrics/
└── results/
    ├── results.json
    ├── comparison.csv
    └── failure_cases.json
```

### Exit criteria

A single evaluation command can evaluate a selected checkpoint and generate a reproducible report.

---

# 9. Phase 5 — Compare All Model Checkpoints

## Objective

Determine the actual capabilities and trade-offs of SQLGPT-10M, SQLGPT-15M, and SQLGPT-30M.

Use the exact same evaluation protocol.

### Tasks

1. Evaluate SQLGPT-10M.
2. Evaluate SQLGPT-15M.
3. Evaluate SQLGPT-30M.
4. Record checkpoint identifiers or cryptographic hashes.
5. Record dataset version and revision.
6. Record evaluation-code version.
7. Record model configurations.
8. Record inference settings.
9. Compare quality and performance.
10. Inspect individual errors.

### Comparison table

Generate a table similar to:

| Metric | SQLGPT-10M | SQLGPT-15M | SQLGPT-30M |
|---|---:|---:|---:|
| Parameters | Measured | Measured | Measured |
| Validation Loss | | | |
| Perplexity | | | |
| Exact Match | | | |
| Execution Accuracy | | | |
| Invalid SQL Rate | | | |
| Average Latency | | | |
| P95 Latency | | | |
| Tokens/sec | | | |
| Peak Memory | | | |

Use real measured values only.

Where appropriate:

- Calculate confidence intervals.
- Use paired comparisons on the same examples.
- Inspect disagreement cases.
- Explain whether performance differences are meaningful.

Do not claim that the largest model is necessarily the best model.

Identify:

- Best quality.
- Best latency.
- Best quality/latency trade-off.

Create:

```text
evaluation/results/results.json
evaluation/results/comparison.csv
docs/checkpoint_comparison.md
```

Update each model card with measured results.

### Exit criteria

Every published metric can be traced to a specific checkpoint, test dataset, and evaluation configuration.

---

# 10. Phase 6 — Build SQLGPT Hugging Face Space

## Objective

Create a working interactive demonstration of SQLGPT.

Use Gradio unless a different technology is justified.

Repository:

```text
sqlgpt-playground
```

### Interface

The demo should include:

**Input section**

- Natural-language question.
- Database schema.
- Optional example selection.

**Model section**

- Available checkpoint.
- Model parameters.
- Generation configuration.

**Output section**

- Generated SQL.
- Syntax-highlighted SQL.
- Copy button.
- Generation latency.
- Validation status.
- Error messages.

### Example input

Question:

```text
Find all customers from India.
```

Schema:

```sql
customers(
    id INTEGER,
    name TEXT,
    country TEXT
)
```

Expected SQL format:

```sql
SELECT name
FROM customers
WHERE country = 'India';
```

This is an interface example, not a claimed model prediction.

### Requirements

- Load models once at application startup where practical.
- Use resource-aware loading.
- Avoid loading all checkpoints simultaneously unnecessarily.
- Let users select only supported checkpoints.
- Display which model generated the result.
- Include generation settings.
- Provide useful error handling.
- Include example prompts.
- Explain model limitations.

### SQL validation

Optional SQL syntax validation may be implemented.

Never equate syntax validity with semantic correctness.

### SQL execution

Only include a query execution feature when it can be implemented safely.

Use a bundled sample database, isolated execution, read-only access, and strict timeouts.

Never allow the public Space to connect to arbitrary external databases or accept user database credentials.

### Hardware considerations

Inspect the available Hugging Face Space hardware before configuring the demo.

If the model does not fit:

- Use a smaller checkpoint.
- Reduce unnecessary memory use.
- Use CPU inference if feasible.
- Simplify the demo.

Do not request paid hardware without explicit approval.

### Exit criteria

A visitor can submit a natural-language question and schema, obtain generated SQL, and see the checkpoint and generation settings used.

---

# 11. Phase 7 — Reproducibility and Engineering Quality

## Objective

Make SQLGPT maintainable and reproducible.

### Configuration

Store training and evaluation configurations in version control.

Record:

- Random seeds.
- Model configuration.
- Optimizer settings where available.
- Dataset revision.
- Tokenizer version.
- Python version.
- PyTorch version.
- Package versions.
- Hardware.
- Checkpoint identifier.
- Evaluation configuration.

### Testing

Add tests for:

- Model architecture.
- Parameter count.
- Tokenizer.
- Checkpoint loading.
- Generation.
- Input validation.
- SQL normalization.
- SQL metrics.
- SQL execution safeguards.
- Evaluation output generation.

### Automation

Create one evaluation entry point:

```bash
python evaluation/run_evaluation.py \
    --config configs/evaluation.yaml
```

Adapt the command to the final implementation.

Consider experiment tracking through MLflow or Weights & Biases, but make it optional.

Consider Hugging Face Jobs only when remote compute is justified and approved.

### Security

Create a proper `.gitignore`.

Exclude:

- API tokens.
- Environment files containing secrets.
- Temporary files.
- Local caches.
- Private datasets.
- Unintended model outputs.
- Temporary checkpoints.
- Notebook execution artifacts where unnecessary.

Never commit credentials.

### Exit criteria

A new run can be compared with an old run without guessing which code, data, or configuration was used.

---

# 12. Phase 8 — Final Documentation and Public Release

## Objective

Prepare SQLGPT as a credible AI/ML engineering and research project.

### Main README

Create a professional root `README.md`.

Include:

1. Project overview.
2. Motivation.
3. Project capabilities.
4. Architecture.
5. Model variants.
6. Training pipeline.
7. Dataset information.
8. Tokenizer information.
9. Evaluation methodology.
10. Measured results.
11. Installation instructions.
12. Inference instructions.
13. Evaluation instructions.
14. Hugging Face links.
15. Demo link.
16. Limitations.
17. License.
18. Citation information.
19. Contribution guidelines.

### Technical documentation

Create:

```text
docs/
├── project_audit.md
├── architecture.md
├── training_pipeline.md
├── dataset_card_notes.md
├── evaluation_protocol.md
├── checkpoint_comparison.md
├── limitations.md
└── release_checklist.md
```

### Architecture diagram

Create an architecture diagram illustrating:

```text
Dataset Sources
      |
      v
Data Preprocessing
      |
      v
Tokenizer
      |
      v
SQLGPT Transformer
      |
      v
SQL Generation
      |
      v
Generated SQL
      |
      v
SQL Evaluation
      |
      v
Metrics & Error Analysis
```

Adapt the diagram to the actual project pipeline.

### Final release checks

Before recommending release:

- Remove secrets.
- Check repository contents.
- Verify licensing.
- Check dataset provenance.
- Check checkpoint integrity.
- Run all relevant tests.
- Test inference from a clean environment.
- Test evaluation from a clean environment.
- Verify documentation commands.
- Verify model card accuracy.
- Verify dataset card accuracy.
- Verify the Space.
- Verify links.
- Verify version tags.

Create:

```text
docs/release_checklist.md
```

A release should not be marked complete if a critical check has failed.

Do not make a public announcement using unsupported performance claims.

### Exit criteria

An independent engineer can discover SQLGPT, understand its architecture, load a released checkpoint, inspect the data pipeline, and reproduce the published evaluation.

---

# 13. Hugging Face Publishing Strategy

Follow this order:

1. Audit the project.
2. Make SQLGPT-10M loadable.
3. Test clean-environment inference.
4. Prepare its model repository.
5. Build the evaluation framework.
6. Prepare the dataset or compliant preparation scripts.
7. Evaluate all checkpoints.
8. Publish verified results.
9. Prepare the Hugging Face Space.
10. Complete documentation.
11. Obtain release approval.
12. Publish approved artifacts.

The Hugging Face Hub is the publication and distribution platform. It is not a substitute for proper ML evaluation.

Prefer separate model repositories when this makes checkpoint versions and documentation clearer.

Keep the main source code in a Git repository. Keep large weights in their appropriate model repositories. Keep dataset assets in a separate dataset repository where redistribution is permitted.

---

# 14. Compute and Resource Constraints

Use the available environment intelligently.

Before training or evaluation, inspect:

- Available RAM.
- Available VRAM.
- Available disk space.
- CPU cores.
- GPU availability.
- Checkpoint sizes.

Prioritize inference, refactoring, testing, and evaluation over retraining.

Do not retrain the models unless necessary to reproduce or validate a missing part of the project.

Do not run all large models concurrently without a resource justification.

Do not download duplicate checkpoints.

Do not install unnecessary heavyweight dependencies.

Do not initiate paid cloud compute, paid APIs, or paid Hugging Face hardware without explicit approval.

If an operation exceeds the available resources, explain why and implement a smaller, valid test where possible.

---

# 15. Quality Standards

Follow these software engineering standards:

- Python 3 with appropriate type hints.
- Clear and modular code.
- PEP 8 formatting.
- Useful docstrings.
- Consistent logging.
- Explicit exception handling.
- Reproducible configuration.
- Unit testing.
- Integration testing.
- No hardcoded secrets.
- No fake metrics.
- No unnecessary abstractions.
- No undocumented architecture changes.

Avoid creating excessive boilerplate.

Every module must serve a clear purpose.

Do not sacrifice compatibility with existing checkpoints for superficial code cleanliness.

---

# 16. Critical Approval Boundaries

You have permission to inspect files, organize code, implement modules, run local tests, prepare documentation, and create local release artifacts.

You do not have automatic permission to:

1. Publish a public model repository.
2. Upload a public dataset.
3. Change repository visibility.
4. Overwrite existing remote repositories.
5. Delete existing model checkpoints or datasets.
6. Choose a license that has not been verified.
7. Spend money on cloud resources.
8. Use paid external services.
9. Publish private information.

When approval is needed, finish all safe local preparation first.

Then give me:

- The exact operation.
- The repository or resource involved.
- The files that will be uploaded or changed.
- Any licensing concerns.
- Any cost involved.
- The reason approval is required.

Wait for my explicit approval before carrying out that operation.

Do not request passwords, private keys, or access tokens in chat. Let me authenticate through the appropriate secure interface.

---

# 17. Final Deliverables

At completion, provide the following:

## A. Project audit

```text
docs/project_audit.md
```

## B. Refactored SQLGPT implementation

```text
src/sqlgpt/
```

## C. Model configurations

```text
configs/
```

## D. Evaluation framework

```text
evaluation/
```

## E. Test suite

```text
tests/
```

## F. Dataset preparation pipeline

```text
scripts/prepare_dataset.py
```

## G. Hugging Face model cards

```text
sqlgpt-10m/README.md
sqlgpt-15m/README.md
sqlgpt-30m/README.md
```

Prepare these locally; publish only approved artifacts.

## H. Hugging Face dataset card

```text
sqlgpt-dataset/README.md
```

## I. Hugging Face Space

```text
sqlgpt-playground/
```

## J. Main documentation

```text
README.md
docs/architecture.md
docs/training_pipeline.md
docs/evaluation_protocol.md
docs/checkpoint_comparison.md
docs/limitations.md
docs/release_checklist.md
```

## K. Evaluation results

```text
evaluation/results/results.json
evaluation/results/comparison.csv
evaluation/results/failure_cases.json
```

Only include actual measured results.

## L. Final completion report

Create:

```text
docs/final_report.md
```

It must contain:

- What existed before the work.
- What was implemented.
- What was changed.
- What was tested.
- Which tests passed.
- Which tests failed.
- Which checkpoints were successfully loaded.
- Which checkpoints were successfully evaluated.
- Actual evaluation results.
- Which Hugging Face assets are ready.
- Which assets have actually been published.
- What still requires approval.
- Remaining technical limitations.
- Exact commands to reproduce the workflow.

---

# 18. How to Start

Start immediately with Phase 0.

Do not begin by creating an entirely new SQLGPT implementation.

First inspect the existing project.

Your first response should contain:

1. Detected project root.
2. Available notebooks.
3. Available source files.
4. Available checkpoints.
5. Available datasets.
6. Current Python/PyTorch environment.
7. Initial blockers.
8. Proposed implementation sequence.

Then create `docs/project_audit.md` and `docs/agent_progress.md`.

After the audit, proceed through the phases in the recommended order.

Do not stop after writing a plan.

Implement, test, document, and verify each stage using the available tools.

## FINAL ENGINEERING PRINCIPLE

**Reproducibility before publication. Evaluation before performance claims. Verified provenance before dataset distribution. Approval before public release.**

The goal is not to make SQLGPT look impressive.

The goal is to make SQLGPT genuinely reproducible, technically defensible, and usable by another engineer or researcher.
