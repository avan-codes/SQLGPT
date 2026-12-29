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
   

import os
import sys

                                                                  
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from sqlgpt import SQLGPT              


def main():
    ckpt = os.environ.get("SQLGPT_CKPT")
    if not ckpt:
                                                           
        candidates = [
            os.path.join("..", "..", "10M_inst.pt"),
            os.path.join("..", "..", "SQLGPT_10M.pt"),
        ]
        ckpt = next((c for c in candidates if os.path.exists(c)), None)
    if not ckpt:
        print("No checkpoint found. Set SQLGPT_CKPT env var.")
        return

    model = SQLGPT.from_pretrained(checkpoint_path=ckpt, device="cpu")

    question = "Find all customers from India"
    schema = "customers(id, name, country)"

    result = model.generate(question=question, schema=schema)

    print("Question:", result.question)
    print("Schema:  ", result.schema)
    print("Generated text:", result.generated_text)
    print("Extracted SQL:", result.extracted_sql)


if __name__ == "__main__":
    main()
