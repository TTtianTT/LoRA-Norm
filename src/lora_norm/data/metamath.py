from __future__ import annotations

from typing import Any

from lora_norm.data.base import TaskPlugin, first_present, load_local_dataset, make_single_turn_example


class MetaMathQATask(TaskPlugin):
    name = "math"
    dataset_id = "meta-math/MetaMathQA"

    def load(self, split: str, dataset_path: str | None = None):
        if dataset_path:
            return load_local_dataset(
                dataset_path,
                task_name="MetaMathQA",
                expected_fields_hint="(query,response)",
            )

        from datasets import load_dataset

        return load_dataset(self.dataset_id, split=split)

    def format_example(self, example: dict[str, Any]):
        instruction = first_present(
            example,
            ["query", "original_question", "question", "instruction", "prompt"],
        )
        response = first_present(example, ["response", "answer", "output", "solution"])
        if instruction is None or response is None:
            raise ValueError(
                f"MetaMathQA example missing required fields. Keys: {sorted(example.keys())}. "
                "Expected something like (query,response)."
            )
        return make_single_turn_example(user_content=instruction, assistant_content=response)
