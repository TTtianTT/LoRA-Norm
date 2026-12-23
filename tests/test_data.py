from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fake_tokenizers import BoundaryMergingChatTokenizer, DummyChatTokenizer, MissingTemplateTokenizer
from lora_norm.data.base import make_single_turn_example, split_chat_messages_for_sft
from lora_norm.data.chat_sft import (
    CompletionOnlyDataCollator,
    decode_supervised_labels,
    ensure_chat_template,
    format_sft_debug_sample,
    preprocess_chat_example,
)
from lora_norm.data.magicoder import MagicoderTask
from lora_norm.data.metamath import MetaMathQATask
from lora_norm.data.registry import get_task_plugin
from lora_norm.data.tulu_if import TuluInstructionFollowingTask


class MetaMathTaskTests(unittest.TestCase):
    def test_metamath_field_mapping_stays_semantic(self):
        task = MetaMathQATask()
        example = task.format_example(
            {
                "query": "What is 2 + 3?",
                "response": "We add 2 and 3 to get 5.",
            }
        )

        self.assertEqual(example["prompt"][0]["role"], "user")
        self.assertEqual(example["prompt"][0]["content"], "What is 2 + 3?")
        self.assertEqual(example["completion"][0]["role"], "assistant")
        self.assertEqual(example["completion"][0]["content"], "We add 2 and 3 to get 5.")

        flattened = str(example)
        self.assertNotIn("Below is an instruction", flattened)
        self.assertNotIn("### Instruction:", flattened)
        self.assertNotIn("### Response:", flattened)
        self.assertNotIn("Let's think step by step.", flattened)

    def test_metamath_can_load_local_json_file(self):
        try:
            import datasets  # noqa: F401
        except Exception as exc:
            self.skipTest(f"datasets unavailable: {exc}")

        payload = [
            {
                "query": "What is 2 + 3?",
                "response": "We add 2 and 3 to get 5.",
                "original_question": "What is 2 + 3?",
                "type": "MATH_AnsAug",
            }
        ]

        with TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "metamath.json"
            dataset_path.write_text(json.dumps(payload), encoding="utf-8")

            task = MetaMathQATask()
            dataset = task.load("train", dataset_path=str(dataset_path))

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["query"], payload[0]["query"])
            self.assertEqual(dataset[0]["response"], payload[0]["response"])


class MagicoderTaskTests(unittest.TestCase):
    def test_magicoder_field_mapping_stays_semantic(self):
        task = MagicoderTask()
        example = task.format_example(
            {
                "instruction": "Write a Python function that returns 42.",
                "response": "def answer():\n    return 42",
            }
        )

        self.assertEqual(example["prompt"][0]["role"], "user")
        self.assertEqual(example["prompt"][0]["content"], "Write a Python function that returns 42.")
        self.assertEqual(example["completion"][0]["role"], "assistant")
        self.assertEqual(example["completion"][0]["content"], "def answer():\n    return 42")

        flattened = str(example)
        self.assertNotIn("### Instruction:", flattened)
        self.assertNotIn("### Response:", flattened)
        self.assertNotIn("Below is an instruction", flattened)

    def test_magicoder_repo_native_chat_format_round_trips(self):
        task = MagicoderTask()
        example = task.format_example(
            {
                "prompt": [{"role": "user", "content": "Implement fibonacci(n)."}],
                "completion": [{"role": "assistant", "content": "def fibonacci(n):\n    ..."}],
            }
        )

        self.assertEqual(example["prompt"][0]["content"], "Implement fibonacci(n).")
        self.assertEqual(example["completion"][0]["content"], "def fibonacci(n):\n    ...")

    def test_magicoder_can_load_local_json_file(self):
        try:
            import datasets  # noqa: F401
        except Exception as exc:
            self.skipTest(f"datasets unavailable: {exc}")

        payload = [
            {
                "instruction": "Return the larger integer.",
                "response": "def larger(a, b):\n    return a if a > b else b",
            }
        ]

        with TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "magicoder.json"
            dataset_path.write_text(json.dumps(payload), encoding="utf-8")

            task = MagicoderTask()
            dataset = task.load("train", dataset_path=str(dataset_path))

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["instruction"], payload[0]["instruction"])
            self.assertEqual(dataset[0]["response"], payload[0]["response"])


class InstructionFollowingTaskTests(unittest.TestCase):
    def test_instruction_following_tulu_messages_are_split_semantically(self):
        task = TuluInstructionFollowingTask()
        example = task.format_example(
            {
                "id": "personas_IF_demo",
                "prompt": "Name two rivers in Europe.",
                "messages": [
                    {"role": "user", "content": "Name two rivers in Europe."},
                    {"role": "assistant", "content": "* Danube\n* Rhine"},
                ],
                "constraints": ["format:number of bullet lists"],
            }
        )

        self.assertEqual(example["prompt"], [{"role": "user", "content": "Name two rivers in Europe."}])
        self.assertEqual(example["completion"], [{"role": "assistant", "content": "* Danube\n* Rhine"}])

    def test_instruction_following_repo_native_prompt_completion_format(self):
        task = TuluInstructionFollowingTask()
        example = task.format_example(
            {
                "prompt": [{"role": "user", "content": "Write one sentence about bees."}],
                "completion": [{"role": "assistant", "content": "Bees are vital pollinators."}],
            }
        )

        self.assertEqual(example["prompt"][0]["role"], "user")
        self.assertEqual(example["completion"][0]["role"], "assistant")
        self.assertEqual(example["completion"][0]["content"], "Bees are vital pollinators.")

    def test_instruction_following_can_load_local_json_file(self):
        try:
            import datasets  # noqa: F401
        except Exception as exc:
            self.skipTest(f"datasets unavailable: {exc}")

        payload = [
            {
                "prompt": "List two planets.",
                "response": "Earth and Mars.",
            }
        ]

        with TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "if.json"
            dataset_path.write_text(json.dumps(payload), encoding="utf-8")

            task = TuluInstructionFollowingTask()
            dataset = task.load("train", dataset_path=str(dataset_path))

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["prompt"], payload[0]["prompt"])
            self.assertEqual(dataset[0]["response"], payload[0]["response"])

    def test_instruction_following_can_load_local_parquet_file(self):
        try:
            from datasets import Dataset
        except Exception as exc:
            self.skipTest(f"datasets unavailable: {exc}")

        payload = [
            {
                "id": "personas_IF_demo",
                "prompt": "Name two planets.",
                "messages": [
                    {"role": "user", "content": "Name two planets."},
                    {"role": "assistant", "content": "Earth and Mars."},
                ],
            }
        ]

        with TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "if.parquet"
            Dataset.from_list(payload).to_parquet(str(dataset_path))

            task = TuluInstructionFollowingTask()
            dataset = task.load("train", dataset_path=str(dataset_path))

            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["prompt"], payload[0]["prompt"])
            self.assertEqual(dataset[0]["messages"][1]["content"], "Earth and Mars.")


class ChatPreprocessingTests(unittest.TestCase):
    def test_missing_chat_template_raises_clear_error(self):
        with self.assertRaisesRegex(RuntimeError, "chat_template"):
            ensure_chat_template(MissingTemplateTokenizer(), "dummy-model")

    def test_response_only_labels_mask_prompt_region(self):
        tokenizer = DummyChatTokenizer()
        example = make_single_turn_example(
            user_content="What is 2 + 3?",
            assistant_content="We add 2 and 3 to get 5.",
        )

        sample = preprocess_chat_example(tokenizer=tokenizer, example=example, max_seq_len=4096)

        self.assertGreater(sample["prompt_length"], 0)
        self.assertTrue(all(label == -100 for label in sample["labels"][: sample["prompt_length"]]))
        self.assertTrue(any(label != -100 for label in sample["labels"][sample["prompt_length"] :]))

        full_input = tokenizer.decode(sample["input_ids"], skip_special_tokens=False)
        supervised_text = decode_supervised_labels(tokenizer, sample["labels"])

        self.assertIn("<|user|>", full_input)
        self.assertIn("<|assistant|>", full_input)
        self.assertIn("What is 2 + 3?", full_input)
        self.assertIn("We add 2 and 3 to get 5.", full_input)

        self.assertNotIn("What is 2 + 3?", supervised_text)
        self.assertIn("We add 2 and 3 to get 5.", supervised_text)

        debug_text = format_sft_debug_sample(tokenizer, sample)
        self.assertIn("===== SFT SAMPLE =====", debug_text)
        self.assertIn("Supervised labels:", debug_text)

    def test_response_boundary_token_merge_is_masked_safely(self):
        tokenizer = BoundaryMergingChatTokenizer()
        example = make_single_turn_example(
            user_content="Write a function.",
            assistant_content="\n    def solve():\n        pass",
        )

        sample = preprocess_chat_example(tokenizer=tokenizer, example=example, max_seq_len=4096)

        merged_index = sample["input_ids"].index(tokenizer.merged_newlines_token_id)
        self.assertEqual(sample["labels"][merged_index], -100)
        self.assertLess(merged_index, sample["prompt_length"])

        full_input = tokenizer.decode(sample["input_ids"], skip_special_tokens=False)
        supervised_text = decode_supervised_labels(tokenizer, sample["labels"])
        self.assertIn("<|assistant|>\n\n    def solve():", full_input)
        self.assertNotIn("<|assistant|>", supervised_text)
        self.assertIn("    def solve():", supervised_text)

    def test_truncation_can_drop_all_supervised_tokens(self):
        tokenizer = DummyChatTokenizer()
        example = make_single_turn_example(
            user_content="x" * 200,
            assistant_content="answer",
        )

        sample = preprocess_chat_example(tokenizer=tokenizer, example=example, max_seq_len=20)

        self.assertEqual(sample["supervised_token_count"], 0)
        self.assertTrue(all(label == -100 for label in sample["labels"]))

    def test_qwen_non_thinking_marker_is_part_of_masked_prompt(self):
        tokenizer = DummyChatTokenizer()
        example = make_single_turn_example(
            user_content="What is 2 + 3?",
            assistant_content="5",
        )

        sample = preprocess_chat_example(
            tokenizer=tokenizer,
            example=example,
            max_seq_len=4096,
            chat_template_mode="non_thinking",
        )
        prompt_text = tokenizer.decode(
            sample["input_ids"][: sample["prompt_length"]],
            skip_special_tokens=False,
        )
        supervised_text = decode_supervised_labels(tokenizer, sample["labels"])

        self.assertIn("<think>\n\n</think>", prompt_text)
        self.assertNotIn("<think>", supervised_text)
        self.assertIn("5", supervised_text)

    def test_split_chat_messages_requires_final_assistant_turn(self):
        with self.assertRaisesRegex(ValueError, "end with an assistant message"):
            split_chat_messages_for_sft(
                [
                    {"role": "user", "content": "Say hello."},
                    {"role": "user", "content": "Actually say hi."},
                ]
            )


class CollatorTests(unittest.TestCase):
    def test_labels_are_padded_with_ignore_index(self):
        class PaddingTokenizer:
            def pad(self, features, padding=True, pad_to_multiple_of=None, return_tensors="pt"):
                import torch

                length = max(len(feature["input_ids"]) for feature in features)
                if pad_to_multiple_of:
                    length = -(-length // pad_to_multiple_of) * pad_to_multiple_of
                return {
                    key: torch.tensor([feature[key] + [0] * (length - len(feature[key])) for feature in features])
                    for key in ("input_ids", "attention_mask")
                }

        collator = CompletionOnlyDataCollator(PaddingTokenizer(), pad_to_multiple_of=8)
        batch = collator(
            [
                {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
                {"input_ids": [5], "attention_mask": [1], "labels": [5]},
            ]
        )

        self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
        self.assertEqual(batch["labels"].tolist(), [[-100, 6, 7] + [-100] * 5, [5] + [-100] * 7])


class TaskRegistryTests(unittest.TestCase):
    def test_registry_exposes_the_three_paper_tasks(self):
        self.assertIsInstance(get_task_plugin("code"), MagicoderTask)
        self.assertIsInstance(get_task_plugin("math"), MetaMathQATask)
        self.assertIsInstance(get_task_plugin("if"), TuluInstructionFollowingTask)
        with self.assertRaisesRegex(ValueError, "Unknown --task"):
            get_task_plugin("csqa")
