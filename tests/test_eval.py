from __future__ import annotations

import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fake_tokenizers import DummyChatTokenizer
from lora_norm.data.base import make_single_turn_example
from lora_norm.data.chat_sft import decode_supervised_labels, ensure_chat_template, preprocess_chat_example
from lora_norm.eval.commonsense8 import EvalItem, _extract_prediction, _instruction, _parse_tasks
from lora_norm.eval.generation import render_chat_prompt
from lora_norm.eval.gsm8k import (
    _build_gsm8k_user_instruction,
    _extract_answer,
    _norm,
    _resolve_local_gsm8k_data_files,
)
from lora_norm.eval.humaneval import (
    _normalize_humaneval_problem,
    _resolve_local_humaneval_data_files,
    build_arg_parser as build_humaneval_arg_parser,
    build_humaneval_chat_user_prompt,
    normalize_humaneval_completion,
)
from lora_norm.eval.ifeval import (
    build_arg_parser as build_ifeval_arg_parser,
    check_instruction_loose,
    check_instruction_strict,
)


class GSM8KEvalPromptTests(unittest.TestCase):
    def test_gsm8k_instruction_keeps_answer_format_contract(self):
        instruction = _build_gsm8k_user_instruction("What is 2 + 3?")
        self.assertIn("Solve the following math word problem.", instruction)
        self.assertIn("#### <answer>", instruction)
        self.assertIn("What is 2 + 3?", instruction)
        self.assertNotIn("### Instruction:", instruction)
        self.assertNotIn("Let's think step by step.", instruction)

    def test_gsm8k_eval_prompt_uses_chat_template_not_metamath_string_template(self):
        prompt = render_chat_prompt(
            tokenizer=DummyChatTokenizer(),
            base_model="dummy-model",
            user_content=_build_gsm8k_user_instruction("What is 2 + 3?"),
        )

        self.assertIn("<|user|>", prompt)
        self.assertIn("<|assistant|>", prompt)
        self.assertIn("#### <answer>", prompt)
        self.assertNotIn("### Instruction:", prompt)
        self.assertNotIn("### Response:", prompt)
        self.assertNotIn("Let's think step by step.", prompt)

    def test_gsm8k_eval_can_explicitly_disable_qwen_thinking(self):
        prompt = render_chat_prompt(
            tokenizer=DummyChatTokenizer(),
            base_model="Qwen/Qwen3-8B",
            user_content=_build_gsm8k_user_instruction("What is 2 + 3?"),
            chat_template_mode="non_thinking",
        )

        self.assertTrue(prompt.endswith("<|assistant|>\n<think>\n\n</think>\n\n"))

    def test_resolve_local_gsm8k_snapshot_directory(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_dir = root / "main"
            split_dir.mkdir(parents=True, exist_ok=True)
            target = split_dir / "test-00000-of-00001.parquet"
            target.write_text("placeholder", encoding="utf-8")

            loader_name, files = _resolve_local_gsm8k_data_files(
                dataset_path=str(root),
                split="test",
                dataset_config="main",
            )

            self.assertEqual(loader_name, "parquet")
            self.assertEqual(files, [str(target)])

    def test_resolve_local_gsm8k_single_parquet_file(self):
        with TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "gsm8k-test.parquet"
            target.write_text("placeholder", encoding="utf-8")

            loader_name, files = _resolve_local_gsm8k_data_files(
                dataset_path=str(target),
                split="test",
                dataset_config="main",
            )

            self.assertEqual(loader_name, "parquet")
            self.assertEqual(files, [str(target)])


class HumanEvalDataTests(unittest.TestCase):
    def test_resolve_local_humaneval_snapshot_directory(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            split_dir = root / "openai_humaneval"
            split_dir.mkdir(parents=True, exist_ok=True)
            target = split_dir / "test-00000-of-00001.parquet"
            target.write_text("placeholder", encoding="utf-8")

            loader_name, files = _resolve_local_humaneval_data_files(
                dataset_path=str(root),
                split="test",
            )

            self.assertEqual(loader_name, "parquet")
            self.assertEqual(files, [str(target)])

    def test_normalize_humaneval_problem_accepts_hf_fields(self):
        normalized = _normalize_humaneval_problem(
            {
                "task_id": "HumanEval/0",
                "prompt": "def return1():\n",
                "canonical_solution": "    return 1",
                "test": "def check(candidate):\n    assert candidate() == 1",
                "entry_point": "return1",
            }
        )

        self.assertEqual(normalized["task_id"], "HumanEval/0")
        self.assertEqual(normalized["entry_point"], "return1")
        self.assertIn("def return1():", normalized["prompt"])

class OptionalLlamaTokenizerTests(unittest.TestCase):
    def test_llama31_chat_template_when_available(self):
        try:
            from transformers import AutoTokenizer
        except Exception as exc:
            self.skipTest(f"transformers unavailable: {exc}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                "meta-llama/Llama-3.1-8B-Instruct",
                use_fast=True,
                local_files_only=True,
            )
        except Exception as exc:
            self.skipTest(f"Llama-3.1 tokenizer unavailable locally: {exc}")

        ensure_chat_template(tokenizer, "meta-llama/Llama-3.1-8B-Instruct")
        example = make_single_turn_example(
            user_content="What is 2 + 3?",
            assistant_content="We add 2 and 3 to get 5.",
        )

        sample = preprocess_chat_example(tokenizer=tokenizer, example=example, max_seq_len=4096)
        full_input = tokenizer.decode(sample["input_ids"], skip_special_tokens=False)
        supervised_text = decode_supervised_labels(tokenizer, sample["labels"])

        self.assertIn("user", full_input)
        self.assertIn("assistant", full_input)
        self.assertIn("We add 2 and 3 to get 5.", supervised_text)
        self.assertNotIn("What is 2 + 3?", supervised_text)
        self.assertNotIn("### Instruction:", full_input)


class IFEvalCliTests(unittest.TestCase):
    def test_ifeval_cli_accepts_qwen_non_thinking_mode(self):
        args = build_ifeval_arg_parser().parse_args(
            [
                "--base_model",
                "Qwen/Qwen3-8B",
                "--output_dir",
                "eval_out/ifeval-qwen3",
                "--chat_template_mode",
                "non_thinking",
            ]
        )

        self.assertEqual(args.chat_template_mode, "non_thinking")


class HumanEvalChatPromptTests(unittest.TestCase):
    def test_humaneval_opencompass_user_prompt_matches_requested_template(self):
        problem_prompt = "def answer():\n    pass\n"

        rendered = build_humaneval_chat_user_prompt(
            problem_prompt,
            style="opencompass",
        )

        self.assertEqual(
            rendered,
            "Complete the following python code:\ndef answer():\n    pass\n",
        )
        self.assertNotIn("Return only the missing continuation", rendered)
        self.assertNotIn("Do not repeat the prefix", rendered)

    def test_humaneval_cli_accepts_opencompass_user_prompt_style(self):
        args = build_humaneval_arg_parser().parse_args(
            [
                "--base_model",
                "Qwen/Qwen3-8B",
                "--output_dir",
                "eval_out/humaneval-qwen3-opencompass",
                "--chat_user_prompt_style",
                "opencompass",
            ]
        )

        self.assertEqual(args.chat_user_prompt_style, "opencompass")

    def test_humaneval_cli_accepts_qwen_non_thinking_mode(self):
        args = build_humaneval_arg_parser().parse_args(
            [
                "--base_model",
                "Qwen/Qwen3-8B",
                "--output_dir",
                "eval_out/humaneval-qwen3",
                "--chat_template_mode",
                "non_thinking",
            ]
        )

        self.assertEqual(args.prompt_style, "chat")
        self.assertEqual(args.chat_template_mode, "non_thinking")

    def test_humaneval_qwen_prompt_can_disable_thinking(self):
        rendered = render_chat_prompt(
            tokenizer=DummyChatTokenizer(),
            base_model="Qwen/Qwen3-8B",
            user_content=build_humaneval_chat_user_prompt("def answer():\n    pass\n"),
            chat_template_mode="non_thinking",
        )

        self.assertTrue(rendered.endswith("<|assistant|>\n<think>\n\n</think>\n\n"))

    def test_humaneval_prompt_is_single_user_turn(self):
        problem_prompt = "def answer():\n    \"\"\"Return 42.\"\"\"\n"
        user_content = build_humaneval_chat_user_prompt(problem_prompt)
        rendered = render_chat_prompt(
            tokenizer=DummyChatTokenizer(),
            base_model="dummy-llama3",
            user_content=user_content,
            system_content=None,
        )

        self.assertIn("<|user|>", rendered)
        self.assertIn("<|assistant|>", rendered)
        self.assertNotIn("<|system|>", rendered)
        self.assertIn(problem_prompt, rendered)

    def test_humaneval_normalizer_removes_repeated_function_signature(self):
        problem_prompt = "def answer():\n    \"\"\"Return 42.\"\"\"\n"
        completion = normalize_humaneval_completion(
            "```python\ndef answer():\n    return 42\n```",
            problem_prompt,
            "answer",
        )

        self.assertEqual(completion, "    return 42")


HUMANEVAL_PROMPT = '''def increment(value: int) -> int:
    """Return value plus one."""
'''


class HumanEvalNormalizationTests(unittest.TestCase):
    def assert_program_parses(self, completion: str) -> None:
        ast.parse(HUMANEVAL_PROMPT + completion)

    def test_preserves_first_line_indentation(self) -> None:
        completion = normalize_humaneval_completion(
            "\n    return value + 1\n",
            HUMANEVAL_PROMPT,
            "increment",
        )
        self.assertEqual(completion, "    return value + 1")
        self.assert_program_parses(completion)

    def test_extracts_fenced_continuation_without_losing_indentation(self) -> None:
        completion = normalize_humaneval_completion(
            "Here is the solution:\n```python\n    return value + 1\n```\nThis increments it.",
            HUMANEVAL_PROMPT,
            "increment",
        )
        self.assertEqual(completion, "    return value + 1")
        self.assert_program_parses(completion)

    def test_recovers_unfenced_leading_and_trailing_prose(self) -> None:
        completion = normalize_humaneval_completion(
            "Here is the continuation:\n    return value + 1\nThis solves the task.",
            HUMANEVAL_PROMPT,
            "increment",
        )
        self.assertEqual(completion, "    return value + 1")
        self.assert_program_parses(completion)

    def test_accepts_py_fence(self) -> None:
        completion = normalize_humaneval_completion(
            "```py\n    return value + 1\n```",
            HUMANEVAL_PROMPT,
            "increment",
        )
        self.assertEqual(completion, "    return value + 1")


class GSM8KScoringTests(unittest.TestCase):
    def test_answer_extraction_prefers_the_gsm8k_marker(self):
        self.assertEqual(_norm(_extract_answer("3 + 4 = 7\n#### 1,234")), "1234")
        self.assertEqual(_norm(_extract_answer("The answer is: 42")), "42")
        self.assertEqual(_norm(_extract_answer("so we get 12 and then 18")), "18")
        self.assertEqual(_extract_answer(""), "")


class Commonsense8Tests(unittest.TestCase):
    def test_instruction_lists_lettered_choices(self):
        item = EvalItem("0", "Is water wet?", ("Yes", "No"), 0)
        self.assertEqual(
            _instruction(item),
            "Is water wet?\n\nChoices:\nA. Yes\nB. No\n\nAnswer with only one letter: A, B.",
        )

    def test_prediction_extraction(self):
        choices = ("Yes", "No", "Maybe")
        self.assertEqual(_extract_prediction("B", choices), "B")
        self.assertEqual(_extract_prediction("Answer: (c)", choices), "C")
        self.assertEqual(_extract_prediction("I think it is B.", choices), "B")
        self.assertEqual(_extract_prediction("maybe", choices), "C")
        self.assertEqual(_extract_prediction("D", choices), "")

    def test_task_aliases(self):
        self.assertEqual(len(_parse_tasks("all")), 8)
        self.assertEqual(_parse_tasks("arc-e,obqa,boolq"), ["arc_easy", "openbookqa", "boolq"])
        with self.assertRaises(ValueError):
            _parse_tasks("csqa")


class IFEvalCheckerTests(unittest.TestCase):
    def test_strict_and_loose_checks(self):
        strict = check_instruction_strict(
            inst_id="punctuation:no_comma", resp="No commas here.", prompt="", kwargs={}
        )
        self.assertTrue(strict.passed)

        kwargs = {"num_words": 3, "relation": "less than"}
        response = "**Intro line**\nok fine"
        self.assertFalse(
            check_instruction_strict(
                inst_id="length_constraints:number_words", resp=response, prompt="", kwargs=kwargs
            ).passed
        )
        loose_passed, _ = check_instruction_loose(
            inst_id="length_constraints:number_words", resp=response, prompt="", kwargs=kwargs
        )
        self.assertTrue(loose_passed)

    def test_unknown_instruction_fails_closed(self):
        check = check_instruction_strict(inst_id="made_up:thing", resp="x", prompt="", kwargs={})
        self.assertFalse(check.passed)
        self.assertIn("unknown instruction id", check.detail["error"])
