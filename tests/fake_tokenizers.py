"""Minimal chat tokenizers used by the unit tests."""

from __future__ import annotations


class DummyChatTokenizer:
    chat_template = "dummy"
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"
    padding_side = "right"

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=None,
    ):
        if tokenize:
            raise NotImplementedError("Dummy tokenizer only supports tokenize=False in these tests.")
        parts = ["<bos>"]
        for message in messages:
            parts.append(f"<|{message['role']}|>\n")
            if message["role"] == "assistant" and enable_thinking is False:
                parts.append("<think>\n\n</think>\n\n")
            parts.append(f"{message['content']}<eot>")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
            if enable_thinking is False:
                parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        result = {"input_ids": [ord(char) for char in text]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(index, index + 1) for index in range(len(text))]
        return result

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in ids)


class BoundaryMergingChatTokenizer(DummyChatTokenizer):
    merged_newlines_token_id = 999_999

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        input_ids = []
        offsets = []
        index = 0
        while index < len(text):
            if text.startswith("\n\n", index):
                input_ids.append(self.merged_newlines_token_id)
                offsets.append((index, index + 2))
                index += 2
            else:
                input_ids.append(ord(text[index]))
                offsets.append((index, index + 1))
                index += 1

        result = {"input_ids": input_ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def decode(self, ids, skip_special_tokens=False):
        return "".join(
            "\n\n" if token_id == self.merged_newlines_token_id else chr(token_id)
            for token_id in ids
        )


class MissingTemplateTokenizer:
    chat_template = None

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("apply_chat_template should not be called when chat_template is missing.")
