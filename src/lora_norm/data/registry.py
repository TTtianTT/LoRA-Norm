from __future__ import annotations

from lora_norm.data.base import TaskPlugin
from lora_norm.data.magicoder import MagicoderTask
from lora_norm.data.metamath import MetaMathQATask
from lora_norm.data.tulu_if import TuluInstructionFollowingTask


_TASKS: dict[str, type[TaskPlugin]] = {
    "code": MagicoderTask,
    "math": MetaMathQATask,
    "if": TuluInstructionFollowingTask,
}


def get_task_plugin(name: str) -> TaskPlugin:
    key = name.strip().lower()
    if key not in _TASKS:
        known = ", ".join(sorted(_TASKS))
        raise ValueError(f"Unknown --task {name!r}. Known tasks: {known}")
    return _TASKS[key]()
