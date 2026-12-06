"""Token estimation, calibration and the prompt budget (PLAN.md §9.3, §9.4).

- ``estimate_tokens``: ``ceil(len(text) / chars_per_token)``.
- ``Calibrator``: after each response, the observed ratio ``prompt_chars / prompt_eval_count`` updates
  ``chars_per_token`` as an EMA clamped to [2.5, 4.5]; the value can be persisted per workspace (JSON).
- ``prompt_limit``: the prompt must fit ``num_ctx - num_predict``; a response whose ``prompt_eval_count``
  exceeds it was silently truncated by Ollama, so the auditor retries with a 20 % smaller candidate budget.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from spire.config import OllamaSettings

CPT_MIN, CPT_MAX = 2.5, 4.5
OVERFLOW_SHRINK = 0.8


def estimate_tokens(text: str, chars_per_token: float) -> int:
    return math.ceil(len(text) / chars_per_token) if text else 0


def prompt_limit(s: OllamaSettings, num_predict: int | None = None) -> int:
    return s.chat.num_ctx - (num_predict if num_predict is not None else s.chat.num_predict)


def overflowed(prompt_eval_count: int | None, s: OllamaSettings, num_predict: int | None = None) -> bool:
    return prompt_eval_count is not None and prompt_eval_count > prompt_limit(s, num_predict)


class Calibrator:
    def __init__(self, chars_per_token: float, *, alpha: float = 0.3, path: Path | None = None) -> None:
        self.alpha = alpha
        self.path = path
        self.chars_per_token = chars_per_token
        self.samples = 0
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.chars_per_token = float(data.get("chars_per_token", chars_per_token))
            self.samples = int(data.get("samples", 0))

    def observe(self, prompt_chars: int, prompt_eval_count: int | None) -> float:
        if prompt_eval_count and prompt_eval_count > 0 and prompt_chars > 0:
            ratio = prompt_chars / prompt_eval_count
            ema = (1 - self.alpha) * self.chars_per_token + self.alpha * ratio
            self.chars_per_token = min(CPT_MAX, max(CPT_MIN, ema))
            self.samples += 1
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"chars_per_token": self.chars_per_token, "samples": self.samples}),
                                     encoding="utf-8")
        return self.chars_per_token


__all__ = ["CPT_MAX", "CPT_MIN", "Calibrator", "OVERFLOW_SHRINK", "estimate_tokens", "overflowed", "prompt_limit"]
