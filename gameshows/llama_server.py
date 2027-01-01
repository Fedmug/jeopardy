"""Opt-in llama.cpp /completion over loopback (including SSH forwards)."""

import os
from time import monotonic

import requests

# Include the GGUF digest in the server alias and cache namespace. A different
# model on the same port must not receive transcripts or supply cached answers.
ALIAS = "Qwen3-8B-Q4_K_M-d98cdcbd03e1"
ALIAS_14B = "Qwen3-14B-Q4_K_M-500a8806e85e"


def port():
    value = os.environ.get("SI_LLAMA_PORT")
    if not value:
        return None
    if not value.isascii() or not value.isdecimal() or not 1 <= int(value) <= 65535:
        raise ValueError("SI_LLAMA_PORT должен быть номером порта от 1 до 65535")
    return int(value)


class Server:
    """Serial access under dialogue.LOCK. Avoid repeated connection timeouts."""

    def __init__(self, number, *, expected=None):
        self.number = number
        self.expected = expected
        self.session = requests.Session()
        self.session.trust_env = False
        self.retry_at = 0
        self.verified_until = 0

    def complete(self, prompt, schema):
        if monotonic() < self.retry_at:
            raise RuntimeError("Повтор подключения к llama-server отложен")
        base = f"http://127.0.0.1:{self.number}"
        try:
            if monotonic() >= self.verified_until:
                response = self.session.get(
                    base + "/v1/models", timeout=(3, 8), allow_redirects=False
                )
                response.raise_for_status()
                models = response.json()["data"]
                alias = self.expected or ALIAS
                if len(models) != 1 or models[0]["id"] != alias:
                    raise ValueError(f"Ожидалась модель {alias}")
                if self.expected is None:
                    self.verified_until = monotonic() + 60
            response = self.session.post(
                base + "/completion",
                json=dict(
                    prompt=prompt,
                    json_schema=schema,
                    temperature=0,
                    n_predict=320,
                    stop=["<|im_end|>"],
                    cache_prompt=True,
                ),
                timeout=(3, 120),
                allow_redirects=False,
            )
            response.raise_for_status()
            content = response.json()["content"]
            if not isinstance(content, str):
                raise ValueError("Нет текста от llama-server")
            return content
        except (requests.RequestException, LookupError, TypeError, ValueError) as exc:
            self.verified_until = 0
            self.retry_at = monotonic() + 60
            raise RuntimeError(f"llama-server на порту {self.number}: {exc}") from exc
