"""Minimal OpenRouter client for the LLM judge (meta-llama/llama-4-scout).

Request parameters match those used for the paper: temperature 0.7, top_p 0.95,
max_completion_tokens 1024. The API key is read from OPENROUTER_API_KEY.
"""
import asyncio
import os
import time
from typing import Dict, List, Tuple

from openai import AsyncOpenAI

JUDGE_MODEL = "meta-llama/llama-4-scout"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class JudgeClient:
    def __init__(self, model: str = JUDGE_MODEL, temperature: float = 0.7, top_p: float = 0.95,
                 max_retries: int = 100):
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENROUTER_API_KEY to run the LLM judge (or pass --skip-judge).")
        self.client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries

    async def _create(self, messages: List[Dict[str, str]], max_completion_tokens: int):
        """One request, retried with exponential backoff (1s .. 32s) on API errors."""
        sleep_s = 1.0
        for attempt in range(self.max_retries):
            if attempt > 0:
                await asyncio.sleep(sleep_s)
                sleep_s = min(sleep_s * 2, 32.0)
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_completion_tokens=max_completion_tokens,
                    extra_body={"continue_final_message": False},
                )
            except Exception as e:
                print(f"API error (attempt {attempt + 1}): {e}")
                continue
            if resp.choices:
                return resp
        raise TimeoutError(f"No valid response from {self.model}")

    async def query_response(self, messages: List[Dict[str, str]],
                             max_completion_tokens: int) -> Tuple[Dict[str, str], Dict]:
        """Returns ({"text": ...}, stats). Empty replies are retried."""
        start = time.time()
        resp = await self._create(messages, max_completion_tokens)
        text = resp.choices[0].message.content
        retries, sleep_s = 100, 1.0
        while (not text or text.isspace()) and retries > 0:
            await asyncio.sleep(sleep_s)
            sleep_s = min(sleep_s * 2, 32.0)
            resp = await self._create(messages, max_completion_tokens)
            text = resp.choices[0].message.content
            retries -= 1
        if not text or text.isspace():
            raise RuntimeError(f"Didn't get any response from {self.model}")
        usage = getattr(resp, "usage", None)
        stats = {
            "in_tokens": usage.prompt_tokens if usage else 0,
            "out_tokens": usage.completion_tokens if usage else 0,
            "time_taken": time.time() - start,
            "provider": getattr(resp, "provider", None),
        }
        return {"text": text}, stats
