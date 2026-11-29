from openai import AsyncOpenAI
import os
import json
import httpx
import logging
import copy
from rich import print
from .base_client import ModelResponseBase


class SGLangBase(ModelResponseBase):
    def __init__(self, name, in_token_costs=0, out_token_costs=0, api_config=None, **kwargs):
        super().__init__(
            name=name,
            in_token_costs=in_token_costs,
            out_token_costs=out_token_costs,
            api_config=api_config
        )
        self.api_config=None
        host = kwargs['host']
        port = kwargs['port']
        base_url=f"http://{host}:{port}/v1"
        self._client = AsyncOpenAI(
            api_key="None",
            base_url=base_url,
        )
        self.temperature = kwargs.pop("temperature", 0.7)
        self.top_p = kwargs.get("top_p", 0.95)
        self.presence_penalty = kwargs.get("presence_penalty", 0.6)
        # self.extra_body={"continue_final_message": kwargs.pop("continue_final_message", False)}
        self.extra_body={}

    @property
    def client(self):
        return self._client

    @client.setter
    def client(self, value):
        self._client = value

    @staticmethod
    def _extract_content(response):
        # print(response)
        try:
            return {"text": response.message.content, "reasoning": getattr(response, 'reasoning', '')}
        except AttributeError:
            return {"text": getattr(response, 'message', {}).get('content', ''), "reasoning": ""}

    async def query_response(self, messages: list, **kwargs) -> str:
        if "max_new_tokens" in kwargs:
            max_tokens = kwargs.pop("max_new_tokens")
        elif "max_tokens" in kwargs:
            max_tokens = kwargs.pop("max_tokens")
        else:
            logging.warning("max_new_tokens not specified, using default 128")
            max_tokens = 128

        _ = kwargs.pop("add_think", False)

        return await super().query_response(
            messages,
            max_tokens=max_tokens,
            presence_penalty=self.presence_penalty,
            temperature=self.temperature,
            top_p=self.top_p,
            extra_body=self.extra_body,
            **kwargs
        )
    
    async def create_response(self, messages, **kwargs):
        # print(messages)
        # print(kwargs)
        tmp_kwargs = copy.deepcopy(kwargs)
        continue_final_message = tmp_kwargs.pop("continue_final_message", False)
        max_tokens = max([tmp_kwargs.pop("max_tokens", 0), tmp_kwargs.pop("max_completion_tokens", 0), tmp_kwargs.pop("max_new_tokens", 0)])
        if max_tokens == 0:
            raise ValueError(f"max_tokens cannot be zero.")
        # print(kwargs, self.extra_headers)
        resp = await self.client.chat.completions.create(
            model=self.name,
            messages=messages,  # messages should be a list of dicts
            temperature=self.temperature,
            top_p=self.top_p,
            presence_penalty=self.presence_penalty,
            max_completion_tokens=max_tokens,
            extra_body={"continue_final_message": continue_final_message},  # use prefill logic https://github.com/sgl-project/sglang/tree/main/examples/runtime; not supported in openrouter
        )
        # print(resp)
        return resp


def get_default_config(config_path=None, type="openrouter"):
    """Return the API config for OpenRouter.

    Credentials are read from environment variables:
      OPENROUTER_API_KEY   (required)
      OPENROUTER_BASE_URL  (optional, defaults to https://openrouter.ai/api/v1)

    If ``config_path`` points to an existing JSON file, the ``type`` entry of that
    file is used instead (see ``api_config.example.json``). Never commit real keys.
    """
    if config_path and os.path.isfile(config_path):
        with open(config_path, "r") as fp:
            return json.load(fp)[type]
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. Export it or pass a JSON api_config file."
        )
    return {
        "base_url": os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        "api_key": api_key,
        "api_version": "",
    }


class OpenRouterBase(ModelResponseBase):
    def __init__(self, name, in_token_costs, out_token_costs, api_config, **kwargs):
        self.api_config = get_default_config(api_config)
        super().__init__(
            name=name,
            in_token_costs=in_token_costs,
            out_token_costs=out_token_costs,
            api_config=self.api_config,
        )
        self._client = AsyncOpenAI(
            api_key=self.api_config["api_key"],
            base_url=self.api_config["base_url"],
            http_client=httpx.AsyncClient(verify=False),
        )
        self.temperature = kwargs.pop("temperature", 0.7)
        self.top_p = kwargs.get("top_p", 0.95)
        self.presence_penalty = kwargs.get("presence_penalty", 0.6)
        self.extra_body = kwargs.get(
            "extra_body",
            {
                "top_k": 20,
                "min_p": 0,
                "provider": {"sort": "throughput"},
                # "reasoning": {"exclude": True}
                "reasoning": {
                    # "max_tokens": kwargs.get("reasoning", {}).get("max_tokens", 2000),
                    "max_tokens": kwargs.get("reasoning", {}).get("max_tokens", 10),
                    # "effort": "minimal",
                    "exclude": False
                }
            },
        )

    @property
    def client(self):
        return self._client

    @client.setter
    def client(self, value):
        self._client = value

    @staticmethod
    def _extract_content(response):
        # print(response)
        try:
            return {"text": response.message.content, "reasoning": getattr(response, 'reasoning', '')}
        except AttributeError:
            return {"text": getattr(response, 'message', {}).get('content', ''), "reasoning": ""}

    async def query_response(self, messages: list, **kwargs) -> str:
        if "max_new_tokens" in kwargs:
            max_tokens = kwargs.pop("max_new_tokens")
        elif "max_tokens" in kwargs:
            max_tokens = kwargs.pop("max_tokens")
        elif "max_completion_tokens" in kwargs:
            max_tokens = kwargs.pop("max_completion_tokens")
        else:
            raise RuntimeError("max_completion_tokens not specified")

        _ = kwargs.pop("add_think", False)

        return await super().query_response(
            messages,
            max_tokens=max_tokens,
            presence_penalty=self.presence_penalty,
            temperature=self.temperature,
            top_p=self.top_p,
            extra_body=self.extra_body,
            **kwargs
        )


class Qwen3_30b_a3b(OpenRouterBase):
    def __init__(self, api_config: str, **kwargs):
        super().__init__(
            name="qwen/qwen3-30b-a3b",
            in_token_costs=0.02,
            out_token_costs=0.08,
            api_config=api_config,
        )
        # self.extra_body=None

    async def create_response(self, messages, **kwargs):
        tmp_kwargs = copy.deepcopy(kwargs)
        temperature = tmp_kwargs.pop("temperature", 0.7)
        top_p = tmp_kwargs.pop("top_p", 0.95)
        max_tokens = max([tmp_kwargs.pop("max_tokens", 0), tmp_kwargs.pop("max_completion_tokens", 0), tmp_kwargs.pop("max_new_tokens", 0)])
        if max_tokens == 0:
            raise ValueError(f"max_tokens cannot be zero.")
        # print(kwargs, self.extra_headers)
        continue_final_message = tmp_kwargs.pop("continue_final_message", False)
        extra_body={"continue_final_message": continue_final_message,
                    "reasoning": {"exclude": True}}  # use prefill logic https://github.com/sgl-project/sglang/tree/main/examples/runtime; not supported in openrouter
        # provider = tmp_kwargs.pop("provider", {"only": ["Chutes", "deepinfra/fp8", "nebius/fp8", "parasail/fp8", "siliconflow/fp8", "novita/fp8", "friendli"]})
        provider = tmp_kwargs.pop("provider", {"ignore": ["SiliconFlow"]})  # SiliconFlow doesn't respect the max_tokens
        if provider is not None:
            extra_body['provider'] = provider
        # print(kwargs, extra_body)
        resp = await self.client.chat.completions.create(
            model=self.name,
            messages=messages,  # messages should be a list of dicts
            extra_headers=self.extra_headers,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_tokens,
            extra_body=extra_body
        )
        # print(resp)
        return resp


class Llama4Scout(OpenRouterBase):
    def __init__(self, api_config: str, **kwargs):
        super().__init__(
            name="meta-llama/llama-4-scout",
            in_token_costs=0.08,
            out_token_costs=0.3,
            api_config=api_config,
            **kwargs
        )

    async def create_response(self, messages, **kwargs):
        tmp_kwargs = copy.deepcopy(kwargs)
        temperature = tmp_kwargs.pop("temperature", 0.7)
        top_p = tmp_kwargs.pop("top_p", 0.95)
        max_tokens = max([tmp_kwargs.pop("max_tokens", 0), tmp_kwargs.pop("max_completion_tokens", 0), tmp_kwargs.pop("max_new_tokens", 0)])
        if max_tokens == 0:
            raise ValueError(f"max_tokens cannot be zero.")
        # print(kwargs, self.extra_headers)
        continue_final_message = tmp_kwargs.pop("continue_final_message", False)
        extra_body={"continue_final_message": continue_final_message}  # use prefill logic https://github.com/sgl-project/sglang/tree/main/examples/runtime; not supported in openrouter
        provider = tmp_kwargs.pop("provider", None)
        if provider is not None:
            extra_body['provider'] = provider
        resp = await self.client.chat.completions.create(
            model=self.name,
            messages=messages,  # messages should be a list of dicts
            extra_headers=self.extra_headers,
            temperature=temperature,
            top_p=top_p,
            max_completion_tokens=max_tokens,
            extra_body=extra_body
        )
        # print(resp)
        return resp


openrouter_model_map = {
    "OR-qwen3-30b-a3b": Qwen3_30b_a3b,   # thinker
    "OR-llama-4-scout": Llama4Scout,     # orchestrator / judge
    "SGLang": SGLangBase,                # self-hosted server (host/port in model_config)
}
