from .openrouter_models import openrouter_model_map
from .huggingface_models import huggingface_model_map

model_map = {**huggingface_model_map, **openrouter_model_map}
