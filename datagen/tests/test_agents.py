import pytest
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data import Chat
from src.models import ModelFactory

import asyncio
import functools


@pytest.mark.asyncio
async def test_hf_big_chat(tmp_path):
    # Create a big chat
    chat = Chat()
    chat.add_message_from_string(
        role="user",
        content="Hi! Can you tell me how photosynthesis works?",
        timestep=1,
        recipient="assistant",
    )
    chat.add_message_from_string(
        role="assistant",
        content="Of course! Photosynthesis is the process by which green plants and some other organisms use sunlight to synthesize foods from carbon dioxide and water. It generally involves the green pigment chlorophyll and generates oxygen as a byproduct.",
        timestep=2,
        recipient="user",
    )
    chat.add_message_from_string(
        role="user",
        content="Why is chlorophyll important in this process?",
        timestep=3,
        recipient="assistant",
    )
    chat.add_message_from_string(
        role="assistant",
        content="Chlorophyll is crucial because it absorbs light, most efficiently in the blue and red wavelengths, and uses this energy to convert CO₂ and water into glucose and oxygen.",
        timestep=4,
        recipient="user",
    )
    chat.add_message_from_string(
        role="user",
        content="Can you summarize the chemical equation for photosynthesis?",
        timestep=5,
        recipient="assistant",
    )
    chat.add_message_from_string(
        role="assistant",
        content="Certainly! The simplified chemical equation is: 6CO₂ + 6H₂O + light energy → C₆H₁₂O₆ + 6O₂.",
        timestep=6,
        recipient="user",
    )
    chat.add_message_from_string(
        role="user",
        content="Thanks! What would happen if a plant didn't get enough sunlight?",
        timestep=7,
        recipient="assistant",
    )
    chat.add_message_from_string(
        role="assistant",
        content="If a plant doesn't get enough sunlight, it can't perform photosynthesis efficiently. This leads to slower growth, yellowing leaves, and eventually the plant may die if the lack of light persists.",
        timestep=8,
        recipient="user",
    )

    # Optionally, write the chat to a file for inspection
    chat_log_path = tmp_path / "big_chat.log"
    chat.write_to_log(str(chat_log_path))

    # Format the chat as a Llama-style prompt
    prompt = chat.apply_chat_template()

    # Initialize the model (use your local path or HuggingFace Hub name)
    factory = ModelFactory()
    model = factory.create_model(
        model_name="hf",
        model_config={"model_name_or_path": "meta-llama/Llama-3.2-1B-Instruct"},
    )

    # Feed the prompt to the model
    output = await model.query_response(prompt)

    print("Model output:\n", output)
    # Optionally, add assertions
    assert isinstance(output, str)
    assert len(output) > 0

    # Optionally, save the output for inspection
    output_path = tmp_path / "model_output.txt"
    output_path.write_text(output, encoding="utf-8")
