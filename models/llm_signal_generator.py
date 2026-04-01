from __future__ import annotations

import abc
import json
import os
from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
import torch
import requests


DirectionTensor = torch.Tensor  # shape: [3]


class LLMSignalGenerator(abc.ABC):
    """
    Abstract interface for L(N_t) -> (s_t, c_t).

    s_t: one-hot tensor in R^3 representing {up, down, flat}
    c_t: scalar confidence in [0, 1]
    """

    @abc.abstractmethod
    def generate_signal(self, text: str) -> Tuple[DirectionTensor, float]:
        raise NotImplementedError


def direction_to_one_hot(direction: str) -> DirectionTensor:
    """
    Map 'up' | 'down' | 'flat' to one-hot tensor [3].
    """
    direction = direction.strip().lower()
    mapping = {"up": 0, "down": 1, "flat": 2}
    idx = mapping.get(direction, 2)
    one_hot = torch.zeros(3, dtype=torch.float32)
    one_hot[idx] = 1.0
    return one_hot


@dataclass
class RealLLMConfig:
    """
    Configuration for a real LLM API used to generate market movement signals.

    This implementation assumes an OpenAI-compatible chat completion endpoint.
    """

    api_key_env: str = "OPENAI_API_KEY"
    base_url: str = "https://api.openai.com/v1/chat/completions"
    model: str = "gpt-4.1-mini"
    temperature: float = 0.2
    timeout: int = 30


class RealLLMSignalGenerator(LLMSignalGenerator):
    """
    LLM-backed signal generator.

    It sends a prompt describing the financial news text and asks the LLM
    to output a compact JSON dict:

        {"direction": "up" | "down" | "flat", "confidence": 0.0-1.0}

    The JSON is parsed into (s_t, c_t).
    """

    def __init__(self, config: Optional[RealLLMConfig] = None) -> None:
        self.config = config or RealLLMConfig()
        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Environment variable {self.config.api_key_env} is not set. "
                "Please export your OpenAI-compatible API key before using RealLLMSignalGenerator."
            )
        self._api_key = api_key

    def _build_prompt(self, text: str) -> str:
        return (
            "You are a financial analyst. Given the following financial news or market-related text, "
            "estimate the short-term price movement of the associated stock (up, down, or flat) and "
            "a confidence score between 0 and 1.\n\n"
            "Return ONLY a JSON object with fields 'direction' and 'confidence'. Example:\n"
            '{"direction": "up", "confidence": 0.82}\n\n'
            f"Text:\n{text}"
        )

    def _call_api(self, prompt: str) -> Tuple[str, float]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": "You output only strict JSON."},
                {"role": "user", "content": prompt},
            ],
        }

        resp = requests.post(
            self.config.base_url,
            headers=headers,
            json=payload,
            timeout=self.config.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        content = (
            data["choices"][0]["message"]["content"]
            if "choices" in data and data["choices"]
            else ""
        )

        # Try to extract JSON from the content
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            # Fallback: simple heuristic parsing, default flat/0.33
            direction = "flat"
            lc = content.lower()
            if "up" in lc or "bullish" in lc:
                direction = "up"
            elif "down" in lc or "bearish" in lc:
                direction = "down"
            confidence = 0.33
            return direction, float(confidence)

        direction = str(parsed.get("direction", "flat")).lower()
        try:
            confidence = float(parsed.get("confidence", 0.33))
        except (TypeError, ValueError):
            confidence = 0.33

        # Clamp confidence to [0, 1]
        confidence = max(0.0, min(1.0, confidence))
        if direction not in {"up", "down", "flat"}:
            direction = "flat"
        return direction, confidence

    def generate_signal(self, text: str) -> Tuple[DirectionTensor, float]:
        prompt = self._build_prompt(text)
        direction, confidence = self._call_api(prompt)
        one_hot = direction_to_one_hot(direction)
        return one_hot, confidence


@dataclass
class SimulatedLLMConfig:
    """
    Configuration for simulated LLM signals.

    This module is useful for local experiments without external API calls.
    """

    base_confidence: float = 0.7
    noise_std: float = 0.15
    seed: int = 1234


class SimulatedLLMSignalGenerator(LLMSignalGenerator):
    """
    Simple stochastic simulator for (s_t, c_t) signals.

    It randomly chooses a direction with bias depending on simple
    text heuristics, and samples confidence around a base value.
    """

    def __init__(self, config: Optional[SimulatedLLMConfig] = None) -> None:
        self.config = config or SimulatedLLMConfig()
        self._rng = np.random.default_rng(self.config.seed)

    def generate_signal(self, text: str) -> Tuple[DirectionTensor, float]:
        text_l = text.lower()
        # Basic sentiment-like heuristic
        if any(w in text_l for w in ["gain", "rise", "bull", "positive", "up"]):
            direction = "up"
        elif any(w in text_l for w in ["loss", "fall", "bear", "negative", "down"]):
            direction = "down"
        else:
            direction = "flat"

        one_hot = direction_to_one_hot(direction)

        c = self.config.base_confidence + self._rng.normal(0.0, self.config.noise_std)
        c = float(max(0.0, min(1.0, c)))
        return one_hot, c


__all__ = [
    "LLMSignalGenerator",
    "RealLLMConfig",
    "RealLLMSignalGenerator",
    "SimulatedLLMConfig",
    "SimulatedLLMSignalGenerator",
    "direction_to_one_hot",
]

