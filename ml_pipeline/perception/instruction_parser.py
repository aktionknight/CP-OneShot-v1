import json
import os
from pathlib import Path
from typing import Optional

from ml_pipeline.interfaces import ParsedTask


class InstructionParser:
    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        *,
        strict: bool = False,
        api_key: Optional[str] = None,
    ):
        self.model_name = model_name
        self.strict = strict
        self.api_key = api_key

    def _resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key.strip()
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if key:
            return key
        try:
            from dotenv import dotenv_values

            for env_path in (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"):
                if env_path.is_file():
                    val = (dotenv_values(env_path).get("GEMINI_API_KEY") or "").strip()
                    if val:
                        return val
        except ImportError:
            pass
        return ""

    def parse(self, instruction: str) -> ParsedTask:
        """
        Parses a natural language instruction into a structured ParsedTask using the Gemini API.
        Simulation uses the legacy fallback if the API key or service is unavailable.
        """
        system_prompt = (
            "You are a robotic task parser. Given an instruction, extract the target object, "
            "action (pick, place, sort, etc.), any constraints, and priority (1-5).\n"
            "Output ONLY a valid JSON object matching this schema:\n"
            "{\n"
            '  "target_object_description": "string (the visual description of the object to grasp)",\n'
            '  "action": "string (e.g. pick, grasp, move)",\n'
            '  "constraints": ["string", ...],\n'
            '  "priority": 1\n'
            "}"
        )
        if self.strict:
            system_prompt = system_prompt.replace(
                '  "constraints":',
                '  "target_part": "part to grasp, or null",\n'
                '  "avoid_part": "part to avoid touching, or null",\n'
                '  "constraints":',
            )

        try:
            api_key = self._resolve_api_key()
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set; add it to .env or the environment")

            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=15000),
            )
            response = client.models.generate_content(
                model=self.model_name,
                contents=f"Instruction: {instruction}",
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.0,
                ),
            )
            data = json.loads(response.text)
            target = data.get("target_object_description", instruction)
            parts = {}
            if self.strict:
                if not isinstance(data.get("target_object_description"), str) or not target.strip():
                    raise ValueError("Parser did not identify a target object")
                for key in ("target_part", "avoid_part"):
                    part = data.get(key)
                    if part is not None and not isinstance(part, str):
                        raise ValueError(f"Invalid {key}")
                    parts[key] = (part.strip() or None) if part else None
            return ParsedTask(
                target_object_description=target,
                action=data.get("action", "" if self.strict else "grasp"),
                constraints=data.get("constraints", []),
                priority=data.get("priority", 1),
                **parts,
            )
        except Exception:
            if self.strict:
                raise
            # Fallback if Gemini API key is missing or service is unreachable
            return ParsedTask(
                target_object_description=instruction,
                action="grasp",
                constraints=["fallback_parsing"],
                priority=1,
            )
