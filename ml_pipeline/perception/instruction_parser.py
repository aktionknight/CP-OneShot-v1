import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from ml_pipeline.interfaces import ParsedTask

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def gemini_http_options():
    from google.genai import types

    return types.HttpOptions(
        timeout=60000,
        retry_options=types.HttpRetryOptions(
            attempts=2, initial_delay=1.0, max_delay=3.0,
            http_status_codes=[408, 429, 500, 502, 503, 504],
        ),
    )


class InstructionParser:
    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        *,
        strict: bool = False,
        api_key: Optional[str] = None,
        env_path: Optional[Path] = None,
    ):
        self.model_name = model_name
        self.strict = strict
        self.api_key = api_key
        self.env_path = env_path

    def _resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key.strip()
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if key:
            return key
        try:
            from dotenv import dotenv_values

            candidates = (
                (self.env_path,)
                if self.env_path is not None
                else (Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env")
            )
            for env_path in candidates:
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
                http_options=gemini_http_options(),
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

    def disambiguate(
        self,
        rgb_image: Any,
        instruction: str,
        detections: List[Dict[str, Any]],
    ) -> int:
        """
        Uses Gemini multimodal Set-of-Mark prompting to select which numbered
        detection box best matches the instruction (or -1 if none match).
        """
        if not detections:
            return -1

        api_key = self._resolve_api_key()
        if not api_key:
            if self.strict:
                raise RuntimeError("GEMINI_API_KEY is not set; add it to .env or the environment")
            return 0

        from google import genai
        from google.genai import types
        from PIL import Image, ImageDraw

        annotated = Image.fromarray(rgb_image).copy()
        draw = ImageDraw.Draw(annotated)
        for idx, det in enumerate(detections):
            x0, y0, x1, y1 = [int(round(v)) for v in det["bbox"]]
            draw.rectangle([x0, y0, x1, y1], outline=(255, 64, 64), width=3)
            draw.rectangle([x0, max(0, y0 - 16), x0 + 28, y0], fill=(255, 64, 64))
            draw.text((x0 + 4, max(0, y0 - 14)), f"[{idx}]", fill=(255, 255, 255))

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")

        prompt = (
            f"User instruction: {instruction}\n"
            f"Candidate boxes are drawn and labeled [0] through [{len(detections) - 1}].\n"
            "Think step-by-step about object attributes and spatial relations in the image, "
            "then output ONLY valid JSON:\n"
            '{"reasoning": "brief visual reasoning", "selected_index": <int or -1 if none match>}'
        )
        client = genai.Client(
            api_key=api_key,
            http_options=gemini_http_options(),
        )
        response = client.models.generate_content(
            model=self.model_name,
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        data = json.loads(response.text)
        idx = data.get("selected_index")
        if not isinstance(idx, int) or isinstance(idx, bool) or not (-1 <= idx < len(detections)):
            raise ValueError(f"Invalid disambiguation index: {idx!r}")
        return idx
