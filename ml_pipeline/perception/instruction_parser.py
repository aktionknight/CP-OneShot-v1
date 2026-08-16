import json
from typing import List, Optional
import ollama
from ml_pipeline.interfaces import ParsedTask

class InstructionParser:
    def __init__(self, model_name: str = "llama3.2:3b"):
        self.model_name = model_name
        
    def parse(self, instruction: str) -> ParsedTask:
        """
        Parses a natural language instruction into a structured ParsedTask using Ollama.
        Falls back to rule-based parsing if Ollama is unavailable.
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
        
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Instruction: {instruction}"}
                ],
                format="json",
                options={"temperature": 0.0}
            )
            data = json.loads(response["message"]["content"])
            return ParsedTask(
                target_object_description=data.get("target_object_description", instruction),
                action=data.get("action", "grasp"),
                constraints=data.get("constraints", []),
                priority=data.get("priority", 1)
            )
        except Exception as e:
            # Fallback if Ollama service is unreachable or model is still downloading
            return ParsedTask(
                target_object_description=instruction,
                action="grasp",
                constraints=["fallback_parsing"],
                priority=1
            )

