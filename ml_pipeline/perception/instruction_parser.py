from typing import List
from ml_pipeline.interfaces import ParsedTask

class InstructionParser:
    def __init__(self, model_name: str = "dummy_llm"):
        self.model_name = model_name
        
    def parse(self, instruction: str) -> ParsedTask:
        """
        Parses a natural language instruction into a structured ParsedTask.
        """
        # Dummy implementation
        return ParsedTask(
            target_object_description=instruction,
            action="grasp",
            constraints=["avoid collision"],
            priority=1
        )
