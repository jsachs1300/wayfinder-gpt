from __future__ import annotations

import re
from typing import List


class IntentClassifier:
    """Pluggable heuristic intent classifier.

    This placeholder uses simple keyword matching but the interface supports
    swapping in a learned classifier later.
    """

    def __init__(self) -> None:
        self.intent_keywords = {
            "code_review": ["code", "function", "bug", "pull request"],
            "legal": ["contract", "law", "legal", "agreement"],
            "summarization": ["summarize", "tl;dr", "condense"],
            "reasoning": ["explain", "why", "how", "analysis"],
        }

    def classify(self, text: str) -> str:
        lowered = text.lower()
        for intent, keywords in self.intent_keywords.items():
            if any(re.search(rf"\b{keyword}\b", lowered) for keyword in keywords):
                return intent
        return "general"

    def available_intents(self) -> List[str]:
        return list(self.intent_keywords.keys()) + ["general"]

