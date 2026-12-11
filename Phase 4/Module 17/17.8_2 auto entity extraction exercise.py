"""Module 17 Exercise 2: Automatic entity extraction in conversation loop."""

import json
import os
from dataclasses import dataclass, field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)


class EntityMemory:
    def __init__(self):
        self.entities: dict[str, Entity] = {}

    def extract_and_update(self, exchange_text: str) -> list[str]:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=256,
            messages=[
                {"role": "system", "content": 'Extract entities. Return JSON {"entities": [{"name": str, "type": str, "attributes": dict}]}'},
                {"role": "user", "content": exchange_text},
            ],
        )
        try:
            data = json.loads(resp.choices[0].message.content)
        except Exception:
            data = {"entities": []}
        updated = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue
            if name in self.entities:
                self.entities[name].attributes.update(raw.get("attributes", {}))
            else:
                self.entities[name] = Entity(name, raw.get("type", "CONCEPT"), raw.get("attributes", {}))
            updated.append(name)
        return updated

    def system_context(self) -> str:
        if not self.entities:
            return ""
        lines = ["Known entities:"]
        for e in self.entities.values():
            attrs = ", ".join(f"{k}={v}" for k, v in e.attributes.items())
            lines.append(f"  - {e.name} ({e.type}): {attrs}")
        return "\n".join(lines)


if __name__ == "__main__":
    em = EntityMemory()
    exchanges = [
        ("Alice Chen is our ML engineer working with Claude.", "Got it, Alice Chen uses Claude for generation."),
        ("Our startup DataFlow AI has 12 engineers.", "DataFlow AI sounds focused on enterprise RAG."),
    ]
    for turn, (u, a) in enumerate(exchanges, 1):
        updated = em.extract_and_update(f"USER: {u}\nASSISTANT: {a}")
        print(f"Turn {turn} updated: {updated}")
        print(em.system_context())
