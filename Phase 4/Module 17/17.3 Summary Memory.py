import os
from anthropic import Anthropic
from dotenv import load_dotenv
import contextlib, importlib.util, io
from pathlib import Path as _Path
_spec172 = importlib.util.spec_from_file_location("m17_2", _Path(__file__).with_name("17.2 Window Memory.py"))
_mod172 = importlib.util.module_from_spec(_spec172)
with contextlib.redirect_stdout(io.StringIO()):
    _spec172.loader.exec_module(_mod172)
Message = _mod172.Message
load_dotenv()
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """
    def __init__(self, max_recent_turns: int = 6, summary_model: str = "claude-haiku-4-5"):
        self.max_recent     = max_recent_turns
        self.summary_model  = summary_model
        self._recent:  list[Message]   = []
        self._summary: str             = ""
    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)
    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}:{m.content}" for m in messages
        )
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).Preserve key facts, decisions, and user preferences. Omit pleasantries.{f"Previous summary:{self._summary}" if self._summary else ""}Conversation segment:{formatted}"""
        response = client.messages.create(
            model=self.summary_model,
            max_tokens=256,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.content[0].text.strip()
    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})
        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result
    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars":   len(self._summary),
            "has_summary":     bool(self._summary),
        }
