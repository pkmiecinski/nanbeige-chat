"""Conversation history management."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


Role = Literal["system", "user", "assistant"]


@dataclass
class Message:
    """A single message in the conversation."""

    role: Role
    content: str
    timestamp: float = field(default_factory=time.time)
    thinking: str | None = None  # For reasoning/thinking content


@dataclass
class Conversation:
    """Manages conversation history with serialization support."""

    messages: list[Message] = field(default_factory=list)
    title: str = "New Chat"
    created_at: float = field(default_factory=time.time)

    def add_message(self, role: Role, content: str, thinking: str | None = None) -> Message:
        """Add a message to the conversation."""
        msg = Message(role=role, content=content, thinking=thinking)
        self.messages.append(msg)
        return msg

    def get_chat_messages(
        self, system_prompt: str, max_turns: int = 50
    ) -> list[dict[str, str]]:
        """Get messages formatted for the model's chat template.

        Returns the system prompt + last N turns of conversation.
        """
        chat_messages: list[dict[str, str]] = []

        if system_prompt:
            chat_messages.append({"role": "system", "content": system_prompt})

        # Filter to user/assistant messages only
        conversation_msgs = [
            m for m in self.messages if m.role in ("user", "assistant")
        ]

        # Keep last max_turns * 2 messages (each turn = user + assistant)
        if len(conversation_msgs) > max_turns * 2:
            conversation_msgs = conversation_msgs[-(max_turns * 2):]

        for msg in conversation_msgs:
            chat_messages.append({"role": msg.role, "content": msg.content})

        return chat_messages

    def clear(self) -> None:
        """Clear conversation history."""
        self.messages.clear()

    @property
    def turn_count(self) -> int:
        """Number of complete turns (user + assistant pairs)."""
        user_msgs = sum(1 for m in self.messages if m.role == "user")
        return user_msgs

    def save(self, path: Path) -> None:
        """Save conversation to JSON file."""
        data = {
            "title": self.title,
            "created_at": self.created_at,
            "messages": [
                {
                    "role": m.role,
                    "content": m.content,
                    "timestamp": m.timestamp,
                    "thinking": m.thinking,
                }
                for m in self.messages
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path: Path) -> Conversation:
        """Load conversation from JSON file."""
        data = json.loads(path.read_text())
        conv = cls(title=data["title"], created_at=data["created_at"])
        for m in data["messages"]:
            conv.messages.append(
                Message(
                    role=m["role"],
                    content=m["content"],
                    timestamp=m["timestamp"],
                    thinking=m.get("thinking"),
                )
            )
        return conv
