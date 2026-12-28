"""In-memory message bus shared by the autonomous agents."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass
class AgentMessage:
    message_id: str
    round_number: int
    sender: str
    recipient: str
    message_type: str
    subject: str
    payload: dict[str, Any]
    created_at: str


class MessageBus:
    def __init__(self) -> None:
        self._messages: list[AgentMessage] = []

    def send(
        self,
        sender: str,
        recipient: str,
        message_type: str,
        subject: str,
        payload: dict[str, Any],
        round_number: int = 1,
    ) -> AgentMessage:
        message = AgentMessage(
            message_id=str(uuid4()),
            round_number=round_number,
            sender=sender,
            recipient=recipient,
            message_type=message_type,
            subject=subject,
            payload=payload,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._messages.append(message)
        return message

    def inbox(self, agent: str) -> list[AgentMessage]:
        return [
            message for message in self._messages
            if message.recipient in {agent, "all"}
        ]

    def history(self) -> list[dict[str, Any]]:
        return [asdict(message) for message in self._messages]
