"""Strict parser for model-proposed, read-only tool requests."""
import json
from dataclasses import dataclass

@dataclass(frozen=True)
class PlannedToolCall:
    tool: str
    operation: str
    target: str | None

@dataclass(frozen=True)
class PlannerOutput:
    kind: str
    content: str = ""
    tool_call: PlannedToolCall | None = None

def parse_planner_output(raw: str) -> PlannerOutput:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return PlannerOutput("message", content=raw)
    if not isinstance(data, dict) or not isinstance(data.get("type"), str):
        return PlannerOutput("message", content=raw)
    if data["type"] == "message":
        if set(data) != {"type", "content"} or not isinstance(data["content"], str):
            return PlannerOutput("message", content="Не удалось разобрать ответ модели.")
        return PlannerOutput("message", content=data["content"])
    if data["type"] == "tool_call":
        if set(data) != {"type", "tool", "operation", "target"}:
            return PlannerOutput("message", content="Модель предложила некорректный формат действия.")
        if data["tool"] == "filesystem" and data["operation"] in {"list_dir", "read_text"}:
            if not isinstance(data["target"], str) or not data["target"].strip():
                return PlannerOutput("message", content="В запросе действия отсутствует путь.")
            return PlannerOutput("tool_call", tool_call=PlannedToolCall(data["tool"], data["operation"], data["target"]))
        if data["tool"] == "windows" and data["operation"] == "list_windows" and data["target"] is None:
            return PlannerOutput("tool_call", tool_call=PlannedToolCall(data["tool"], data["operation"], None))
        return PlannerOutput("message", content="Запрошенный инструмент или операция не поддерживаются.")
    return PlannerOutput("message", content="Неизвестный тип ответа модели.")

def encode_tool_result(ok: bool, message: str, data: dict) -> str:
    safe_data = dict(data)
    if isinstance(safe_data.get("content"), str) and len(safe_data["content"]) > 12000:
        safe_data["content"] = safe_data["content"][:12000] + "\\n[Текст сокращён для контекста модели.]"
    return json.dumps({"ok": ok, "message": message, "data": safe_data}, ensure_ascii=False)
