"""Command-line entry point."""
import argparse
import json
import os
from pathlib import Path

from . import __version__
from .agent import AgentRuntime
from .audit import AuditLog
from .executor import ToolExecutor
from .feedback import FeedbackStore
from .knowledge import KnowledgeStore
from .models import ActionRequest
from .ollama import ModelConnectionError, OllamaClient
from .policy import SafetyController
from .profile import ProfileStore
from .skills import SkillRegistry, load_manifest
from .tasks import TaskStore


def _default_roots() -> list[str]:
    home = Path.home()
    return [str(p) for p in (home / "Documents", home / "Desktop") if p.exists()]


def main() -> None:
    parser = argparse.ArgumentParser(prog="wserf", description="Wserf AI Assistant local runtime")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Show local runtime status")
    sub.add_parser("chat", help="Start a local model conversation")
    sub.add_parser("tasks", help="Show recent task history")
    feedback_cmd = sub.add_parser("feedback", help="Manage opt-in improvement examples")
    feedback_sub = feedback_cmd.add_subparsers(dest="feedback_action", required=True)
    feedback_add = feedback_sub.add_parser("add")
    feedback_add.add_argument("--prompt", required=True)
    feedback_add.add_argument("--correction", required=True)
    feedback_add.add_argument("--consent", action="store_true")
    feedback_sub.add_parser("list")
    feedback_approve = feedback_sub.add_parser("approve")
    feedback_approve.add_argument("id")
    feedback_reject = feedback_sub.add_parser("reject")
    feedback_reject.add_argument("id")
    feedback_sub.add_parser("export")

    skills_cmd = sub.add_parser("skills", help="Inspect declarative skills")
    skills_sub = skills_cmd.add_subparsers(dest="skills_action", required=True)
    skills_sub.add_parser("list")
    skills_validate = skills_sub.add_parser("validate")
    skills_validate.add_argument("path")
    profile_cmd = sub.add_parser("profile", help="Manage explicitly saved local preferences")
    profile_sub = profile_cmd.add_subparsers(dest="profile_action", required=True)
    profile_sub.add_parser("show")
    profile_set = profile_sub.add_parser("set")
    profile_set.add_argument("key")
    profile_set.add_argument("value")
    profile_delete = profile_sub.add_parser("delete")
    profile_delete.add_argument("key")
    ingest = sub.add_parser("ingest", help="Index a selected UTF-8 document from Documents or Desktop")
    ingest.add_argument("path")
    listing = sub.add_parser("list", help="List a directory inside an allowed read root")
    listing.add_argument("path")
    reading = sub.add_parser("read", help="Read a UTF-8 text file inside an allowed read root")
    reading.add_argument("path")
    args = parser.parse_args()

    data_dir = Path(os.environ.get("WSERF_DATA_DIR", Path.home() / ".wserf-ai"))
    roots = _default_roots()
    audit = AuditLog(data_dir / "audit.jsonl")

    if args.command == "status":
        client = OllamaClient()
        print(json.dumps({
            "name": "Wserf AI Assistant",
            "version": __version__,
            "python": os.sys.version.split()[0],
            "platform": os.name,
            "model": client.model,
            "ollama_available": client.is_available(),
            "allowed_read_roots": roots,
            "write_access": False,
            "arbitrary_shell": False,
            "safety": "deny-by-default",
        }, ensure_ascii=False, indent=2))
        return

    if args.command == "feedback":
        store = FeedbackStore(data_dir / "feedback.sqlite3")
        if args.feedback_action == "add":
            try:
                item_id = store.add(args.prompt, args.correction, consent=args.consent)
            except (ValueError, PermissionError) as exc:
                print("Пример не сохранён: " + str(exc))
                raise SystemExit(2) from exc
            print("Добавлен пример на проверку: " + item_id)
        elif args.feedback_action == "approve":
            store.review(args.id, approve=True)
            print("Пример одобрен.")
        elif args.feedback_action == "reject":
            store.review(args.id, approve=False)
            print("Пример отклонён.")
        elif args.feedback_action == "export":
            destination = data_dir / "staging" / "approved-feedback.jsonl"
            count = store.export_approved(destination)
            print(json.dumps({"exported": count, "path": str(destination)}, ensure_ascii=False))
        else:
            print(json.dumps(store.list_items(), ensure_ascii=False, indent=2))
        return

    if args.command == "skills":
        if args.skills_action == "list":
            print(json.dumps(SkillRegistry().list_builtin(), ensure_ascii=False, indent=2))
        else:
            print(json.dumps(load_manifest(args.path), ensure_ascii=False, indent=2))
        return

    if args.command == "tasks":
        print(json.dumps(TaskStore(data_dir / "tasks.sqlite3").recent(), ensure_ascii=False, indent=2))
        return

    if args.command == "profile":
        store = ProfileStore(data_dir / "profile.sqlite3")
        if args.profile_action == "set":
            store.set(args.key, args.value)
            print("Предпочтение сохранено локально.")
        elif args.profile_action == "delete":
            print("Удалено." if store.delete(args.key) else "Такого ключа нет.")
        else:
            print(json.dumps(store.get_all(), ensure_ascii=False, indent=2))
        return

    if args.command == "ingest":
        try:
            count = KnowledgeStore(data_dir / "knowledge.sqlite3").ingest_file(args.path, roots)
        except (OSError, UnicodeError, ValueError, PermissionError) as exc:
            print("Не удалось добавить документ: " + str(exc))
            raise SystemExit(2) from exc
        print(f"Добавлено фрагментов: {count}")
        return

    if args.command == "chat":
        runtime = AgentRuntime(knowledge=KnowledgeStore(data_dir / "knowledge.sqlite3"), profile=ProfileStore(data_dir / "profile.sqlite3"), executor=ToolExecutor(SafetyController(allowed_read_roots=roots), audit), allowed_roots=roots, tasks=TaskStore(data_dir / "tasks.sqlite3"))
        print("Wserf AI Assistant · локальный режим")
        print("Команда выхода: /exit")
        while True:
            try:
                user_text = input("\nТы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nЗавершение диалога.")
                break
            if user_text.casefold() in {"/exit", "/quit"}:
                break
            try:
                print("\nWserf: " + runtime.respond(user_text))
            except ModelConnectionError as exc:
                print("\nНе удалось подключиться к локальной модели: " + str(exc))
                print("Проверь, что Ollama запущена и выбранная модель загружена.")
        return

    executor = ToolExecutor(SafetyController(allowed_read_roots=roots), audit)
    operation = "list_dir" if args.command == "list" else "read_text"
    result = executor.execute(ActionRequest("filesystem", operation, args.path))
    print(json.dumps({"ok": result.ok, "message": result.message, "data": result.data}, ensure_ascii=False, indent=2))
    if not result.ok:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
