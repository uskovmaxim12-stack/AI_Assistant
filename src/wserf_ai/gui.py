"""Native dark Windows desktop interface for Wserf AI Assistant."""
from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import threading
from urllib.request import Request, urlopen
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from .agent import AgentRuntime
from .audit import AuditLog
from .executor import ToolExecutor
from .knowledge import KnowledgeStore
from .ollama import OllamaClient
from .policy import SafetyController
from .profile import ProfileStore
from .tasks import TaskStore


BG = "#0b0f12"
PANEL = "#12191e"
PANEL_ALT = "#182229"
TEXT = "#edf3f5"
MUTED = "#91a0a8"
ACCENT = "#42c7b5"
USER_BUBBLE = "#173b3a"
AI_BUBBLE = "#182229"
ERROR = "#e08a78"


def default_roots() -> list[str]:
    home = Path.home()
    return [str(path) for path in (home / "Documents", home / "Desktop") if path.exists()]


class WserfApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Wserf AI Assistant")
        self.root.geometry("1120x760")
        self.root.minsize(860, 600)
        self.root.configure(bg=BG)
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.roots = default_roots()
        self.data_dir = Path(os.environ.get("WSERF_DATA_DIR", Path.home() / ".wserf-ai"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.audit = AuditLog(self.data_dir / "audit.jsonl")
        self.knowledge = KnowledgeStore(self.data_dir / "knowledge.sqlite3")
        self.profile = ProfileStore(self.data_dir / "profile.sqlite3")
        self.tasks = TaskStore(self.data_dir / "tasks.sqlite3")
        self.client = OllamaClient()
        executor = ToolExecutor(SafetyController(allowed_read_roots=self.roots), self.audit)
        self.runtime = AgentRuntime(
            client=self.client,
            knowledge=self.knowledge,
            profile=self.profile,
            executor=executor,
            allowed_roots=self.roots,
            tasks=self.tasks,
        )

        self._styles()
        self._layout()
        self._add_message("assistant", "Привет! Я Wserf AI Assistant. Работаю локально. Могу отвечать на вопросы, искать по добавленным документам, читать разрешённые файлы и просматривать открытые окна Windows.")
        self.root.after(100, self._drain_events)
        threading.Thread(target=self._check_model, daemon=True).start()

    def _styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Wserf.TFrame", background=BG)
        style.configure("Sidebar.TFrame", background=PANEL)
        style.configure("Wserf.TButton", background=PANEL_ALT, foreground=TEXT, borderwidth=0, padding=(12, 10), font=("Segoe UI", 10))
        style.map("Wserf.TButton", background=[("active", "#24333a")])
        style.configure("Send.TButton", background=ACCENT, foreground="#071311", borderwidth=0, padding=(18, 12), font=("Segoe UI Semibold", 10))
        style.map("Send.TButton", background=[("active", "#65d9c9"), ("disabled", "#355c57")])

    def _layout(self):
        shell = ttk.Frame(self.root, style="Wserf.TFrame")
        shell.pack(fill="both", expand=True)

        sidebar = ttk.Frame(shell, style="Sidebar.TFrame", width=235)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Label(sidebar, text="wserf", bg=PANEL, fg=TEXT, font=("Segoe UI Semibold", 25))
        brand.pack(anchor="w", padx=22, pady=(24, 0))
        tk.Label(sidebar, text="AI ASSISTANT", bg=PANEL, fg=ACCENT, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=24, pady=(0, 28))

        for label, command in [
            ("＋   Новый диалог", self._new_chat),
            ("▤   Добавить знания", self._ingest),
            ("◉   Память", self._manage_profile),
            ("◷   История задач", self._show_tasks),
            ("↻   Обновить приложение", self._update_app),
        ]:
            ttk.Button(sidebar, text=label, command=command, style="Wserf.TButton").pack(fill="x", padx=12, pady=4)

        spacer = tk.Frame(sidebar, bg=PANEL)
        spacer.pack(fill="both", expand=True)
        self.status_label = tk.Label(sidebar, text="●  Проверяю локальную модель…", bg=PANEL, fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.status_label.pack(fill="x", padx=18, pady=(0, 8))
        tk.Label(sidebar, text="Локальный режим · без облачного API", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=190, justify="left").pack(anchor="w", padx=18, pady=(0, 20))

        main = ttk.Frame(shell, style="Wserf.TFrame")
        main.pack(side="left", fill="both", expand=True)

        header = tk.Frame(main, bg=BG, height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(header, text="Wserf AI Assistant", bg=BG, fg=TEXT, font=("Segoe UI Semibold", 16)).pack(anchor="w", padx=28, pady=(16, 0))
        tk.Label(header, text="Личный интеллект · знания · навыки", bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=29, pady=(2, 0))
        tk.Frame(main, bg="#202a30", height=1).pack(fill="x")

        chat_area = tk.Frame(main, bg=BG)
        chat_area.pack(fill="both", expand=True, padx=22, pady=(16, 8))
        self.canvas = tk.Canvas(chat_area, bg=BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(chat_area, orient="vertical", command=self.canvas.yview)
        self.messages_frame = tk.Frame(self.canvas, bg=BG)
        self.messages_frame.bind("<Configure>", lambda _: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas_window = self.canvas.create_window((0, 0), window=self.messages_frame, anchor="nw")
        self.canvas.bind("<Configure>", lambda event: self.canvas.itemconfigure(self.canvas_window, width=event.width))
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        composer = tk.Frame(main, bg=PANEL, padx=12, pady=10)
        composer.pack(fill="x", padx=22, pady=(0, 18))
        self.input = tk.Text(composer, height=3, wrap="word", bg=PANEL, fg=TEXT, insertbackground=TEXT, relief="flat", bd=0, font=("Segoe UI", 11), padx=10, pady=8)
        self.input.pack(side="left", fill="both", expand=True)
        self.input.insert("1.0", "Напиши сообщение…")
        self.input.configure(fg=MUTED)
        self.input.bind("<FocusIn>", self._clear_placeholder)
        self.input.bind("<Return>", self._enter_send)
        self.send_button = ttk.Button(composer, text="Отправить", command=self._send, style="Send.TButton")
        self.send_button.pack(side="right", padx=(10, 0), fill="y")

    def _clear_placeholder(self, _event=None):
        if self.input.get("1.0", "end-1c") == "Напиши сообщение…":
            self.input.delete("1.0", "end")
            self.input.configure(fg=TEXT)

    def _enter_send(self, event):
        if not (event.state & 0x0001):
            self._send()
            return "break"
        return None

    def _add_message(self, role: str, text: str, is_error: bool = False):
        outer = tk.Frame(self.messages_frame, bg=BG)
        outer.pack(fill="x", pady=7, padx=8)
        mine = role == "user"
        card_bg = USER_BUBBLE if mine else AI_BUBBLE
        anchor = "e" if mine else "w"
        bubble = tk.Frame(outer, bg=card_bg, padx=14, pady=10)
        bubble.pack(anchor=anchor, padx=(80, 0) if mine else (0, 80))
        label_color = ERROR if is_error else TEXT
        tk.Label(bubble, text="Ты" if mine else "Wserf", bg=card_bg, fg=ACCENT if not mine else "#8ed9ce", font=("Segoe UI Semibold", 9)).pack(anchor="w")
        tk.Label(bubble, text=text, bg=card_bg, fg=label_color, font=("Segoe UI", 10), justify="left", wraplength=max(280, min(650, self.canvas.winfo_width() - 170)), anchor="w").pack(anchor="w", pady=(4, 0))
        self.root.after(50, lambda: self.canvas.yview_moveto(1.0))

    def _send(self):
        if self.busy:
            return
        text = self.input.get("1.0", "end-1c").strip()
        if not text or text == "Напиши сообщение…":
            return
        self.input.delete("1.0", "end")
        self.input.configure(fg=TEXT)
        self._add_message("user", text)
        self._set_busy(True)
        threading.Thread(target=self._respond_worker, args=(text,), daemon=True).start()

    def _respond_worker(self, text: str):
        try:
            self.events.put(("answer", self.runtime.respond(text)))
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def _check_model(self):
        self.events.put(("status", self.client.is_available()))

    def _drain_events(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if kind == "answer":
                    self._add_message("assistant", payload)
                    self._set_busy(False)
                elif kind == "error":
                    self._add_message("assistant", "Не удалось связаться с локальной моделью: " + payload, True)
                    self._set_busy(False)
                elif kind == "status":
                    self.status_label.configure(
                        text="●  Модель подключена" if payload else "●  Ollama не запущена",
                        fg=ACCENT if payload else ERROR,
                    )
                elif kind == "ingested":
                    self._add_message("assistant", f"Документ добавлен в базу знаний. Фрагментов: {payload}")
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.root.after(100, self._drain_events)

    def _set_busy(self, busy: bool):
        self.busy = busy
        self.send_button.configure(state="disabled" if busy else "normal")

    def _new_chat(self):
        if self.busy:
            return
        for child in self.messages_frame.winfo_children():
            child.destroy()
        self.runtime.messages = [self.runtime.messages[0]]
        self._add_message("assistant", "Новый диалог начат. Память профиля и база знаний сохранены.")

    def _ingest(self):
        if self.busy:
            return
        initial = self.roots[0] if self.roots else str(Path.home())
        path = filedialog.askopenfilename(
            title="Выбери текстовый документ",
            initialdir=initial,
            filetypes=[("Текстовые файлы", "*.txt *.md *.csv *.json"), ("Все файлы", "*.*")],
        )
        if not path:
            return
        self._set_busy(True)
        def worker():
            try:
                count = self.knowledge.ingest_file(path, self.roots)
                self.events.put(("ingested", count))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def _manage_profile(self):
        action = messagebox.askyesnocancel("Память Wserf", "Да — добавить или обновить предпочтение. Нет — посмотреть сохранённое. Отмена — закрыть.")
        if action is None:
            return
        if action:
            key = simpledialog.askstring("Память", "Название предпочтения (например, preferred_language):", parent=self.root)
            if not key:
                return
            value = simpledialog.askstring("Память", "Значение:", parent=self.root)
            if value is None:
                return
            try:
                self.profile.set(key, value)
                messagebox.showinfo("Память", "Предпочтение сохранено локально.")
            except ValueError as exc:
                messagebox.showerror("Память", str(exc))
        else:
            entries = self.profile.get_all()
            if not entries:
                messagebox.showinfo("Память", "Пока нет сохранённых предпочтений.")
                return
            listing = "\n".join(f"{item['key']}: {item['value']}" for item in entries)
            key = simpledialog.askstring("Память", "Сохранённые данные:\n" + listing + "\n\nВведи ключ, который нужно удалить, или оставь пустым:", parent=self.root)
            if key:
                self.profile.delete(key)

    def _update_app(self):
        if self.busy:
            return
        if not messagebox.askyesno("Обновление", "Скачать последнюю версию Wserf AI Assistant? Приложение закроется и запустит обновление.", parent=self.root):
            return
        if os.name != "nt":
            messagebox.showerror("Обновление", "Автоматическое обновление сейчас поддерживается только на Windows.")
            return
        url = "https://raw.githubusercontent.com/uskovmaxim12-stack/AI_Assistant/main/scripts/bootstrap.ps1"
        try:
            request = Request(url, headers={"User-Agent": "Wserf-AI-Updater"})
            with urlopen(request, timeout=20) as response:
                script = response.read()
            if b"$ErrorActionPreference" not in script or len(script) > 100_000:
                raise ValueError("Downloaded updater did not pass basic validation.")
            script_path = Path(tempfile.gettempdir()) / "wserf-ai-bootstrap.ps1"
            script_path.write_bytes(script)
            subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script_path)],
                creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            )
            self.root.destroy()
        except Exception as exc:
            messagebox.showerror("Обновление", "Не удалось запустить обновление: " + str(exc), parent=self.root)

    def _show_tasks(self):
        entries = self.tasks.recent(15)
        if not entries:
            messagebox.showinfo("История задач", "Пока нет выполненных задач.")
            return
        lines = [f"{item['state'].upper()} · {item['goal']}" for item in entries]
        messagebox.showinfo("История задач", "\n\n".join(lines))


def main():
    root = tk.Tk()
    WserfApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
