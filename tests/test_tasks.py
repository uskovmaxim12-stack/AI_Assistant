import pytest
from wserf_ai.tasks import TaskStore

def test_task_state_machine_and_persistence(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite3")
    task_id = store.create("List my documents")
    store.transition(task_id, "planned")
    step_id = store.add_step(task_id, "filesystem", "list_dir", "C:/Documents")
    store.transition(task_id, "running")
    store.finish_step(step_id, True, {"count": 3})
    store.transition(task_id, "verifying")
    store.transition(task_id, "completed")
    assert TaskStore(tmp_path / "tasks.sqlite3").recent()[0]["state"] == "completed"

def test_rejects_invalid_transition(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite3")
    task_id = store.create("Invalid shortcut")
    with pytest.raises(ValueError):
        store.transition(task_id, "completed")

def test_steps_only_added_after_planning(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite3")
    task_id = store.create("Task")
    with pytest.raises(ValueError):
        store.add_step(task_id, "filesystem", "list_dir", "C:/Documents")
