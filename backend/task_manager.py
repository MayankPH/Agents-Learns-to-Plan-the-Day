import json
import os
import uuid
from datetime import datetime

class TaskManager:
    def __init__(self, file_path="backend/tasks.json"):
        self.file_path = file_path
        self.tasks = self.load_tasks()

    def load_tasks(self):
        if not os.path.exists(self.file_path):
            return []
        try:
            with open(self.file_path, "r") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return []

    def save_tasks(self):
        os.makedirs(os.path.dirname(self.file_path), exist_ok=True)
        with open(self.file_path, "w") as f:
            json.dump(self.tasks, f, indent=4)

    def add_task(self, name, priority, duration, deadline, category):
        task = {
            "id": str(uuid.uuid4()),
            "name": name,
            "priority": priority,
            "duration": duration,
            "deadline": deadline if deadline else None,
            "status": "pending",
            "category": category,
            "created_at": datetime.utcnow().isoformat()
        }
        self.tasks.append(task)
        self.save_tasks()
        return task

    def get_task(self, task_id):
        for t in self.tasks:
            if t["id"] == task_id:
                return t
        return None

    def complete_task(self, task_id):
        task = self.get_task(task_id)
        if task:
            task["status"] = "completed"
            self.save_tasks()
        return task

    def miss_task(self, task_id):
        task = self.get_task(task_id)
        if task:
            task["status"] = "missed"
            self.save_tasks()
        return task

    def get_pending_tasks(self):
        return [t for t in self.tasks if t["status"] == "pending"]

    def get_all_tasks(self):
        return self.tasks

    def delete_task(self, task_id):
        self.tasks = [t for t in self.tasks if t["id"] != task_id]
        self.save_tasks()

    def reset_day(self):
        for t in self.tasks:
            t["status"] = "pending"
        self.save_tasks()
