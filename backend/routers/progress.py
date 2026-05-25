import json
import os
from datetime import datetime
from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()

PROGRESS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "progress.json")


def _ensure_data_dir():
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)


def _load_progress() -> dict:
    _ensure_data_dir()
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return json.load(f)
    return {"solved": {}}


def _save_progress(data: dict):
    _ensure_data_dir()
    with open(PROGRESS_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


class SolveRecord(BaseModel):
    problem_id: str


@router.get("/")
def get_progress():
    """获取所有通过记录"""
    return _load_progress()


@router.post("/solve")
def mark_solved(record: SolveRecord):
    """标记题目已通过"""
    progress = _load_progress()
    progress["solved"][record.problem_id] = {
        "solved_at": datetime.now().isoformat(),
        "attempts": progress["solved"].get(record.problem_id, {}).get("attempts", 0) + 1,
    }
    _save_progress(progress)
    return {"status": "ok"}


@router.delete("/solve/{problem_id}")
def unmark_solved(problem_id: str):
    """取消标记"""
    progress = _load_progress()
    if problem_id in progress["solved"]:
        del progress["solved"][problem_id]
        _save_progress(progress)
    return {"status": "ok"}
