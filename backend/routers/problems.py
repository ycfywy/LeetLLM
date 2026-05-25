from fastapi import APIRouter, HTTPException
from problem_bank import PROBLEMS

router = APIRouter()


@router.get("/")
def list_problems(category: str = None, difficulty: str = None):
    """获取题目列表，支持按分类和难度筛选"""
    results = PROBLEMS
    if category:
        results = [p for p in results if p["category"] == category]
    if difficulty:
        results = [p for p in results if p["difficulty"] == difficulty]
    # 返回列表时不包含测试用例详情
    return [
        {
            "id": p["id"],
            "title": p["title"],
            "category": p["category"],
            "difficulty": p["difficulty"],
            "tags": p["tags"],
        }
        for p in results
    ]


@router.get("/categories")
def list_categories():
    """获取所有分类"""
    categories = list(set(p["category"] for p in PROBLEMS))
    categories.sort()
    return categories


@router.get("/{problem_id}")
def get_problem(problem_id: str):
    """获取单个题目详情"""
    for p in PROBLEMS:
        if p["id"] == problem_id:
            # 返回题目但隐藏测试用例的期望输出
            result = {**p}
            result["test_cases"] = [
                {"input": tc["input"], "description": tc.get("description", "")}
                for tc in p["test_cases"]
            ]
            return result
    raise HTTPException(status_code=404, detail="Problem not found")
