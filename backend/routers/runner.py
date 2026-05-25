import subprocess
import sys
import tempfile
import os
import json
import textwrap
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from problem_bank import PROBLEMS

router = APIRouter()


class RunRequest(BaseModel):
    problem_id: str
    code: str


class RunResult(BaseModel):
    success: bool
    results: list
    all_passed: bool
    error: str = None


@router.post("/", response_model=RunResult)
def run_code(req: RunRequest):
    """执行用户代码并验证测试用例"""
    problem = None
    for p in PROBLEMS:
        if p["id"] == req.problem_id:
            problem = p
            break
    if not problem:
        raise HTTPException(status_code=404, detail="Problem not found")

    test_cases = problem["test_cases"]
    results = []

    for i, tc in enumerate(test_cases):
        # 构建执行脚本
        exec_code = _build_exec_script(req.code, problem, tc, i)

        try:
            result = _execute_code(exec_code)
            results.append(result)
        except Exception as e:
            results.append({
                "test_case": i + 1,
                "passed": False,
                "error": str(e),
                "output": "",
                "expected": tc.get("expected_description", ""),
            })

    all_passed = all(r["passed"] for r in results)
    return RunResult(success=True, results=results, all_passed=all_passed)


def _build_exec_script(user_code: str, problem: dict, test_case: dict, index: int) -> str:
    """构建完整的执行脚本"""
    validation_code = textwrap.indent(test_case["validation"].strip(), "    ")
    input_code = test_case["input"]

    script = f"""
import sys
import json
import numpy as np
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    pass

# ===== 用户代码 =====
{user_code}

# ===== 测试输入 =====
{input_code}

# ===== 验证逻辑 =====
try:
{validation_code}
    print(json.dumps({{"passed": True, "output": "通过"}}))
except AssertionError as e:
    print(json.dumps({{"passed": False, "output": str(e) if str(e) else "断言失败"}}))
except Exception as e:
    print(json.dumps({{"passed": False, "output": f"验证错误: {{str(e)}}"}}))
"""
    return script


def _execute_code(code: str) -> dict:
    """在子进程中执行代码"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(code)
        f.flush()
        tmp_path = f.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "PYTHONPATH": ""},
        )

        if result.returncode != 0:
            error_msg = result.stderr.strip()
            # 提取最后的错误信息
            lines = error_msg.split('\n')
            short_error = lines[-1] if lines else error_msg
            return {
                "passed": False,
                "error": short_error,
                "output": error_msg[-500:] if len(error_msg) > 500 else error_msg,
                "expected": "",
            }

        stdout = result.stdout.strip()
        if stdout:
            # 取最后一行 JSON
            last_line = stdout.strip().split('\n')[-1]
            try:
                parsed = json.loads(last_line)
                return {
                    "passed": parsed.get("passed", False),
                    "output": parsed.get("output", ""),
                    "error": "",
                    "expected": "",
                }
            except json.JSONDecodeError:
                return {"passed": False, "output": stdout[:500], "error": "输出解析失败", "expected": ""}

        return {"passed": False, "output": "", "error": "无输出", "expected": ""}

    except subprocess.TimeoutExpired:
        return {"passed": False, "output": "", "error": "执行超时 (30s)", "expected": ""}
    finally:
        os.unlink(tmp_path)
