#!/usr/bin/env python3
"""
Phase5 真实 Qwen Function Calling 联调验收脚本。
生成 docs/Phase5_Qwen_Real_Verification_Report.md
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

_TA_ROOT = Path(__file__).resolve().parent.parent
_REPO = _TA_ROOT.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from config import get_settings  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

BASE_URL = "http://127.0.0.1:8000"
REPORT_PATH = _REPO / "docs" / "Phase5_Qwen_Real_Verification_Report.md"

results: dict[str, str] = {}
details: list[str] = []
fixes: list[str] = []
tools_used_log: list[dict[str, Any]] = []


def record(name: str, passed: bool, detail: str = "") -> None:
    results[name] = "PASS" if passed else "FAIL"
    line = f"- **{name}**: {'PASS' if passed else 'FAIL'}"
    if detail:
        line += f" — {detail}"
    details.append(line)


def step1_env() -> bool:
    s = get_settings()
    key_ok = bool(s.qwen_api_key and s.qwen_api_key.strip())
    base_ok = bool(s.qwen_api_base_url)
    model_ok = bool(s.qwen_model)
    record(
        "环境变量读取",
        key_ok and base_ok and model_ok,
        f"key={'已设置' if key_ok else '缺失'}, base={s.qwen_api_base_url}, model={s.qwen_model}",
    )
    if not key_ok:
        details.append("- 缺少 **QWEN_API_KEY**（`.env` 不存在或未填写）")
    return key_ok


def step2_client_code() -> bool:
    path = _TA_ROOT / "agent" / "qwen_client.py"
    src = path.read_text(encoding="utf-8")
    bad = [
        "ChatCompletion.create",
        "openai.ChatCompletion",
        '"functions":',
        "functions=",
    ]
    found_bad = [b for b in bad if b in src]
    good = all(
        x in src
        for x in [
            "/chat/completions",
            '"tools"',
            "tool_choice",
            '"messages"',
            "httpx",
        ]
    )
    ok = not found_bad and good
    record(
        "Qwen Client 兼容格式",
        ok,
        "httpx POST /chat/completions + tools/tool_choice/messages"
        if ok
        else f"发现问题: {found_bad}",
    )
    return ok


def step2_client_network() -> bool:
    try:
        from agent.qwen_client import QwenClient, QwenClientError

        c = QwenClient(api_key="sk-test-invalid")
        c.chat_completion([{"role": "user", "content": "ping"}], tools=None)
        record("Qwen API 网络可达", False, "无效 key 未返回 401")
        return False
    except Exception as e:
        msg = str(e)
        ok = "401" in msg or "invalid_api_key" in msg or "Incorrect API key" in msg
        record("Qwen API 网络可达", ok, msg[:120] if ok else msg[:200])
        return ok


def wait_health(timeout: float = 30) -> dict | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=5)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.5)
    return None


def chat(session_id: str, message: str, timeout: float = 300) -> dict[str, Any]:
    r = httpx.post(
        f"{BASE_URL}/api/chat",
        json={"session_id": session_id, "message": message},
        timeout=timeout,
    )
    out: dict[str, Any] = {"status_code": r.status_code}
    try:
        out["body"] = r.json()
    except Exception:
        out["body"] = {"raw": r.text[:2000]}
    return out


def tools_in_workflow(workflow: list) -> set[str]:
    text = " ".join(str(x) for x in workflow)
    found = set()
    for t in (
        "predict_material",
        "design_material",
        "query_dataset",
        "suggest_experiment",
        "Prediction",
        "Design",
        "SQL",
        "实验",
    ):
        if t in text or t.lower() in text.lower():
            found.add(t)
    return found


def step4_predict() -> bool:
    resp = chat(
        "real-test-1",
        "帮我预测 Al 6%、V 4%，工艺 solution 950C 1h WQ 的强度和延伸率",
    )
    if resp["status_code"] != 200:
        record("Prediction Tool", False, f"HTTP {resp['status_code']}: {resp.get('body')}")
        return False
    body = resp["body"]
    result = body.get("result", {})
    workflow = body.get("workflow", [])
    strength = result.get("strength")
    elong = result.get("elongation")
    task_ok = result.get("task") == "prediction"
    val_ok = False
    if strength is not None and elong is not None:
        val_ok = abs(strength - 935.07) / 935.07 <= 0.05 and abs(elong - 14.28) / 14.28 <= 0.05
    summary = result.get("summary", "") or json.dumps(body, ensure_ascii=False)[:200]
    wf_ok = any("Prediction" in str(w) for w in workflow)
    ok = task_ok and val_ok and wf_ok
    record(
        "Prediction Tool",
        ok,
        f"strength={strength}, elongation={elong}, summary={summary[:80]}",
    )
    tools_used_log.append({"test": "predict", "workflow": workflow, "result": result})
    return ok


def step5_design() -> bool:
    resp = chat(
        "real-test-2",
        "帮我设计强度900MPa、延伸率15%的钛合金",
        timeout=600,
    )
    if resp["status_code"] != 200:
        record("Design Tool", False, f"HTTP {resp['status_code']}")
        return False
    body = resp["body"]
    result = body.get("result", {})
    candidates = result.get("candidates", [])
    rec = result.get("recommended_candidate")
    ok = (
        result.get("task") == "design"
        and len(candidates) == 5
        and rec is not None
        and rec.get("rank") == 1
    )
    record("Design Tool", ok, f"candidates={len(candidates)}, rec_rank={rec.get('rank') if rec else None}")
    tools_used_log.append({"test": "design", "candidates_n": len(candidates)})
    return ok


def step6_dataset() -> bool:
    resp = chat("real-test-3", "数据库里共有多少条样本")
    if resp["status_code"] != 200:
        record("Dataset Tool", False, f"HTTP {resp['status_code']}")
        return False
    result = resp["body"].get("result", {})
    total = result.get("total_samples")
    ok = result.get("task") == "query" and total is not None and total >= 0
    record("Dataset Tool", ok, f"total_samples={total}")
    return ok


def step7_experiment() -> bool:
    resp = chat(
        "real-test-4",
        "针对Ti-6Al-4V设计一个热处理实验方案",
        timeout=300,
    )
    if resp["status_code"] != 200:
        record("Experiment Tool", False, f"HTTP {resp['status_code']}")
        return False
    result = resp["body"].get("result", {})
    advice = result.get("advice", "") or ""
    keywords = ["实验", "热处理", "温度", "时间", "指标", "步骤", "目标"]
    hits = sum(1 for k in keywords if k in advice)
    ok = result.get("task") == "experiment" and len(advice) > 100 and hits >= 3
    record("Experiment Tool", ok, f"advice_len={len(advice)}, keyword_hits={hits}")
    return ok


def step8_memory() -> bool:
    chat("memory-test", "记住我关注Ti-6Al-4V")
    resp = chat(
        "memory-test",
        "帮我预测这种材料的性能，工艺 as-received",
        timeout=300,
    )
    if resp["status_code"] != 200:
        record("会话历史(多轮)", False, f"HTTP {resp['status_code']}")
        return False
    result = resp["body"].get("result", {})
    # 若理解历史，应能给出预测或追问成分；有 prediction 或 summary 含 Ti/Al/V 视为成功
    text = json.dumps(resp["body"], ensure_ascii=False)
    ok = result.get("task") == "prediction" or re.search(r"Ti|6Al|4V|铝|钒", text, re.I)
    record("会话历史(多轮)", ok, f"task={result.get('task')}")
    return ok


def db_engine():
    return create_engine(get_settings().database_url)


def step9_db_write() -> bool:
    try:
        eng = db_engine()
        with eng.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT id, user_message, LEFT(agent_response, 80) "
                    "FROM conversation_history WHERE session_id='memory-test' ORDER BY id DESC LIMIT 5"
                )
            ).fetchall()
        ok = len(rows) >= 1
        record("数据库写入", ok, f"memory-test 记录数={len(rows)}")
        return ok
    except Exception as e:
        record("数据库写入", False, str(e)[:200])
        return False


def step10_trim() -> bool:
    sid = "trim-test"
    try:
        eng = db_engine()
        for i in range(25):
            chat(sid, f"第{i+1}条测试消息，回复OK即可")
        with eng.connect() as conn:
            cnt = conn.execute(
                text(
                    "SELECT COUNT(*) FROM conversation_history WHERE session_id=:sid"
                ),
                {"sid": sid},
            ).scalar()
        ok = cnt == 20
        record("历史裁剪(20条)", ok, f"count={cnt}")
        return ok
    except Exception as e:
        record("历史裁剪(20条)", False, str(e)[:200])
        return False


def write_report(blockers: list[str]) -> None:
    qwen_conn = (
        "PASS"
        if results.get("环境变量读取") == "PASS"
        and results.get("Qwen API 网络可达") == "PASS"
        else "FAIL"
    )
    results["Qwen连接"] = qwen_conn
    lines = [
        "# Phase5 Qwen 真实联调验收报告",
        "",
        f"**生成时间**：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        "",
        "## 功能验证",
        "",
        "| 项目 | 结果 |",
        "|------|------|",
        f"| Qwen连接 | {qwen_conn} |",
        f"| Prediction Tool | {results.get('Prediction Tool', 'SKIP')} |",
        f"| Design Tool | {results.get('Design Tool', 'SKIP')} |",
        f"| Dataset Tool | {results.get('Dataset Tool', 'SKIP')} |",
        f"| Experiment Tool | {results.get('Experiment Tool', 'SKIP')} |",
        f"| 会话历史 | {results.get('会话历史(多轮)', 'SKIP')} |",
        f"| 历史裁剪 | {results.get('历史裁剪(20条)', 'SKIP')} |",
        "",
        "## 分步明细",
        "",
        *details,
        "",
    ]
    if blockers:
        lines.extend(["## 阻塞项", ""] + [f"- {b}" for b in blockers] + [""])
    if tools_used_log:
        lines.extend(
            [
                "## 联调日志摘要",
                "",
                "```json",
                json.dumps(tools_used_log, ensure_ascii=False, indent=2)[:4000],
                "```",
                "",
            ]
        )
    if fixes:
        lines.extend(["## 自动修复内容", ""] + [f"- {f}" for f in fixes] + [""])
    env_ok = results.get("环境变量读取") == "PASS"
    core = [
        results.get("Prediction Tool"),
        results.get("Design Tool"),
        results.get("Dataset Tool"),
        results.get("Experiment Tool"),
        results.get("会话历史(多轮)"),
        results.get("历史裁剪(20条)"),
    ]
    all_pass = (
        results.get("Qwen连接") == "PASS"
        and env_ok
        and all(x == "PASS" for x in core if x is not None)
    )
    lines.extend(
        [
            "## 最终结论",
            "",
            (
                "**PASS**：允许进入 Phase6 Vue 前端开发"
                if all_pass
                else "**FAIL**：存在阻塞项，须配置 `QWEN_API_KEY`、可用 MySQL 后重新执行本脚本"
            ),
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")


def main() -> int:
    blockers: list[str] = []
    step2_client_code()
    step2_client_network()
    env_ok = step1_env()
    record(
        "Qwen连接",
        env_ok and results.get("Qwen API 网络可达") == "PASS",
        "环境变量 + DashScope 端点可达",
    )

    if not env_ok:
        blockers.append("未配置 QWEN_API_KEY：复制 .env.example → .env 并填写密钥")
        for k in (
            "Prediction Tool",
            "Design Tool",
            "Dataset Tool",
            "Experiment Tool",
            "会话历史(多轮)",
            "历史裁剪(20条)",
        ):
            record(k, False, "跳过：无 API Key")
        write_report(blockers)
        return 1

    health = wait_health(5)
    if health is None:
        record("服务健康检查", False, "无法连接 :8000，请先启动 uvicorn")
        blockers.append("uvicorn 未启动")
    else:
        record(
            "服务健康检查",
            True,
            f"status={health.get('status')}, database={health.get('database')}",
        )
        if health.get("database") != "ok":
            blockers.append("MySQL 不可用，Dataset/历史相关项将失败")

    try:
        eng = db_engine()
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
        db_ok = True
    except Exception as e:
        db_ok = False
        blockers.append(f"MySQL: {e}")

    step4_predict()
    step5_design()
    if db_ok:
        step6_dataset()
        step8_memory()
        step9_db_write()
        step10_trim()
    else:
        for k in ("Dataset Tool", "会话历史(多轮)", "数据库写入", "历史裁剪(20条)"):
            if results.get(k) != "PASS":
                record(k, False, "跳过：数据库不可用")

    step7_experiment()

    write_report(blockers)
    fails = [k for k, v in results.items() if v == "FAIL"]
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
