#!/usr/bin/env python3
"""ai-quota-router: quota-aware routing across multiple model APIs.

Idea: if you hold both free-quota models (e.g. Doubao / Volcengine Ark free
packs) and a paid balance (e.g. DeepSeek), don't spend paid balance on bulk
work, and don't let uncapped models silently run past free quota into
postpay arrears.

- bulk / summary / draft tasks   -> free-quota model
- reasoning / critique tasks     -> paid model (spend sparingly)
- vision tasks on uncapped models-> blocked by default (arrears risk)
- GPU batch tasks                -> queued, never auto-started

Every dispatch is appended to a local JSON ledger so you can see where
your quota actually went.

Usage:
  python3 router.py route "summarize this article"
  python3 router.py dispatch "summarize this article" --dry-run
  python3 router.py dispatch "evaluate this pricing" --kind reasoning
  python3 router.py report

Config: copy config.example.json to config.json and adjust model names.
API keys are read from environment variables only (see config), never
stored in this repo. Real calls need --execute; without it, dispatch is
a dry run that only records the routing decision.
"""
import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
LEDGER = BASE / "ledger.json"
CONFIG_PATH = BASE / "config.json"

DEFAULT_CONFIG = {
    "resources": {
        "doubao_lite": {
            "name": "Doubao lite (free quota)",
            "model": "doubao-seed-2-1-lite-260915",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3",
            "api_key_env": "ARK_API_KEY",
            "cost": "free_quota",
            "cap_tokens": 500000,
            "arrears_safe": True,
            "best_for": ["bulk"],
        },
        "doubao_turbo": {
            "name": "Doubao turbo (free quota)",
            "model": "doubao-seed-2-2-turbo-261215",
            "base_url": "https://ark.cn-beijing.volces.com/api/v3",
            "api_key_env": "ARK_API_KEY",
            "cost": "free_quota",
            "cap_tokens": 500000,
            "arrears_safe": True,
            "best_for": ["reasoning_light"],
        },
        "deepseek_flash": {
            "name": "DeepSeek flash (paid balance)",
            "model": "deepseek-flash",
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "cost": "paid_balance",
            "best_for": ["reasoning"],
        },
        "deepseek_pro": {
            "name": "DeepSeek pro (paid balance)",
            "model": "deepseek-v4-pro",
            "base_url": "https://api.deepseek.com",
            "api_key_env": "DEEPSEEK_API_KEY",
            "cost": "paid_balance",
            "best_for": ["hard_reasoning"],
        },
        "gpu_batch_queue": {
            "name": "GPU batch queue (manual start)",
            "cost": "free_hours",
            "best_for": ["gpu_batch"],
            "note": "Queue only: batch GPU jobs up and start them manually, "
                    "so metered GPU hours are not burned on small tasks.",
        },
        "vision_uncapped": {
            "name": "Vision model without usage cap",
            "cost": "arrears_risk",
            "best_for": [],
            "note": "BLOCKED by default: past free quota it switches to "
                    "postpay billing and can accrue arrears.",
        },
    },
    "routes": {
        "bulk": "doubao_lite",
        "reasoning_light": "doubao_turbo",
        "reasoning": "deepseek_flash",
        "hard_reasoning": "deepseek_pro",
        "gpu_batch": "gpu_batch_queue",
    },
}

KEYWORDS = {
    "gpu_batch": ["train", "fine-tune", "finetune", "batch image", "batch video",
                  "训练", "微调", "批量生图", "批量生成视频", "跑模型", "gpu"],
    "vision": ["look at this image", "image analysis", "screenshot analysis",
               "看图", "识图", "图片分析", "截图分析"],
    "reasoning": ["critique", "evaluate", "strategy", "pricing", "risk",
                  "批判", "评估", "策略", "定价", "风险", "推理", "分析为什么"],
    "bulk": ["summarize", "summary", "translate", "classify", "draft",
             "总结", "整理", "批量", "文案", "草稿", "翻译", "分类"],
}

REASONS = {
    "bulk": "Bulk/summary/draft work goes to the free-quota model; "
            "with a usage cap set it cannot run into arrears.",
    "reasoning_light": "Light reasoning goes to the stronger free-quota model.",
    "reasoning": "Reasoning/critique goes to the paid model; "
                 "spend balance only where quality matters.",
    "hard_reasoning": "Hard reasoning goes to the paid pro model.",
    "gpu_batch": "GPU work is queued for manual batch start; "
                 "metered GPU hours are not burned on small tasks.",
    "vision": "Vision model has no usage cap: past free quota it bills "
              "postpay and can accrue arrears. Blocked until you set a cap "
              "or explicitly confirm.",
}


def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return DEFAULT_CONFIG


def classify(task: str, kind: str | None) -> str:
    if kind:
        return kind
    t = task.lower()
    for k, words in KEYWORDS.items():
        if any(w in t for w in words):
            return k
    return "bulk"


def route(task: str, kind: str | None = None, config: dict | None = None) -> dict:
    config = config or load_config()
    k = classify(task, kind)
    if k == "vision":
        return {"kind": k, "resource": None, "blocked": True,
                "reason": REASONS["vision"]}
    resource = config["routes"].get(k)
    if resource is None:
        return {"kind": k, "resource": None, "blocked": True,
                "reason": f"No route configured for kind '{k}'."}
    return {"kind": k, "resource": resource, "blocked": False,
            "reason": REASONS.get(k, "")}


def load_ledger() -> list:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    return []


def save_ledger(rows: list) -> None:
    LEDGER.write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                      encoding="utf-8")


def call_model(resource: dict, prompt: str) -> str:
    """OpenAI-compatible chat completion. Key from env var only."""
    key_env = resource.get("api_key_env", "")
    api_key = os.environ.get(key_env)
    if not api_key:
        raise RuntimeError(
            f"Environment variable {key_env} is not set; "
            "export your own API key before using --execute.")
    body = json.dumps({
        "model": resource["model"],
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        resource["base_url"].rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def dispatch(task: str, kind: str | None, execute: bool) -> dict:
    config = load_config()
    decision = route(task, kind, config)
    row = {"time": datetime.now().isoformat(timespec="seconds"),
           "task": task, **decision, "executed": False,
           "result_preview": None}
    if decision["blocked"]:
        row["result_preview"] = "BLOCKED"
    elif not execute or decision["kind"] == "gpu_batch":
        row["result_preview"] = "DRY_RUN/QUEUED"
    else:
        resource = config["resources"][decision["resource"]]
        result = call_model(resource, task)
        row["executed"] = True
        row["result_preview"] = result[:300]
    rows = load_ledger()
    rows.append(row)
    save_ledger(rows)
    return row


def report() -> str:
    config = load_config()
    rows = load_ledger()
    lines = ["# ai-quota-router ledger report", f"Records: {len(rows)}", ""]
    by_res: dict[str, int] = {}
    blocked = 0
    for r in rows:
        by_res[str(r.get("resource"))] = by_res.get(str(r.get("resource")), 0) + 1
        if r.get("blocked"):
            blocked += 1
    for k, v in sorted(by_res.items()):
        lines.append(f"- {k}: {v}")
    lines.append(f"- blocked (arrears guard): {blocked}")
    lines += ["", "## Resources"]
    for key, r in config["resources"].items():
        lines.append(f"- {key}: {r['name']} [{r['cost']}] {r.get('note', '')}")
    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Quota-aware multi-model router")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("route", "dispatch"):
        sp = sub.add_parser(name)
        sp.add_argument("task")
        sp.add_argument("--kind", default=None,
                        choices=["bulk", "reasoning_light", "reasoning",
                                 "hard_reasoning", "vision", "gpu_batch"])
        if name == "dispatch":
            sp.add_argument("--dry-run", action="store_true",
                            help="record the decision only (default behavior)")
            sp.add_argument("--execute", action="store_true",
                            help="actually call the model API (needs env key)")
    sub.add_parser("report")
    a = p.parse_args()
    if a.cmd == "route":
        print(json.dumps(route(a.task, a.kind), ensure_ascii=False, indent=2))
    elif a.cmd == "dispatch":
        print(json.dumps(dispatch(a.task, a.kind, execute=a.execute),
                         ensure_ascii=False, indent=2))
    else:
        print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())
