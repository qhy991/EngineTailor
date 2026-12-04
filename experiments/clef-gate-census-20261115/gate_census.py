"""#389 第 67 轮：注册 gate 的多重阻拦普查。

为什么不是一张清单
------------------
第 56-65 轮关了九扇门，反复出现的教训是：**会过期的清单比没有清单更糟**。
所以这份普查里**没有任何一条前置是写死的**：

  * 「哪些前置」—— 用 `ast` 解析五个子 gate 的入口函数，并沿着它们在包内
    递归调用到的函数继续走，把 `data_path(...)` / `os.environ[...]` /
    `ROOT / "..."` / `remaining_seconds(...)` / `BINDINGS` 这些**取资源的动作**
    收集出来；
  * 「前置指向哪里」—— 把 AST 表达式**对着真实导入的模块常量求值**
    （`protocol_contract.DATA_ROOT` / `CAMPAIGN_PATH` / `BINDINGS` / `DEADLINE` …），
    所以换了芯片、换了 campaign、改了 `ENGINETAILOR_CLEF_DATA_ROOT`，这里跟着变；
  * 「在不在」—— 每一条都现场 `Path.exists()` / `sha256` 比对 / 读 `os.environ`
    / 求 deadline，并把看到的实际证据写进 JSON。

本文件只读：不起模型、不取锁、不写任何 run 证据、不碰设备。

用法
----
    python experiments/clef-gate-census-20261115/gate_census.py            # 人读
    python experiments/clef-gate-census-20261115/gate_census.py --json     # 机读
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from enginetailor.models.clef_flash import protocol_contract as pc  # noqa: E402
from enginetailor.models.clef_flash.contract import sha256  # noqa: E402

# 五个子 gate 的入口。只有「入口在哪」是人给的；前置是读源码得出的。
ENTRY_POINTS = [
    ("qualify", "enginetailor/models/clef_flash/qualify.py", "qualify"),
    ("gate.faithful", "enginetailor/models/clef_flash/gate.py", "faithful"),
    ("controls", "enginetailor/models/clef_flash/gate.py", "controls"),
    ("explore_gate", "enginetailor/models/clef_flash/explore_gate.py", "faithful"),
    ("bench.paired", "enginetailor/models/clef_flash/bench.py", "paired"),
]

# 递归跟进这些模块里的函数定义。
SOURCE_MODULES = sorted(
    [p for p in (ROOT / "enginetailor/models/clef_flash").glob("*.py")]
    + [p for p in (ROOT / "orchestrate").glob("*.py") if p.name == "task_contract.py"]
)


# --------------------------------------------------------------------------
# 1. 把源码里的表达式对着真实模块常量求值
# --------------------------------------------------------------------------
class Unresolved(Exception):
    pass


def evaluate(node, scope):
    """把 AST 表达式求值成真实的字符串/路径；解不出就抛 Unresolved。"""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in scope:
            return scope[node.id]
        raise Unresolved(node.id)
    if isinstance(node, ast.Attribute):
        base = evaluate(node.value, scope)
        if hasattr(base, node.attr):
            return getattr(base, node.attr)
        raise Unresolved(node.attr)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return evaluate(node.left, scope) + evaluate(node.right, scope)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return Path(evaluate(node.left, scope)) / evaluate(node.right, scope)
    if isinstance(node, ast.JoinedStr):
        out = ""
        for piece in node.values:
            if isinstance(piece, ast.Constant):
                out += str(piece.value)
            elif isinstance(piece, ast.FormattedValue):
                out += str(evaluate(piece.value, scope))
            else:
                raise Unresolved("fstring")
        return out
    if isinstance(node, ast.Subscript):
        base = evaluate(node.value, scope)
        return base[evaluate(node.slice, scope)]
    # os.environ.get("NAME", default) —— 环境变量带默认值，按真实环境求值
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        owner = node.func.value
        if isinstance(owner, ast.Attribute) and owner.attr == "environ":
            name = evaluate(node.args[0], scope)
            default = evaluate(node.args[1], scope) if len(node.args) > 1 else None
            return os.environ.get(name, default)
    raise Unresolved(type(node).__name__)


# --------------------------------------------------------------------------
# 2. 建立函数索引，供递归跟进
# --------------------------------------------------------------------------
def build_index():
    index, module_scope = {}, {}
    for path in SOURCE_MODULES:
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        modname = path.stem
        scope = dict(vars(pc))  # 真实常量：DATA_ROOT / BINDINGS / CAMPAIGN_PATH / ...
        scope["ROOT"] = ROOT
        scope["Path"] = Path
        try:
            mod = sys.modules.get(f"enginetailor.models.clef_flash.{modname}")
            if mod is not None:
                scope.update({k: v for k, v in vars(mod).items() if not k.startswith("__")})
        except Exception:
            pass
        # 顶层赋值求值一遍，把模块自己的常量（ROOT / EVIDENCE / ...）填进 scope。
        # 用静态求值而不是 import：不触发任何模块副作用。
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    scope[node.targets[0].id] = evaluate(node.value, scope)
                except (Unresolved, Exception):
                    continue
        module_scope[modname] = scope
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                index.setdefault(node.name, []).append((modname, node))
    return index, module_scope


# --------------------------------------------------------------------------
# 3. 从一个入口函数收集「取资源的动作」
# --------------------------------------------------------------------------
def collect(entry_module, entry_func, index, module_scope, seen=None, out=None, depth=0):
    """返回 requirement id 的集合。沿包内调用递归。"""
    out = set() if out is None else out
    seen = set() if seen is None else seen
    key = (entry_module, entry_func)
    if key in seen or depth > 6:
        return out
    seen.add(key)

    candidates = [n for m, n in index.get(entry_func, []) if m == entry_module]
    if not candidates:
        candidates = [n for m, n in index.get(entry_func, [])]
    if not candidates:
        return out
    node = candidates[0]
    scope = module_scope.get(entry_module, dict(vars(pc)))

    # 哪些 os.environ.get(...) 被 Path(...) 包着 —— 只有这些才是「路径前置」。
    # 不靠猜默认值长得像不像路径：`ENGINETAILOR_REQUEST_ROLE` 的默认值是 "worker"，
    # 是个角色名，不是路径。
    path_wrapped = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "Path" and sub.args:
            path_wrapped.add(id(sub.args[0]))

    for sub in ast.walk(node):
        if not isinstance(sub, ast.Call):
            continue
        fname = sub.func.attr if isinstance(sub.func, ast.Attribute) else getattr(sub.func, "id", None)
        if fname is None:
            continue

        # data_path("...") —— DATA_ROOT 下的受信文件
        if fname == "data_path" and sub.args:
            try:
                out.add("data:" + str(evaluate(sub.args[0], scope)))
            except Unresolved:
                out.add("data:<动态路径，未能静态解析>")

        # remaining_seconds(...) —— campaign 截止期
        elif fname == "remaining_seconds":
            out.add("deadline")

        # validate_bindings() —— 27 份受信证据的哈希
        elif fname == "validate_bindings":
            out.add("bindings")

        # source_commit(...) —— 干净且已提交的源码
        elif fname == "source_commit":
            out.add("git-clean")

        # verify_compiled_contract(ROOT/"TASK.md", ROOT/".task-contract.json")
        elif fname == "verify_compiled_contract":
            for arg in sub.args:
                try:
                    value = evaluate(arg, scope)
                except Unresolved:
                    continue
                if isinstance(value, Path):
                    out.add("repo:" + str(value.relative_to(ROOT)))

        # os.environ.get("NAME", default) / os.environ["NAME"]
        elif fname == "get" and isinstance(sub.func.value, ast.Attribute) and sub.func.value.attr == "environ":
            try:
                name = evaluate(sub.args[0], scope)
            except Unresolved:
                continue
            default = None
            if len(sub.args) > 1:
                try:
                    default = evaluate(sub.args[1], scope)
                except Unresolved:
                    default = "<unresolved>"
            if id(sub) in path_wrapped:
                out.add(f"path:{name}={default}")   # 被 Path() 包着 -> 路径前置
            elif default in (None, "", "<unresolved>"):
                out.add("env:" + name)              # 无可用默认值 -> 必须由控制器提供
            else:
                out.add(f"envdefault:{name}={default}")  # 有可用默认值 -> 不构成阻拦

        # 包内其它函数：递归跟进
        elif fname in index:
            owner = entry_module
            for m, _ in index[fname]:
                if m == entry_module:
                    owner = m
                    break
            else:
                owner = index[fname][0][0]
            collect(owner, fname, index, module_scope, seen, out, depth + 1)

    # ROOT / "..." 以及 EVIDENCE / "..." 这类字面资源
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            try:
                value = evaluate(sub, scope)
            except Unresolved:
                continue
            if isinstance(value, Path):
                try:
                    rel = value.relative_to(ROOT)
                except ValueError:
                    continue
                if rel.suffix in {".md", ".json", ".txt"}:
                    out.add("repo:" + str(rel))
    return out


# --------------------------------------------------------------------------
# 4. 现场检测每一条前置
# --------------------------------------------------------------------------
def check(req):
    """返回 (ok, status, evidence)。全部现场检测，不猜。"""
    if req == "deadline":
        if pc.DEADLINE is None:
            return False, "unconfigured", "DEADLINE 未配置：需 owner 选定该 protocol 的截止期"
        left = (pc.DEADLINE - datetime.now(timezone.utc)).total_seconds()
        return (left > 0, "present" if left > 0 else "expired",
                f"DEADLINE={pc.DEADLINE.isoformat()} 剩余 {left/86400:.1f} 天")

    if req == "bindings":
        total = len(pc.BINDINGS)
        if not pc.DATA_ROOT.exists():
            return False, "unevaluable", f"DATA_ROOT 不在，{total} 份受信证据无法校验"
        missing, bad = [], []
        for rel, expect in sorted(pc.BINDINGS.items()):
            path = pc.DATA_ROOT / rel
            if not path.exists():
                missing.append(rel)
            elif sha256(path) != expect:
                bad.append(rel)
        ok = not missing and not bad
        return ok, "present" if ok else "missing", f"{total} 条：缺 {len(missing)}，哈希不符 {len(bad)}"

    if req == "git-clean":
        try:
            dirty = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True).strip()
            extra = subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard", "--", "enginetailor", "orchestrate"],
                cwd=ROOT, text=True).strip()
        except subprocess.CalledProcessError as error:
            return False, "unevaluable", f"git 失败：{error}"
        ok = not dirty and not extra
        return ok, "present" if ok else "dirty", ("干净" if ok else f"未提交改动 {len(dirty.splitlines())} 行")

    if req.startswith("data:"):
        rel = req[5:]
        if rel.startswith("<"):
            return False, "unevaluable", "路径在运行期才定，静态解析不出"
        if not pc.DATA_ROOT.exists():
            return False, "unevaluable", f"DATA_ROOT 不在：{pc.DATA_ROOT}"
        path = pc.DATA_ROOT / rel
        return path.exists(), "present" if path.exists() else "missing", str(path)

    if req.startswith("repo:"):
        path = ROOT / req[5:]
        return path.exists(), "present" if path.exists() else "missing", str(path)

    if req.startswith("env:"):
        name = req[4:]
        value = os.environ.get(name)
        return bool(value), "present" if value else "unset", f"{name}={value!r}"

    if req.startswith("envdefault:"):
        name, _, default = req[11:].partition("=")
        value = os.environ.get(name, default)
        return True, "present", f"{name}={value!r}（默认值 {default!r} 可用，不构成阻拦）"

    if req.startswith("path:"):
        name, _, default = req[5:].partition("=")
        value = os.environ.get(name, default)
        path = Path(value)
        return path.exists(), "present" if path.exists() else "missing", f"{name} -> {path}"

    return False, "unknown-kind", req


# --------------------------------------------------------------------------
# 5. 组装
# --------------------------------------------------------------------------
def census():
    index, module_scope = build_index()
    gates = []
    for label, relpath, funcname in ENTRY_POINTS:
        modname = Path(relpath).stem
        requires = sorted(collect(modname, funcname, index, module_scope))
        present, blocked, details = [], [], {}
        for req in requires:
            ok, status, evidence = check(req)
            (present if ok else blocked).append(req)
            details[req] = {"status": status, "evidence": evidence}
        gates.append({"gate": label, "entry": f"{relpath}:{funcname}",
                      "requires": requires, "present": present, "blocked": blocked,
                      "details": details})
    return {"schema": "enginetailor.clef_gate_census.v1",
            "chip": pc.CHIP, "campaign": pc.CAMPAIGN,
            "data_root": str(pc.DATA_ROOT), "data_root_exists": pc.DATA_ROOT.exists(),
            "gates": gates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    args = parser.parse_args()
    report = census()

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
        return

    print(f"芯片 {report['chip']}   campaign {report['campaign']}")
    print(f"DATA_ROOT {report['data_root']}  存在={report['data_root_exists']}")
    print()
    total_blocked = 0
    for g in report["gates"]:
        print(f"=== {g['gate']}  ({g['entry']})")
        print(f"    前置 {len(g['requires'])}  在 {len(g['present'])}  被拦 {len(g['blocked'])}")
        for req in g["blocked"]:
            d = g["details"][req]
            print(f"      [拦] {req}  — {d['status']}  {d['evidence']}")
        total_blocked += len(g["blocked"])
        print()
    blocked_gates = [g["gate"] for g in report["gates"] if g["blocked"]]
    print(f"被拦子 gate: {len(blocked_gates)}/5 -> {', '.join(blocked_gates)}")
    print(f"被拦前置条目合计: {total_blocked}")


if __name__ == "__main__":
    main()
