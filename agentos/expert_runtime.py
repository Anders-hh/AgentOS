"""Portable Python 3.11 runtime. The graph language never executes Python source."""
import argparse
import ast
import csv
import hashlib
import json
import math
import operator
import struct
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    result = float(value)
    if not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("数值超出范围")
    return result


OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def compile_value(node, available, fields, dependencies):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        constant = number(node.value)
        return lambda values, history: constant
    if isinstance(node, ast.Name) and node.id in available:
        dependencies.add(node.id)
        return lambda values, history: values[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = compile_value(node.operand, available, fields, dependencies)
        return lambda values, history: -operand(values, history)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        operation = OPERATIONS[type(node.op)]
        left = compile_value(node.left, available, fields, dependencies)
        right = compile_value(node.right, available, fields, dependencies)
        return lambda values, history: number(operation(left(values, history), right(values, history)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name in ("mean", "lag") and len(node.args) == 2:
            field, days = node.args
            if (not isinstance(field, ast.Name) or field.id not in fields or not isinstance(days, ast.Constant)
                    or type(days.value) is not int or not 1 <= days.value <= 14):
                raise ValueError("窗口函数只接受原始数值字段和 1–14 整数天数")
            dependencies.add(field.id)
            if name == "lag":
                return lambda values, history: number(history[days.value][field.id])
            def rolling(values, history):
                return sum(number(history[i][field.id]) for i in range(days.value)) / days.value
            return rolling
        if name in ("abs", "min", "max") and len(node.args) == (1 if name == "abs" else 2):
            function = {"abs": abs, "min": min, "max": max}[name]
            args = [compile_value(arg, available, fields, dependencies) for arg in node.args]
            return lambda values, history: function(*(arg(values, history) for arg in args))
    raise ValueError("表达式含未声明字段、前向引用或未授权运算")


def formula(expression, available, fields):
    if not isinstance(expression, str) or len(expression) > 360:
        raise ValueError("程序表达式过长")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("表达式语法无效") from exc
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("单节点计算复杂度过高")
    dependencies = set()
    function = compile_value(tree.body, available, fields, dependencies)
    if not dependencies:
        raise ValueError("拒绝常量节点")
    return function, sorted(dependencies)


def tree_score(model, values):
    node = model["nodes"][0]
    for _ in range(5):
        if "probability" in node:
            return number(node["probability"])
        value, = struct.unpack("f", struct.pack("f", values[node["field"]]))
        child = "left" if value <= node["threshold"] else "right"
        node = model["nodes"][node[child]]
    raise ValueError("模型超过最大深度")


class Program:
    def __init__(self, graph):
        self.graph = graph
        self.clock = graph["clock"]
        self.keys = graph["keys"]
        self.fields = set(graph["required"]) - set(self.keys) - {self.clock}
        if not self.keys or not self.fields or not 2 <= len(graph["nodes"]) <= 10:
            raise ValueError("需要对象键、数值字段和 2–10 个节点")
        self.steps = {}
        self.edges = {}
        for node in graph["nodes"]:
            name = node["id"]
            if not name.isidentifier() or name in graph["columns"] or name in self.steps:
                raise ValueError("节点名重复或无效")
            fn, deps = formula(node["expression"], self.fields | self.steps.keys(), self.fields)
            self.steps[name] = fn
            self.edges[name] = deps
        self.output = name
        needed = {name}
        for key in reversed(self.steps):
            if key not in needed:
                raise ValueError("存在未参与最终决策的节点 " + key)
            needed.update(self.edges[key])
        self.baseline, _ = formula(graph["baseline"], self.fields, self.fields)

    def identity(self, row):
        key = tuple(row.get(k) for k in self.keys)
        if not all(key):
            raise ValueError("对象键缺失，无法去重")
        return key

    def run(self, rows, start=None, baseline_only=False):
        history = defaultdict(dict)
        results = []
        for row in sorted(rows, key=lambda r: r[self.clock]):
            stamp = row[self.clock]
            day = date.fromisoformat(stamp).toordinal()
            key = self.identity(row)
            records = history[key]
            if day in records:
                raise ValueError("同一日期对象键重复")
            records[day] = row
            for old in list(records):
                if day - old > 14:
                    del records[old]
            if start and stamp < start:
                continue
            window = {day - d: item for d, item in records.items()}
            item = {"day": stamp, "key": key, "trace": {}, "score": None, "baseline": None,
                    "evidence_refs": {"fields": sorted(self.fields), "version": self.graph["version"]}}
            results.append(item)
            missing = sorted(k for k in self.fields if row.get(k) in (None, ""))
            if missing:
                item["reason"] = "需要补数 · " + "、".join(missing)
                continue
            try:
                values = {k: number(row[k]) for k in self.fields}
            except (ValueError, OverflowError):
                item["reason"] = "非有限数值或类型变化"
                continue
            try:
                item["baseline"] = number(self.baseline(values, window))
            except (KeyError, ArithmeticError, ValueError):
                item["baseline_error"] = True
            if baseline_only:
                item["score"] = item["baseline"]
                continue
            models = self.graph.get("models")
            if models:
                item["raw"] = tree_score(models["raw"], values)
            try:
                for name, operation in self.steps.items():
                    values[name] = number(operation(values, window))
                    item["trace"][name] = values[name]
                item["score"] = values[self.output]
                if models:
                    item["direct"] = item["score"]
                    item["derived"] = tree_score(models["derived"], values)
                    item["score"] = item[self.graph["selected"]]
            except (KeyError, ArithmeticError, ValueError):
                item["reason"] = "历史窗口不足或数值运算失败"
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hashes = json.loads((args.package / "checksums.json").read_text("utf-8"))
    for name, expected in hashes.items():
        path = (args.package / name).resolve()
        if not path.is_relative_to(args.package.resolve()) or digest(path.read_bytes()) != expected:
            parser.error("包校验失败")
    graph = json.loads((args.package / "graph.yaml").read_text("utf-8"))
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            parser.error("输入表头为空或重复")
        rows = list(reader)
    if not rows or len(rows) > 50000 or graph["clock"] not in rows[0]:
        parser.error("请提供含日期字段的非空快照，至多 50000 行")
    results = Program(graph).run(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "decisions.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
