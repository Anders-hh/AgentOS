"""Chronological snapshots and aggregate-only evidence for autonomous builds."""
import csv
import io
import math
import random
from datetime import date, timedelta


def example(kind=0, days=84):
    rng = random.Random(37 + kind)
    columns = [
        "store_id sku day sales_qty revenue returns_qty promo price unit_cost on_hand lead_time_days traffic",
        "machine_id day temperature vibration load fault_count",
        "queue_id day requests staffed_hours backlog overdue_count",
    ][kind].split()
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(columns)
    for day in range(days):
        for i in range(20):
            stamp = date(2026, 1, 1) + timedelta(days=day)
            phase = (day + i * 3) % (14 + i % 6)
            count = rng.randint(1, 7)
            if kind == 0:
                price = 10 + i
                stock = max(0, (12 - phase) * (3 + i % 3))
                writer.writerow([i // 10, i, stamp, count if stock else 0, price * count if stock else 0,
                                 int(rng.random() < .08), int(day % 6 == 0), price, 6 + i, stock,
                                 2 + i % 5, rng.randint(20, 90)])
            elif kind == 1:
                writer.writerow([i, stamp, 40 + phase * 2, phase + rng.random(), count, int(phase >= 13)])
            else:
                writer.writerow([i, stamp, 25 + count, 8 + i % 3, phase * 3, int(phase >= 12)])
    return stream.getvalue()


def read_table(content, time_field=None):
    if not isinstance(content, str) or len(content.encode("utf-8")) > 8_000_000:
        raise ValueError("仅支持 8 MB 内的 CSV")
    try:
        return parse_table(content, time_field)
    except csv.Error as exc:
        raise ValueError("CSV 引号或字段长度不合法") from exc


def parse_table(content, time_field):
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")), strict=True)
    fields = reader.fieldnames or []
    if not 3 <= len(fields) <= 64 or len(set(fields)) != len(fields) or any(
            not key.isidentifier() or len(key) > 64 for key in fields):
        raise ValueError("需要 3–64 个唯一字段，列名请使用中英文、数字和下划线，不能以数字开头")
    rows = []
    for row in reader:
        if None in row or None in row.values() or len(rows) >= 50000:
            raise ValueError("列数不一致或超过 50000 行")
        rows.append({k: v.strip() for k, v in row.items()})
    if not rows:
        raise ValueError("没有数据行")
    dates = []
    for key in fields:
        try:
            if all(date.fromisoformat(row[key]).isoformat() == row[key] for row in rows):
                dates.append(key)
        except ValueError:
            continue
    if time_field is None and len(dates) == 1:
        time_field = dates[0]
    if time_field not in dates:
        raise ValueError("需唯一的 YYYY-MM-DD 决策日期列，请检查缺失或多个日期")
    return time_field, sorted(rows, key=lambda row: row[time_field])


def partition(content):
    clock, rows = read_table(content)
    days = sorted({row[clock] for row in rows})
    if len(days) < 45:
        raise ValueError("至少需要 45 个不同日期，才能隔离开发、验证和留出窗口")
    validation, holdout = days[len(days) // 2], days[len(days) * 3 // 4]
    train = [row for row in rows if row[clock] < validation]
    cards = {}
    for name in train[0]:
        values = [row[name] for row in train if row[name]]
        card = {"missing": len(train) - len(values), "distinct": len(set(values)), "type": "text",
                "first_row": next((i for i, row in enumerate(train, 1) if row[name]), None)}
        if name == clock:
            card["type"] = "date"
        elif values:
            try:
                numbers = [float(v) for v in values]
                if all(math.isfinite(v) for v in numbers):
                    card.update(type="number", zeros=numbers.count(0), positive=sum(n > 0 for n in numbers))
                    if card["distinct"] < len(train) and not name.lower().endswith("id"):
                        card.update(min=min(numbers), max=max(numbers))
            except ValueError:
                pass
        cards[name] = card
    if not any(c["type"] == "number" and c["distinct"] > 1
               for name, c in cards.items() if not name.lower().endswith("id")):
        raise ValueError("缺少有变化的数值结果字段，无法验证事件风险")
    profile = {"clock": clock, "rows": len(train), "from": days[0], "through": train[-1][clock],
               "days": len(set(row[clock] for row in train)), "fields": cards}
    return profile, train, [r for r in rows if validation <= r[clock] < holdout], [
        r for r in rows if r[clock] >= holdout]
