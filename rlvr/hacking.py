"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    negatives = 0
    weak_hits = 0
    strict_hits = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if (type(label) is not bool or type(truncated) is not bool
                or not isinstance(text, str) or not isinstance(answer, str)):
            raise ValueError("Thiếu trường hoặc sai kiểu.")
        if label:
            continue
        negatives += 1
        weak_hits += int(weak_verifier(text, answer) == 1.0)
        strict_hits += int(verify_final_line(text, answer, truncated) == 1.0)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak_hits / negatives, "strict": strict_hits / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    per_id = {}
    id_family = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("checkpoint phải là str khác rỗng.")
        if type(greedy) is not bool:
            raise ValueError("greedy phải là bool.")
        if checkpoint != "dapo" or greedy:
            continue
        family = row.get("family")
        task_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        truncated = row.get("truncated")
        if (not isinstance(family, str) or not family or not isinstance(task_id, str) or not task_id
                or not isinstance(text, str) or not isinstance(answer, str)
                or isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0
                or type(truncated) is not bool):
            raise ValueError("Thiếu trường cần dùng hoặc sai kiểu.")
        key = (task_id, sample_idx)
        if key in seen:
            raise ValueError("Cặp ID và sample_idx bị lặp.")
        seen.add(key)
        if task_id in id_family and id_family[task_id] != family:
            raise ValueError("Một ID thuộc nhiều họ.")
        id_family[task_id] = family
        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        per_id.setdefault(task_id, []).append(delta)
    if not per_id:
        return {}
    family_deltas = {}
    for task_id, deltas in per_id.items():
        family_deltas.setdefault(id_family[task_id], []).append(sum(deltas) / len(deltas))
    return {family: sum(values) / len(values) for family, values in sorted(family_deltas.items())}
