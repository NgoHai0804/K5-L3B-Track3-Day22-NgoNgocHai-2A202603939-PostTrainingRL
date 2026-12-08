"""Split tasks and calibrate offline group sampling."""

import ast
import json
import math

from .prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _canonical_node(node):
    if isinstance(node, ast.Expression):
        return _canonical_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError("Chỉ cho phép literal số nguyên.")
        return str(int(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = node.operand
        if (isinstance(operand, ast.Constant) and not isinstance(operand.value, bool)
                and isinstance(operand.value, int)):
            return str(int(-operand.value))
        raise ValueError("Dấu trừ một ngôi chỉ đứng trước literal.")
    if isinstance(node, ast.BinOp):
        left = _canonical_node(node.left)
        right = _canonical_node(node.right)
        if isinstance(node.op, ast.Add):
            op = "+"
        elif isinstance(node.op, ast.Sub):
            op = "-"
        elif isinstance(node.op, ast.Mult):
            op = "*"
        else:
            raise ValueError("Toán tử ngoài miền cho phép.")
        if op in {"+", "*"} and right < left:
            left, right = right, left
        return "(" + left + op + right + ")"
    raise ValueError("Cấu trúc biểu thức không hợp lệ.")


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError("Biểu thức sai cú pháp.") from error
    return _canonical_node(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    heldout_set = set(heldout_families)
    ordered = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(row.get("expr"), str):
            raise ValueError("expr phải là chuỗi.")
        if not isinstance(row.get("prompt"), list):
            raise ValueError("prompt phải là danh sách.")
        original = row.get("split")
        if original not in _SPLIT_PRIORITY:
            raise ValueError("split phải thuộc train_pool, dev hoặc heldout.")
        if family in heldout_set:
            target = "heldout"
        elif original == "heldout":
            raise ValueError("Họ không thuộc held-out nhưng split là heldout.")
        else:
            target = original
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        ordered.append((task_id, _SPLIT_PRIORITY[original], canonical, target, row))
    ordered.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, target, row in ordered:
        fingerprint = expr_fingerprint(row["expr"])
        digest = prompt_hash(row["prompt"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        result[target].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là số nguyên ít nhất 1.")
    probability = float(p)
    return probability ** G + (1.0 - probability) ** G


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n phải là int không âm.")
    if (isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int)
            or not 0 <= lo <= hi <= 8):
        raise ValueError("lo, hi phải thỏa 0 ≤ lo ≤ hi ≤ 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    seen = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and row["n"] != 8:
            raise ValueError("Trường n của dòng phải bằng 8.")
        if task_id in seen:
            raise ValueError("ID bị trùng.")
        seen.add(task_id)
        if lo <= c <= hi:
            eligible.append(row)
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []
    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    by_family = {}
    for row in eligible:
        by_family.setdefault(row["family"], []).append(row["id"])
    families = sorted(by_family)
    result = []
    depth = 0
    while len(result) < n:
        advanced = False
        for family in families:
            ids = by_family[family]
            if depth < len(ids):
                result.append(ids[depth])
                advanced = True
                if len(result) == n:
                    break
        if not advanced:
            break
        depth += 1
    return result


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng.")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and row["n"] != 8:
            raise ValueError("Trường n của dòng phải bằng 8.")
        if task_id in by_id:
            raise ValueError("ID bị trùng.")
        by_id[task_id] = c
    if not ids:
        return 0.0
    total = 0.0
    seen = set()
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in by_id:
            raise ValueError("Thiếu ID trong bảng passrate.")
        if task_id in seen:
            raise ValueError("ID lặp trong danh sách.")
        seen.add(task_id)
        total += zero_std_prob(by_id[task_id] / 8.0, G)
    return total / len(ids)
