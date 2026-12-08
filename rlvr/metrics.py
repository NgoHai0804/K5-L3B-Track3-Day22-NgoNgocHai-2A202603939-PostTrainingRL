"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    for value in (n, c, k):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("Ba tham số đầu phải là dict.")
    keys = set(a)
    if not keys or keys != set(b) or keys != set(families):
        raise ValueError("Ba dict phải cùng tập ID khác rỗng.")
    for key in keys:
        if not isinstance(key, str) or not isinstance(families[key], str) or not families[key]:
            raise ValueError("ID và tên họ phải là str khác rỗng.")
        if not _is_number(a[key]) or not _is_number(b[key]):
            raise ValueError("a và b phải chứa số hữu hạn.")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed phải là int.")
    delta = {key: a[key] - b[key] for key in keys}
    grouped = {}
    for key in keys:
        grouped.setdefault(families[key], []).append(key)
    family_names = sorted(grouped)
    for name in family_names:
        grouped[name].sort()
    total_size = len(delta)
    estimate = sum(delta.values()) / total_size
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        running = 0.0
        for name in family_names:
            ids = grouped[name]
            size = len(ids)
            for _ in range(size):
                running += delta[ids[rng.randrange(size)]]
        means.append(running / total_size)
    means.sort()
    low = means[math.ceil(0.025 * iters) - 1]
    high = means[math.ceil(0.975 * iters) - 1]
    return (estimate, low, high)


def _stats(id_rows, k_list):
    pass_sums = {k: 0.0 for k in k_list}
    n_ids = 0
    greedy_correct = 0
    formatted = 0
    truncated = 0
    length_sum = 0
    total = 0
    for rows in id_rows.values():
        sampled = [row for row in rows if not row["greedy"]]
        greedy = [row for row in rows if row["greedy"]]
        n = len(sampled)
        c = sum(row["correct"] for row in sampled)
        for k in k_list:
            if k > n:
                raise ValueError("k không được vượt số mẫu thường của mỗi cặp.")
            pass_sums[k] += pass_at_k(n, c, k)
        n_ids += 1
        greedy_correct += greedy[0]["correct"]
        for row in rows:
            formatted += int(row["formatted"])
            truncated += int(row["truncated"])
            length_sum += row["length"]
            total += 1
    result = {f"pass_at_{k}": pass_sums[k] / n_ids for k in k_list}
    result["greedy_accuracy"] = greedy_correct / n_ids
    result["format_rate"] = formatted / total
    result["truncation_rate"] = truncated / total
    result["mean_length"] = length_sum / total
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    try:
        k_list = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int dương.") from error
    if (not k_list or len(set(k_list)) != len(k_list)
            or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_list)):
        raise ValueError("k_list phải là dãy int dương duy nhất.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    if not rows:
        return {}
    by_checkpoint = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for field in ("checkpoint", "family", "id"):
            value = row.get(field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field} phải là str khác rỗng.")
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        for field in ("greedy", "formatted", "truncated"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"{field} phải là bool.")
        correct = row.get("correct")
        if isinstance(correct, bool) or not isinstance(correct, int) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        length = row.get("length")
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length phải là int không âm.")
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)
    result = {}
    for checkpoint in sorted(by_checkpoint):
        checkpoint_rows = by_checkpoint[checkpoint]
        id_rows = {}
        for row in checkpoint_rows:
            id_rows.setdefault(row["id"], []).append(row)
        for task_id, id_group in id_rows.items():
            family = id_group[0]["family"]
            if any(row["family"] != family for row in id_group):
                raise ValueError("Mỗi cặp checkpoint và id chỉ có một họ.")
            indices = [row["sample_idx"] for row in id_group]
            if len(set(indices)) != len(indices):
                raise ValueError("sample_idx bị trùng trong một cặp.")
            if sum(1 for row in id_group if row["greedy"]) != 1 or not any(
                    not row["greedy"] for row in id_group):
                raise ValueError("Mỗi cặp cần đúng một greedy và ít nhất một mẫu thường.")
        stats = _stats(id_rows, k_list)
        by_family = {}
        family_names = sorted({row["family"] for row in checkpoint_rows})
        for family in family_names:
            subset = {task_id: id_group for task_id, id_group in id_rows.items()
                      if id_group[0]["family"] == family}
            by_family[family] = _stats(subset, k_list)
        result[checkpoint] = {**stats, "by_family": by_family}
    return result
