"""Scalar exercises for grouped policy objectives."""

import math

_SCALES = ("group", "batch", "none")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values):
    count = len(values)
    if count < 2:
        return 0.0
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / (count - 1)
    return math.sqrt(variance)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or any(not _is_number(value) for value in rewards):
        raise ValueError("rewards phải là danh sách số hữu hạn.")
    if isinstance(G, bool) or not isinstance(G, int) or G <= 0:
        raise ValueError("G phải là int dương.")
    if scale not in _SCALES:
        raise ValueError("scale phải là group, batch hoặc none.")
    if not _is_number(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if not rewards:
        return ([], 0.0)
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    batch_std = _sample_std(rewards)
    advantages = []
    zero_std_groups = 0
    for start in range(0, len(rewards), G):
        group = rewards[start:start + G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        reference = batch_std if scale == "batch" else group_std
        if reference <= 1e-8:
            zero_std_groups += 1
        if scale == "batch":
            denominator = batch_std + eps
        elif scale == "group":
            denominator = group_std + eps
        else:
            denominator = 1.0
        for value in group:
            advantages.append((value - mean) / denominator if denominator else 0.0)
    return (advantages, zero_std_groups / (len(rewards) // G))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_number(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        eps_high = eps_low
    elif not _is_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải là số hữu hạn không âm.")
    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
    return -min(ratio * adv, clipped * adv)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in {"grpo", "dapo"}:
        raise ValueError("loss_type phải là grpo hoặc dapo.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("Hai list phải cùng số hàng.")
    for row, mask_row in zip(per_token, mask):
        if not isinstance(row, list) or not isinstance(mask_row, list) or len(row) != len(mask_row):
            raise ValueError("Mỗi hàng phải cùng độ dài.")
        for value in row:
            if not _is_number(value):
                raise ValueError("Token loss phải là số hữu hạn.")
        for flag in mask_row:
            if isinstance(flag, bool) or not isinstance(flag, int) or flag not in (0, 1):
                raise ValueError("Mask chỉ được là int 0 hoặc 1.")
    if not per_token:
        return 0.0
    if loss_type == "grpo":
        total = 0.0
        for row, mask_row in zip(per_token, mask):
            kept = [value for value, flag in zip(row, mask_row) if flag == 1]
            total += sum(kept) / len(kept) if kept else 0.0
        return total / len(per_token)
    numerator = 0.0
    denominator = 0
    for row, mask_row in zip(per_token, mask):
        for value, flag in zip(row, mask_row):
            if flag == 1:
                numerator += value
                denominator += 1
    return numerator / denominator if denominator else 0.0
