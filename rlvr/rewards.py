"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line

_DEFAULT_MAX_LEN = 128


def _completion_content(completion):
    if not isinstance(completion, list) or not completion:
        raise ValueError("Mỗi completion phải là list message khác rỗng.")
    message = completion[0]
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Message đầu phải có content kiểu str.")
    return message["content"]


def _validate_ids(completion_ids):
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là danh sách.")
    for token in completion_ids:
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError("Token ID phải là int không âm.")
    return completion_ids


def _resolve_eos(kwargs):
    tokens = set()
    single = kwargs.get("eos_token_id")
    if single is not None:
        if isinstance(single, bool) or not isinstance(single, int) or single < 0:
            raise ValueError("eos_token_id phải là int không âm.")
        tokens.add(single)
    many = kwargs.get("eos_token_ids")
    if many is not None:
        if not isinstance(many, (list, tuple)):
            raise ValueError("eos_token_ids phải là danh sách.")
        for token in many:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise ValueError("Token EOS phải là int không âm.")
            tokens.add(token)
    return tokens


def _resolve_max_len(kwargs):
    max_len = kwargs.get("max_len", _DEFAULT_MAX_LEN)
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    return max_len


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    if not isinstance(completions, list) or not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("Ba tham số đầu phải là danh sách.")
    if not (len(completions) == len(answer) == len(completion_ids)):
        raise ValueError("Ba danh sách phải cùng độ dài.")
    max_len = _resolve_max_len(kwargs)
    eos_tokens = _resolve_eos(kwargs)
    scores = []
    for completion, target, ids in zip(completions, answer, completion_ids):
        text = _completion_content(completion)
        if not isinstance(target, str):
            raise ValueError("answer phải là chuỗi.")
        _validate_ids(ids)
        truncated = len(ids) >= max_len and not any(token in eos_tokens for token in ids)
        scores.append(verify_final_line(text, target, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    if not isinstance(completions, list):
        raise ValueError("completions phải là danh sách.")
    scores = []
    for completion in completions:
        text = _completion_content(completion)
        scores.append(0.1 if parse_final_line(text) is not None else 0.0)
    return scores


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if isinstance(cache, bool) or not isinstance(cache, int) or not 1 <= cache <= max_len:
        raise ValueError("cache phải thỏa 1 ≤ cache ≤ max_len.")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là danh sách.")
    start = max_len - cache
    scores = []
    for ids in completion_ids:
        _validate_ids(ids)
        length = len(ids)
        if length <= start:
            scores.append(0.0)
        elif length < max_len:
            scores.append(-(length - start) / cache)
        else:
            scores.append(-1.0)
    return scores
