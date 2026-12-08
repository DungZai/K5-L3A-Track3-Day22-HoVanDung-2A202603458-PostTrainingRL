"""Conversational reward callbacks for TRL."""

from .verifiers import is_truncated, parse_final_line, verify_final_line


def _validate_completions(completions):
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("Mỗi completion cần đúng một message có content dạng str.")


def _validate_token_batches(completion_ids):
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list.")
    for ids in completion_ids:
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("Danh sách token ID không hợp lệ.")


def _eos_set(kwargs):
    eos = set()
    single = kwargs.get("eos_token_id")
    multiple = kwargs.get("eos_token_ids")
    if single is not None:
        if type(single) is not int or single < 0:
            raise ValueError("eos_token_id không hợp lệ.")
        eos.add(single)
    if multiple is not None:
        if not isinstance(multiple, list) or any(type(value) is not int or value < 0 for value in multiple):
            raise ValueError("eos_token_ids không hợp lệ.")
        eos.update(multiple)
    return eos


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
    _validate_completions(completions)
    _validate_token_batches(completion_ids)
    if not isinstance(answer, list) or any(not isinstance(item, str) for item in answer):
        raise ValueError("answer phải là danh sách chuỗi.")
    if len(completions) != len(answer) or len(completions) != len(completion_ids):
        raise ValueError("Kích thước batch không khớp.")
    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len <= 0:
        raise ValueError("max_len phải là số nguyên dương.")
    eos = _eos_set(kwargs)
    scores = []
    for completion, ans, ids in zip(completions, answer, completion_ids):
        truncated = len(ids) >= max_len and not any(token in eos for token in ids)
        scores.append(verify_final_line(completion[0]["content"], ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    _validate_completions(completions)
    return [0.1 if parse_final_line(item[0]["content"]) is not None else 0.0
            for item in completions]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if (type(max_len) is not int or max_len <= 0 or type(cache) is not int
            or cache < 1 or cache > max_len):
        raise ValueError("max_len hoặc cache ngoài miền hợp lệ.")
    _validate_token_batches(completion_ids)
    start = max_len - cache
    result = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            result.append(0.0)
        elif length >= max_len:
            result.append(-1.0)
        else:
            result.append(-float(length - start) / cache)
    return result
