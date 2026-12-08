"""Split tasks and calibrate offline group sampling."""

import json
import math
import re


_TOKEN = re.compile(r"[0-9]+|[()+*\-]")


def _parse_expr(expr: str):
    """Parse the small arithmetic grammar used by task expressions."""
    tokens = []
    position = 0
    while position < len(expr):
        if expr[position].isspace():
            position += 1
            continue
        match = _TOKEN.match(expr, position)
        if not match:
            raise ValueError("Biểu thức có ký tự không hợp lệ.")
        tokens.append((match.group(), position))
        position = match.end()
    index = 0

    def atom():
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Biểu thức thiếu toán hạng.")
        token, start = tokens[index]
        if token == "-":
            index += 1
            if index >= len(tokens) or not tokens[index][0].isascii() or not tokens[index][0].isdigit():
                raise ValueError("Dấu âm một ngôi chỉ được đứng ngay trước literal số.")
            number, number_start = tokens[index]
            if start + 1 != number_start:
                raise ValueError("Dấu âm phải liền trước literal số.")
            index += 1
            return str(-int(number))
        if token == "(":
            index += 1
            value = expression(0)
            if index >= len(tokens) or tokens[index][0] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc.")
            index += 1
            return value
        if token[0].isascii() and token.isdigit():
            index += 1
            return str(int(token))
        raise ValueError("Vị trí toán tử hoặc toán hạng không hợp lệ.")

    precedence = {"+": 1, "-": 1, "*": 2}

    def expression(min_precedence):
        nonlocal index
        left = atom()
        while index < len(tokens):
            op = tokens[index][0]
            level = precedence.get(op, -1)
            if level < min_precedence:
                break
            index += 1
            # Raising the minimum precedence makes operators left-associative.
            right = expression(level + 1)
            if op in {"+", "*"}:
                left, right = sorted((left, right))
            left = f"({left}{op}{right})"
        return left

    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    result = expression(0)
    if index != len(tokens):
        raise ValueError("Biểu thức sai cú pháp.")
    return result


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
        raise TypeError("expr phải là str.")
    return _parse_expr(expr)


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
    from .prompting import prompt_hash

    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("rows phải là list và heldout_families phải là tuple.")
    if any(not isinstance(f, str) or not f for f in heldout_families):
        raise ValueError("Tên họ held-out phải là chuỗi không rỗng.")
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài phải là dict.")
        if (not isinstance(row.get("id"), str) or not row["id"] or
                not isinstance(row.get("family"), str) or not row["family"] or
                not isinstance(row.get("expr"), str) or
                not isinstance(row.get("prompt"), list) or
                not isinstance(row.get("split"), str) or
                row["split"] not in {"train_pool", "dev", "heldout"} or
                (row["family"] not in heldout_families and row["split"] == "heldout") or
                any(not isinstance(message, dict) or not isinstance(message.get("role"), str)
                    or not isinstance(message.get("content"), str) for message in row["prompt"])):
            raise ValueError("Cấu trúc bài hoặc split không hợp lệ.")
        try:
            expr_key = expr_fingerprint(row["expr"])
            prompt_key = prompt_hash(row["prompt"])
            serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Không thể chuẩn hóa bài.") from error
        effective = "heldout" if row["family"] in heldout_families else row["split"]
        priority = {"heldout": 0, "dev": 1, "train_pool": 2}[effective]
        prepared.append((row["id"], priority, serialized, row, effective, prompt_key, expr_key))
    prepared.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, split, prompt_key, expr_key in prepared:
        if task_id in seen_ids or prompt_key in seen_prompts or expr_key in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(prompt_key)
        seen_exprs.add(expr_key)
        result[split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    try:
        finite_p = math.isfinite(p) if not isinstance(p, bool) and isinstance(p, (int, float)) else False
    except OverflowError:
        finite_p = False
    if not finite_p or not 0 <= p <= 1 or type(G) is not int or G < 1:
        raise ValueError("p hoặc G ngoài miền hợp lệ.")
    return float(p ** G + (1 - p) ** G)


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
    if (not isinstance(passrates, list) or type(n) is not int or n < 0 or type(lo) is not int or type(hi) is not int
            or not 0 <= lo <= hi <= 8 or type(per_family) is not bool):
        raise ValueError("Tham số chọn ID ngoài miền hợp lệ.")
    seen = set()
    grouped = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng calibration phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("ID và family phải là chuỗi không rỗng.")
        if task_id in seen or type(count) is not int or not 0 <= count <= 8:
            raise ValueError("ID trùng hoặc số lần đúng không hợp lệ.")
        seen.add(task_id)
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("Calibration phải dựa trên 8 mẫu.")
        if lo <= count <= hi:
            grouped.setdefault(family, []).append((abs(count - 4), task_id))
    for family in grouped:
        grouped[family].sort()
    eligible_count = sum(map(len, grouped.values()))
    if eligible_count < n:
        raise ValueError("Không đủ ID đủ điều kiện.")
    if not per_family:
        return [task_id for _, task_id in sorted(
            (item for values in grouped.values() for item in values))[:n]]
    families = sorted(grouped)
    offsets = {family: 0 for family in families}
    selected = []
    while len(selected) < n:
        for family in families:
            offset = offsets[family]
            if offset < len(grouped[family]):
                selected.append(grouped[family][offset][1])
                offsets[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if (not isinstance(passrates, list) or not isinstance(ids, list)
            or any(not isinstance(task_id, str) for task_id in ids) or len(set(ids)) != len(ids)):
        raise ValueError("ids phải là danh sách không lặp.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    by_id = {}
    seen = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Dòng calibration phải là dict.")
        task_id, family, count = row.get("id"), row.get("family"), row.get("c")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or task_id in seen or type(count) is not int or not 0 <= count <= 8):
            raise ValueError("Dữ liệu calibration không hợp lệ hoặc ID bị lặp.")
        seen.add(task_id)
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise ValueError("Calibration phải dựa trên 8 mẫu.")
        by_id[task_id] = count
    if any(not isinstance(task_id, str) or task_id not in by_id for task_id in ids):
        raise ValueError("ID yêu cầu bị thiếu hoặc không hợp lệ.")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id] / 8, G) for task_id in ids) / len(ids)
