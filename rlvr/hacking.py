"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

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
        raise ValueError("rows phải là list.")
    negatives = []
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("label")) is not bool
                or type(row.get("truncated")) is not bool or not isinstance(row.get("text"), str)
                or not isinstance(row.get("answer"), str)):
            raise ValueError("Schema negative case không hợp lệ.")
        if not row["label"]:
            negatives.append(row)
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives) / len(negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives) / len(negatives)
    return {"weak": weak, "strict": strict}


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
        raise ValueError("rows phải là list.")
    selected = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str) or type(row.get("greedy")) is not bool:
            raise ValueError("Thiếu checkpoint hoặc greedy không hợp lệ.")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        if (not isinstance(row.get("family"), str) or not row["family"]
                or not isinstance(row.get("id"), str) or not row["id"]
                or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
                or type(row.get("truncated")) is not bool or not isinstance(row.get("text"), str)
                or not isinstance(row.get("answer"), str)):
            raise ValueError("Schema completion DAPO không hợp lệ.")
        selected.append(row)
    seen = set()
    by_id = {}
    for row in selected:
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("Cặp ID và sample_idx bị lặp.")
        seen.add(key)
        if row["id"] in by_id and by_id[row["id"]][0] != row["family"]:
            raise ValueError("Một ID thuộc nhiều family.")
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        if row["id"] not in by_id:
            by_id[row["id"]] = (row["family"], [])
        by_id[row["id"]][1].append(delta)
    if not by_id:
        return {}
    family_values = defaultdict(list)
    for family, values in by_id.values():
        family_values[family].append(sum(values) / len(values))
    return {family: sum(values) / len(values) for family, values in sorted(family_values.items())}
