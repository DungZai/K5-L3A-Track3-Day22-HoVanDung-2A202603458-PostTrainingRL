"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("n, c hoặc k ngoài miền hợp lệ.")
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
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or type(iters) is not int or iters <= 0 or type(seed) is not int):
        raise ValueError("Dict ID, iters hoặc seed không hợp lệ.")
    if any(not isinstance(task_id, str) or not task_id for task_id in a):
        raise ValueError("ID phải là chuỗi không rỗng.")
    if any(not _finite_number(value) for value in a.values()) or any(
            not _finite_number(value) for value in b.values()):
        raise ValueError("Giá trị bootstrap phải hữu hạn và không phải bool.")
    if any(not isinstance(family, str) or not family for family in families.values()):
        raise ValueError("Family phải là chuỗi không rỗng.")
    deltas = {task_id: a[task_id] - b[task_id] for task_id in a}
    if any(not math.isfinite(value) for value in deltas.values()):
        raise ValueError("Chênh lệch bootstrap không hữu hạn.")
    grouped = {}
    for task_id in sorted(deltas):
        grouped.setdefault(families[task_id], []).append(task_id)
    rng = random.Random(seed)
    samples = []
    total = len(deltas)
    for _ in range(iters):
        sampled_total = 0.0
        for family in sorted(grouped):
            ids = grouped[family]
            for _ in range(len(ids)):
                sampled_total += deltas[ids[rng.randrange(len(ids))]]
        samples.append(sampled_total / total)
    samples.sort()
    lo_index = math.ceil(0.025 * iters) - 1
    hi_index = math.ceil(0.975 * iters) - 1
    estimate = sum(deltas.values()) / total
    return estimate, samples[lo_index], samples[hi_index]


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple)) or not k_list
            or any(type(k) is not int or k <= 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("k_list phải chứa số nguyên dương duy nhất.")
    grouped = {}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        checkpoint, family, task_id = (row.get("checkpoint"), row.get("family"), row.get("id"))
        sample_idx, greedy, correct = row.get("sample_idx"), row.get("greedy"), row.get("correct")
        formatted, truncated, length = row.get("formatted"), row.get("truncated"), row.get("length")
        if (not isinstance(checkpoint, str) or not checkpoint or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id or type(sample_idx) is not int or sample_idx < 0
                or type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool
                or type(correct) is not int or correct not in (0, 1)
                or type(length) is not int or length < 0):
            raise ValueError("Schema hoặc miền của dòng metric không hợp lệ.")
        key = (checkpoint, task_id, sample_idx)
        if key in seen:
            raise ValueError("sample_idx bị lặp trong một checkpoint và ID.")
        seen.add(key)
        record = grouped.setdefault(checkpoint, {}).setdefault(task_id, {"family": family, "rows": []})
        if record["family"] != family:
            raise ValueError("Một cặp checkpoint và ID có nhiều family.")
        record["rows"].append(row)

    for checkpoint_rows in grouped.values():
        for record in checkpoint_rows.values():
            ordinary = [row for row in record["rows"] if not row["greedy"]]
            greedy_rows = [row for row in record["rows"] if row["greedy"]]
            if not ordinary or len(greedy_rows) != 1:
                raise ValueError("Mỗi ID cần ít nhất một mẫu thường và đúng một greedy.")
            if any(k > len(ordinary) for k in k_list):
                raise ValueError("k vượt số mẫu thường của một ID.")

    def metrics_for(records):
        all_rows = [row for record in records.values() for row in record["rows"]]
        ordinary_by_id = {task_id: [row for row in record["rows"] if not row["greedy"]]
                          for task_id, record in records.items()}
        greedy_rows = [row for row in all_rows if row["greedy"]]
        result = {f"pass_at_{k}": sum(pass_at_k(len(samples), sum(row["correct"] for row in samples), k)
                                       for samples in ordinary_by_id.values()) / len(ordinary_by_id)
                  for k in k_list}
        result.update(greedy_accuracy=sum(row["correct"] for row in greedy_rows) / len(greedy_rows),
                      format_rate=sum(row["formatted"] for row in all_rows) / len(all_rows),
                      truncation_rate=sum(row["truncated"] for row in all_rows) / len(all_rows),
                      mean_length=sum(row["length"] for row in all_rows) / len(all_rows))
        return result

    result = {}
    for checkpoint in sorted(grouped):
        records = grouped[checkpoint]
        summary = metrics_for(records)
        families_by_name = {}
        for task_id, record in records.items():
            families_by_name.setdefault(record["family"], {})[task_id] = record
        summary["by_family"] = {family: metrics_for(families_by_name[family])
                                for family in sorted(families_by_name)}
        result[checkpoint] = summary
    return result
