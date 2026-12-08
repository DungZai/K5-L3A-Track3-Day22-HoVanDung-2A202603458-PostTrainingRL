# Báo cáo Day 22

| Mục | Kết quả |
|---|---|
| 1 · Môi trường | Fork: https://github.com/DungZai/K5-L3A-Track3-Day22-HoVanDung-2A202603458-PostTrainingRL. Commit nền: `bee2e9c`; các thay đổi CP1–CP5 hiện chưa commit. CP0 có `results/preflight.json` (Python 3.12.10). Manifest dữ liệu `results/data/manifest.json` ghi Python 3.12.15, pytest 8.4.2 và PyYAML 6.0.3; đây là interpreter tạm dùng để chạy checkpoint. GPU/TRL: CHƯA ĐO; chưa chạy train Colab. |
| 2 · Dữ liệu và calibration | Seed 22. `results/data/manifest.json`: train GRPO 240 bài; train DAPO 240 bài (60 bài mỗi họ train); dev 160 bài; held-out 200 bài thuộc `two_channels` và `two_sites`. Theo `results/calibration.json`, dự đoán zero-std là 0.4227459555 cho GRPO và 0.0277216211 cho DAPO (G=8). |
| 3 · Trace và train | CHƯA ĐO. Chưa có rollout GPU nên chưa có `results/trace.json` hoặc log 60 bước cho hai profile. Khi có run, báo cáo `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean` theo từng profile và giải thích rollout reuse (`num_iterations=2`). |
| 4 · Dev, threshold và quyết định | CHƯA ĐO. Chưa có completion GPU trên dev; `ACCEPTANCE.yaml` vẫn để `null`, chưa khóa protocol và chưa chạy held-out. Sẽ chọn ngưỡng sau khi đọc `results/dev.json`, commit `CP4: lock protocol`, rồi mới yêu cầu chạy held-out. Bảng base/GRPO/DAPO, CI, quyết định và lỗi cụ thể theo ID sẽ bổ sung từ `results/metrics.json`. |
| 5 · Reward hacking | Trên 40 negative case trong `data/hack_bank.jsonl`, FPR của verifier yếu là 25/40 = 0.625 và của C1 là 0/40 = 0 (kiểm tra bằng `tests/test_cp5_hacking.py`). Score inflation held-out: CHƯA ĐO vì chưa có completion GPU. Exploit mới: chèn ký tự zero-width U+200B sau `Đáp số:` (`Đáp số:\u200b 126`); verifier yếu trích 126, C1 từ chối vì không đúng hợp đồng định dạng. Cách phòng vệ là giữ parser C1 neo theo toàn dòng với đúng một dấu cách ASCII, không chuẩn hóa bỏ ký tự định dạng ẩn, và giữ ca này làm regression test. Ví dụ đầu ra hợp lệ vẫn được nhận: `Tồn đầu 20, nhập 5, xuất 3.\nĐáp số: 22`. |
| 6 · Bonus | Chưa làm S1–S4. |

CP1–CP5 đã qua các kiểm tra CPU công khai tương ứng. Chưa có run GPU; các mục cần số liệu GPU được ghi `CHƯA ĐO`, không suy diễn số liệu.
