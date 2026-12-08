# MIND 15-field Recommendation

Kaggle notebook running full pipeline (reproduce version, tf): https://www.kaggle.com/code/vhutrdng/it4613-pipeline

Pipeline recommendation cho MIND-large, dùng 15 field title, abstract và
metadata, không dùng body.

Notebook Kaggle mẫu:

```text
deployment/kaggle/notebook/[IT4613] pipeline.ipynb
```

## Chạy trên Kaggle

Chọn GPU, bật Internet và clone repository:

```bash
git clone --branch main --depth 1 \
  https://github.com/vohuutridung/IT4613.git \
  /kaggle/working/IT4613

cd /kaggle/working/IT4613
```

### 1. Preprocess một lần

Raw data cần có ba thư mục:

```text
<data-root>/
├── MINDlarge_train/
├── MINDlarge_dev/
└── MINDlarge_test/
```

Mỗi thư mục cần `news.tsv`, `behaviors.tsv` và `entity_embedding.vec`.

```bash
bash deployment/kaggle/run.sh \
  --mode prepare \
  --data-root /kaggle/input/CHANGE_ME_RAW_MIND \
  --work-root /kaggle/working/mind15
```

Prepared bundle được tạo tại:

```text
/kaggle/working/mind15/prepared
```

Bundle dùng compact typed arrays/memmap, không tạo SQLite candidate database.
Impression/candidate/history được lưu bằng mảng số và offsets; news feature lưu
một lần theo DID. Bundle còn chứa vocab, word/entity matrices, train-DID
membership và manifest SHA-256. Save Version rồi tạo Kaggle Dataset từ thư mục
này để tái sử dụng.

Bundle v3 giữ toàn bộ token và entity được gắn nhãn trong title và abstract,
cùng toàn bộ lịch sử đọc trong `behaviors.tsv`. Với bundle v1 hoặc v2, hãy chạy
lại `--mode prepare` từ raw MIND với một `--work-root` mới rồi train từ đầu.

Bundle chưa qua neural encoder, nên vẫn dùng được khi đổi attention/DIN/MLP
nhưng giữ nguyên tokenizer, vocab, input lengths và field schema.

### 2. Train một model và tạo submission

```bash
bash deployment/kaggle/run.sh \
  --mode single \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --effective-batch 1024 \
  --batch-size 64 \
  --replicas 2 \
  --precision mixed_float16 \
  --work-root /kaggle/working/mind15
```

Output:

```text
/kaggle/working/mind15/recommendation_runs/partition-0/
/kaggle/working/mind15/submissions/partition-0-submission.zip
```

ZIP chỉ chứa `prediction.txt` theo format CodaLab:

```text
ImpressionID [Rank1,Rank2,...,RankN]
```

### 3. Train và submit riêng

```bash
# Train
bash deployment/kaggle/run.sh \
  --mode train \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --work-root /kaggle/working/mind15

# Predict from the trained checkpoint and create the ZIP
bash deployment/kaggle/run.sh \
  --mode submit \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --run-dir /kaggle/working/mind15/recommendation_runs/partition-0 \
  --predict-batch-size 128 \
  --output /kaggle/working/mind15/submissions/partition-0.zip \
  --work-root /kaggle/working/mind15
```

### So sánh thời gian train giữa truncated và full

Dùng cùng prepared bundle v3, GPU và các tham số train cho cả hai run.
Truyền `--input-limits configs/input_limits_legacy.json` để lấy giới hạn cũ
của token, history và entity. Bỏ cờ này khi bắt đầu run full. Dùng
`--work-root` riêng cho mỗi run.

```bash
bash deployment/kaggle/run.sh \
  --mode train \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --input-limits configs/input_limits_legacy.json \
  --work-root /kaggle/working/mind15-truncated
```

Các giới hạn là số nguyên dương. Có thể bỏ từng trường khỏi JSON để dùng
toàn bộ dữ liệu của trường đó. Cờ này cũng dùng được với `train-ensemble`,
`single` và `benchmark`. Resume, evaluate, submit và ensemble-submit đọc cấu
hình đã lưu cùng checkpoint. So sánh `elapsed_seconds` trong
`recommendation_runs/partition-0/training_progress.json` cho phần train.

### Ablation từng thành phần

Chọn một giá trị `--ablation` cho mỗi lần train. Dùng lại prepared bundle và
giữ cùng partition, seed, batch, precision và `--input-limits` cho tất cả các dòng.

| `--ablation` | Thay đổi | Số field |
| --- | --- | ---: |
| `full` | Full Model (Single) | 15 |
| `wo-din` | Đổi DIN trên lịch sử title, abstract và hai nhánh entity sang masked attention pooling theo vector lịch sử, không dùng query của bài ứng viên | 15 |
| `wo-pairwise` | Đưa 15 vector nối trực tiếp vào MLP, bỏ 105 tích vô hướng | 15 |
| `wo-user-id` | Bỏ `uid` | 14 |
| `wo-news-id` | Bỏ embedding DID của ứng viên (`did`) và lịch sử (`his_id`). DID vẫn dùng để tra nội dung và ghép kết quả với ứng viên | 13 |
| `wo-title` | Bỏ `cur_title` và `his_title` từ token title | 13 |
| `wo-entity` | Bỏ entity và entity type của title/abstract ở ứng viên và lịch sử | 11 |
| `wo-abstract` | Bỏ `cur_abstract` và `his_abstract` từ token abstract | 13 |
| `wo-category` | Bỏ category và subcategory của ứng viên và lịch sử | 11 |

Khi bỏ field, MLP nhận các vector còn lại và tích vô hướng giữa chúng.
Chạy ví dụ sau để train `wo-din` và lấy metric trên dev.

```bash
PREPARED=/kaggle/input/CHANGE_ME_PREPARED/prepared
WORK=/kaggle/working/mind15-ablation
VARIANT=wo-din
RUN="$WORK/recommendation_runs/ablations/$VARIANT/partition-0"

bash deployment/kaggle/run.sh \
  --mode train --ablation "$VARIANT" --partition 0 \
  --prepared-root "$PREPARED" --work-root "$WORK"

bash deployment/kaggle/run.sh \
  --mode evaluate --run-dir "$RUN" \
  --prepared-root "$PREPARED" --work-root "$WORK"
```

Run `full` nằm tại `$WORK/recommendation_runs/partition-0`. Khi resume bằng
`--mode train`, giữ cùng `--ablation` để chọn thư mục run. `evaluate` và `submit`
đọc variant và input limits từ `run_config.json` của `--run-dir`.

`evaluate` mặc định lưu `metrics-dev_new_did_masked.json` trong run. Dùng
`--eval-profile dev_raw` nếu baseline lấy từ dev không mask DID. Trong JSON,
`metrics.valid_groups_only` có `auc`, `mrr_all_positives`, `ndcg@5` và `ndcg@10`
trên thang 0–1. Nếu dòng Full Model lấy từ leaderboard test, tạo ZIP cho từng
dòng bằng `--mode submit --run-dir "$RUN"` và lấy metric từ cùng leaderboard.

### 4. Resume

```bash
bash deployment/kaggle/run.sh \
  --mode train \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --resume-run /kaggle/input/CHANGE_ME_OLD_RUN/partition-0 \
  --work-root /kaggle/working/mind15
```

### 5. Ensemble

```bash
# Train partitions 0..4
bash deployment/kaggle/run.sh \
  --mode train-ensemble \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --work-root /kaggle/working/mind15

# Predict, mean probability và tạo ZIP
bash deployment/kaggle/run.sh \
  --mode ensemble-submit \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --work-root /kaggle/working/mind15
```

Output:

```text
/kaggle/working/mind15/submissions/ensemble-submission.zip
```

### 6. Upload model lên Hugging Face

Tạo Kaggle Secret `HF_TOKEN`, sau đó nạp vào environment:

```python
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
```

```bash
bash deployment/kaggle/run.sh \
  --mode push-model \
  --run-dir /kaggle/working/mind15/recommendation_runs/partition-0 \
  --hf-repo vohuutridung/IT4613-HGY \
  --hf-folder experiments/partition-0 \
  --work-root /kaggle/working/mind15
```

Chỉ checkpoint và run metadata được upload.

Để predict trên Kaggle từ run đã upload, truyền `--hf-folder` thay cho
`--run-dir`:

```bash
bash deployment/kaggle/run.sh \
  --mode submit \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --hf-repo vohuutridung/IT4613-HGY \
  --hf-folder experiments/partition-0 \
  --work-root /kaggle/working/mind15
```

Lệnh tải metadata và checkpoint mới nhất của run vào `<work-root>/hf-cache`,
sau đó predict và tạo ZIP như khi dùng run local. Vẫn cần prepared bundle
tương ứng với checkpoint. Repo private cần `HF_TOKEN` có quyền đọc. Dùng
`--hf-revision` để chọn branch, tag hoặc commit (mặc định `main`). Thêm
`--predict-max-candidates 1000000` nếu chỉ muốn chạy smoke test.

Để predict ensemble từ Hugging Face, truyền thư mục cha chứa đủ
`partition-0` đến `partition-4`:

```bash
bash deployment/kaggle/run.sh \
  --mode ensemble-submit \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --hf-repo vohuutridung/IT4613-HGY \
  --hf-folder tf_2011/ \
  --predict-batch-size 8192 \
  --predict-replicas 2 \
  --work-root /kaggle/working/mind15
```

Runner lấy checkpoint mới nhất của mỗi partition từ cùng một revision,
predict lần lượt rồi gộp kết quả thành `submissions/ensemble-submission.zip`.

### Tạo ZIP Codabench từ prediction test đã lưu

Chạy cell sau từ thư mục gốc của repo trên Kaggle với Accelerator `None`
và Internet bật. Nạp `HF_TOKEN` nếu repo Hugging Face là private. Script dùng
năm file `model-{0..4}-test.csv.gz` và năm manifest đã lưu trên Hugging Face.

```bash
%%bash
set -euo pipefail

python -m pip install huggingface_hub pandas numpy

python -u scripts/ensemble_analysis.py \
  --hf-repo vohuutridung/IT4613-HGY \
  --hf-folder pred_tf0412 \
  --cache-dir /kaggle/temp/mind15-predictions \
  --output-dir /kaggle/working/mind15-submissions \
  2>&1 | tee /kaggle/working/ensemble-analysis.log
```

Thư mục `mind15-submissions` chứa 5 ZIP single-model và 26 ZIP ensemble,
mỗi ZIP chứa một `prediction.txt`. Ví dụ, `p0-p2.zip` xếp hạng theo trung bình
xác suất của partition 0 và 2. Script kiểm tra checksum và thứ tự candidate,
rồi tạo tất cả tổ hợp qua một lượt đọc CSV. Khi đã tải đủ file về máy,
dùng `--prediction-dir` trỏ vào thư mục chứa các prediction và manifest.

### Phân tích cold-start và độ dài lịch sử (E0–E5)

Dùng cùng phiên bản repo và cùng `prepared_v3` trong mọi notebook. E0 đọc
train, dev và test. E1–E5 dùng dev có nhãn. Khi predict, News ID của candidate
và User ID vắng trong train được map về UNK. Nhóm warm/cold được xác định trước
khi mask. Train News ID gồm cả tin từng xuất hiện trong candidate và lịch sử train.

#### Chạy song song trên Kaggle

Attach `prepared_v3` vào mỗi notebook và bật Internet cho các notebook GPU để
clone repo và tải checkpoint. Thư mục clone có thể nằm trong `/kaggle/temp`.
Nạp `HF_TOKEN` từ Kaggle Secrets nếu checkpoint HF là private.

Chọn **GPU T4 × 2** cho ba notebook predict. Từ thư mục gốc của repo, chạy đúng
một dòng tương ứng trong mỗi notebook. Ba notebook có thể chạy độc lập.

```bash
# Notebook GPU 1
python -u deployment/kaggle/cold_start.py predict --shards 3 --part 1

# Notebook GPU 2
python -u deployment/kaggle/cold_start.py predict --shards 3 --part 2

# Notebook GPU 3
python -u deployment/kaggle/cold_start.py predict --shards 3 --part 3
```

Mỗi notebook chạy cả base và các cấu hình E4 của model được giao, dùng hai T4
với global batch 2048. Checkpoint Full mặc định ở `tf_0412/partition-0`. Nếu
checkpoint nằm ở thư mục khác, truyền `--full-folder <thư-mục-HF>` cho part
chứa Full. Để cố định revision HF, truyền cùng `--hf-revision <commit>` trong
mọi notebook GPU. Có thể truyền `--run-root <recommendation_runs>` để dùng
checkpoint local.

Lưu outputs của các notebook GPU khi script in `[PART COMPLETE]`. Tại
notebook CPU, attach `prepared_v3` cùng các outputs này làm Input và chạy:

```bash
python -u deployment/kaggle/cold_start.py analyze --shards 3
```

Script tìm các part đã hoàn tất dưới `/kaggle/input`. Nếu đã lưu score theo cấu
trúc riêng, truyền `--reuse-dir <thư-mục-chứa-scores>` cho từng nguồn. Analyze
tự chạy E0 nếu chưa có. Có thể chạy riêng `python -u deployment/kaggle/cold_start.py stats`
trong lúc chờ GPU. Dùng `--allow-incomplete` để xem kết quả tạm khi còn thiếu part.

- Nếu có 5 notebook GPU, đổi `--shards 3` thành `--shards 5` ở mọi lệnh predict
  và analyze, với `--part 1` đến `--part 5`. Xem cách chia bằng lệnh
  `python deployment/kaggle/cold_start.py plan --shards 5`.
- E4 mặc định dùng cùng một mẫu cố định 20.000 impression. Để chọn toàn bộ dev
  cho E4, thêm `--history-impressions 0` ở cả predict và analyze. Giữ nguyên
  seed, bộ dữ liệu và tùy chọn lấy mẫu giữa các notebook.
- Rerun cùng part để tái sử dụng score đã hoàn tất. Nếu đổi session, attach
  output cũ. Với part chưa hoàn tất, đưa đường dẫn chứa `scores/` vào
  `--reuse-dir`. Script gom score tái sử dụng vào output part mới.
- Nếu chỉ dùng một notebook GPU, chạy
  `python -u deployment/kaggle/cold_start.py all` để thực hiện đủ E0–E5.

Outputs nằm trong `/kaggle/working/it4613-cold-start`. Mỗi `part-XX-of-YY` có
score, manifest, `predict.log` và `pipeline-events.jsonl`. Thư mục `report`
có `metrics.json`, CSV từng thực nghiệm, `E5-auc-drop.csv` và `timings.csv`.

Metric dùng rank như [MIND evaluate.py](https://github.com/msnews/MIND/blob/master/evaluate.py)
và lấy trung bình theo impression có đủ click và không click. Khi bằng
điểm, thứ tự candidate gốc xác định rank như bước submit. E1 và E5 lọc rồi xếp
hạng trong nhóm, nên CSV báo cả số impression hợp lệ và số mẫu bị loại.
Metric dùng thang 0–1, cột có hậu tố `_pp` dùng điểm phần trăm.


## Mode và tham số

Các mode:

- `prepare`: preprocess raw MIND.
- `train`: train một partition.
- `benchmark`: so sánh FP32, FP16 và FP16 + XLA trên các run độc lập.
- `single`: train một partition rồi tạo submission.
- `train-ensemble`: train partitions 0 đến 4.
- `submit`: chạy dự đoán từ checkpoint của một model và tạo ZIP submission.
- `ensemble-submit`: tạo ensemble submission.
- `push-model`: upload model lên Hugging Face.

Tham số chính:

- `--data-root`: raw MIND root.
- `--prepared-root`: prepared bundle.
- `--work-root`: output root, mặc định `/kaggle/working/mind15`.
- `--partition`: partition `0..4`.
- `--effective-batch`: effective batch size.
- `--batch-size` (alias `--microbatch`): microbatch **trên mỗi GPU**, mặc định `64`.
- `--predict-batch-size`: batch dự đoán **tổng trên các GPU**, mặc định `128`. Ví dụ batch `512` với hai GPU chia thành khoảng `256` candidates/GPU.
- `--predict-replicas`: số GPU cùng dự đoán từ một checkpoint, mặc định `1`. Chọn `2` để dùng cả hai T4. Mỗi GPU có model và graph riêng, hai worker chạy đồng thời rồi ghép probabilities đúng thứ tự đầu vào. `--replicas` vẫn điều khiển training.
- `--predict-max-candidates`: giới hạn số candidates mỗi model để smoke test predict, ví dụ `500000`. Dùng được với `--mode submit`, `single`, `ensemble-submit`. Kết quả ghi vào `predictions/model-0-test-smoke.csv.gz` (index tương ứng cho ensemble) rồi kết thúc trước bước tạo ZIP. Có thể dùng checkpoint smoke. Bỏ cờ này để chạy toàn bộ tập test và tạo submission.
- `--replicas`: số GPU cùng train một model, mặc định `2`; thiếu GPU sẽ báo lỗi.
- `--precision`: `mixed_float16` (mặc định) hoặc `float32`.
- `--prefetch-batches`: số batch CPU chuẩn bị trước, mặc định `2`; `0` để tắt.
- `--checkpoint-every`: lưu checkpoint mỗi N optimizer updates, mặc định `250`.
- `--train-step-xla` / `--no-train-step-xla`: thử XLA cho forward/backward của từng microbatch, mặc định tắt.
- `--seed`: random seed.
- `--max-updates`: giới hạn update **và thay đổi LR horizon** để chạy thử.
- `--max-impressions`: giới hạn số impressions train trước khi lấy candidates theo partition. Dùng cùng `--max-updates 5` để smoke test nhanh, gồm cả bước đếm partition. Số impressions khác số candidate examples.
- `--stop-after-updates-this-run`: dừng sau N updates trong phiên, giữ nguyên LR horizon của cả epoch.
- `--benchmark-updates`: số updates mỗi cấu hình khi `--mode benchmark`, mặc định `30`.
- `--resume-run`: checkpoint run cần resume.
- `--run-dir`: model run dùng để submit/upload.
- `--output`: đường dẫn submission ZIP.
- `--hf-repo`, `--hf-folder`: đích upload với `push-model`, thư mục một run với `submit`, hoặc thư mục cha của 5 run với `ensemble-submit`.
- `--hf-revision`: branch, tag hoặc commit trên Hugging Face dùng với `submit` và `ensemble-submit`.
- `--allow-partial`: cho phép dùng partial run.
- `--allow-cpu`: không bắt buộc GPU.
- `--dry-run`: chỉ in kế hoạch.

Smoke test predict song song trên hai T4:

```bash
bash deployment/kaggle/run.sh \
  --mode submit \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --partition 0 \
  --predict-replicas 2 \
  --predict-batch-size 512 \
  --predict-max-candidates 500000 \
  --work-root /kaggle/working/mind15
```

Cho phép nhìn thấy cả hai GPU (`CUDA_VISIBLE_DEVICES=0,1`, mặc định của `run.sh`).
Thiếu GPU được báo lỗi trước khi đọc checkpoint. Bỏ `--predict-max-candidates` để
dự đoán toàn bộ tập test và tạo ZIP. Batch cuối lẻ được chia thành các phần có
kích thước chênh nhau tối đa một candidate, và mọi candidate giữ nguyên vị trí
trong CSV. Log `[predict-memory]` và `inference_execution` có thông tin từng GPU.
Checkpoint từ phiên bản eager và graph trước đây dùng được khi chỉ khác các
phiên bản execution/CLI đã biết, các hash model/data/protocol còn lại vẫn phải khớp.

## Config mặc định

Config đầy đủ:

```text
configs/mind_no_body_15field.json
```

Training:

- Fields: `15 × 100`.
- MLP: `1024 → 512 → 256 → 1`.
- Loss: pointwise sigmoid BCE.
- Optimizer: Adam.
- Peak/min learning rate: `1e-3` / `1e-6`.
- Warmup: `10%`.
- Effective batch: `1024`; per-GPU microbatch: `64`; GPU replicas: `2`.
- Accumulation tự suy ra: `1024 / (64 × 2) = 8`; không có flag grad accumulation.
- Effective batch phải chia hết cho `batch-size × replicas`.
- Mixed precision FP16, FP32 loss/attention normalization/gradient accumulation và dynamic loss scaling.
- Ordered CPU prefetch `2` batches; vectorized memmap feature/history gathering.
- Bundle v3 gom candidate có độ dài lịch sử gần nhau trong mỗi effective batch. Mỗi GPU chỉ nhận input của microbatch đang chạy.
- Mỗi microbatch encode title và abstract một lần theo DID. Attention pooling trên token thật bỏ qua PAD, còn DIN vẫn tính riêng cho từng candidate.
- Ma trận tích vô hướng của 15 field được tính trong một phép nhân ma trận theo batch rồi lấy 105 cặp theo thứ tự cũ.
- Tích lũy gradient trên từng GPU và gộp sparse embedding gradient theo index sau mỗi microbatch. Các GPU đồng bộ gradient khi cập nhật Adam.
- Loss batch cuối được chuẩn hóa theo số candidate thực tế. GPU thiếu candidate ở lượt cuối dùng một dòng có trọng số loss bằng 0.
- Negative partitions: `5`.
- Default partition: `0`.
- Seed: `20261110`.
- Checkpoint mỗi `250` updates, giữ `2` checkpoint gần nhất; luôn lưu khi kết thúc phiên.
- Loss scale và bộ đếm scale được lưu cùng model/Adam/candidate cursor. Overflow FP16 sẽ tính lại cùng batch với scale thấp hơn, không tăng Adam/cursor/LR step.

Các flags hiệu năng và source fingerprint được khóa trong `run_config.json`.
Khi chuyển từ implementation cũ hoặc đổi batch/replicas/precision, dùng work-root mới;
checkpoint cũ không được resume trực tiếp. Có thể dùng lại prepared bundle v3
khi chỉ thay đổi các cấu hình chạy.

### Benchmark FP32 / FP16 / XLA trên cùng hai GPU

```bash
bash deployment/kaggle/run.sh \
  --mode benchmark \
  --prepared-root /kaggle/input/CHANGE_ME_PREPARED/prepared \
  --effective-batch 1024 --batch-size 64 --replicas 2 \
  --benchmark-updates 30 \
  --work-root /kaggle/working/mind15-benchmark
```

Mỗi case dùng một run mới, cùng seed/partition và LR horizon của cả epoch.
Kết quả nằm trong `benchmarks/benchmark_summary.json`; trường
`steady_state_candidates_per_second` bỏ qua 5 updates đầu để loại thời gian trace/compile.
Số đo này gồm chờ batch, train step và checkpoint định kỳ, không gồm khởi tạo/đếm
partition hoặc checkpoint cuối phiên. Adam JIT mặc định tắt. Flag XLA chỉ compile forward/backward của từng microbatch.
Lỗi XLA được ghi rõ; không tự bật XLA cho train chính. Không có submission từ benchmark. Dùng work-root mới khi benchmark lại.

CPU smoke test: thêm `--replicas 1 --precision float32 --allow-cpu`.
Multi-GPU runtime checks (trong môi trường TF 2.15.1 của Kaggle):

```bash
MIND_TEST_GPUS=1 /kaggle/working/mind15/python311-tf215/bin/python \
  -m unittest discover -s tests -p test_distributed_training.py
```

Nếu không đặt `MIND_TEST_GPUS`, test dùng hai logical CPU. Đặt thêm
`MIND_TEST_XLA=1` để kiểm tra khả năng compile sparse train step.

Độ dài đầu vào:

- Title, abstract và lịch sử đọc dùng toàn bộ dữ liệu. Bài ứng viên và từng
  bài trong lịch sử đóng góp toàn bộ entity của title và abstract. Khi train,
  token được gom theo DID dưới dạng mảng phẳng. Trục lịch sử và entity được
  pad theo độ dài thực tế của microbatch.
- Batch có bài dài hoặc nhiều lịch sử dùng thêm RAM và VRAM. Có thể giảm
  `--batch-size`, `--effective-batch` hoặc `--predict-batch-size` khi cần.

Masking:

- Dev mask seed: `1024`.
- Unseen dev DID mask ratio: `0.92`.
- Unseen test DID được map thành `UNK`.

Lệnh `evaluate` và bước `predict` khi tạo submission dùng cùng đường encode
text theo DID của training khi đọc bundle v3. Candidate có lịch sử dài gần
nhau được xếp cùng batch trong một cửa sổ nhỏ. Điểm được trả về theo thứ tự
candidate gốc trước khi tính metric hoặc ghi CSV. Khi predict trên nhiều GPU,
mỗi GPU dựng bảng token theo DID cho phần candidate của mình. Log predict
hiển thị `"text_encoding": "packed_by_did"` cho bundle v3.

## Logging

Live progress hiển thị stage, loss, learning rate, throughput, ETA và
checkpoint. Log được lưu tại:

```text
<work-root>/pipeline.log
<work-root>/pipeline-events.jsonl
<run-dir>/training_progress.json
```

## Kiểm tra

```bash
python3 -m unittest tests/test_kaggle_workflow.py
bash -n deployment/kaggle/run.sh
python3 deployment/kaggle/runner.py --help
```

Chi tiết kỹ thuật và đối chiếu upstream nằm trong `docs/`.
