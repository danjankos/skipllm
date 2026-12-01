# MI250 上的 PyTorch 訓練算子剖析

這次最大的可見差距出現在 PyTorch 的 `aten::mm`。它是 ATen 的矩陣乘法算子，包含線性投影與反向梯度中的矩陣乘法。在 DiamondHill 的 ROCm 環境，這批 graph capture 使用 rocBLAS，追蹤可見 gfx90a 的 Tensile GEMM kernel。兩台機器都有執行 FlashAttention 的前向與反向。

## 實測配置

| 項目 | DiamondHill | 本機 |
| --- | --- | --- |
| 裝置 | MI250 的單個 GCD，ROCm 裝置 0 | RTX 4090，CUDA 裝置 2 |
| 既有 conda 環境 | `~/anaconda3/envs/gemma4-cpu` | `/data/zhuoxu/miniconda3/envs/aris-vllm` |
| PyTorch | `2.12.0a0+git78258b9` | `2.11.0+cu130` |
| PyTorch 回報的建置版本 | HIP `7.14.60850` | CUDA `13.0` |
| BLAS 偏好 | `cublas`，在此 ROCm 環境使用 rocBLAS | `cublas` |

模型是完整 36 層的 Native Reader，`d=192`、12 個 Q 頭、3 個 KV 頭、`head_dim=16`、詞表 4,096。用 12 Mbit 任務的第 147 號種子取同一批輸入。原始 125 個實體的批次拆成 62 和 63，這裡取 62 個實體。參數為 FP32，前向用 BF16 autocast。兩個計時批次的形狀為 `62 × 36` 查詢與 `62 × 54` 報告。

## 耗時與歸因

輸入先放在 GPU，使用單裝置、已暖機的 graph replay。以 GPU event 計時 32 次並取平均。下表計入前向、loss、反向與梯度裁切，AdamW 另外執行。

| 批次 | MI250 單 GCD | RTX 4090 | 耗時比 |
| --- | ---: | ---: | ---: |
| 查詢，`62 × 36` | 44.13 ms | 11.96 ms | 3.69× |
| 報告，`62 × 54` | 45.55 ms | 14.92 ms | 3.05× |

用同一個查詢批次另跑一次暖機後的 eager step，讀取 `torch.profiler` 的 `self_device_time_total`。這組數字用於定位算子。原始追蹤同時列出 ATen 算子和底層 GPU kernel，彙總時應以其中一層為準，避免重複計時。

| PyTorch 算子 | 呼叫次數 | MI250 | RTX 4090 |
| --- | ---: | ---: | ---: |
| `aten::mm` | 492 | **18.526 ms** | **3.792 ms** |
| `aten::mul` | 549 | 5.058 ms | 1.546 ms |
| `aten::copy_` | 823 | 4.647 ms | 1.615 ms |
| `aten::_fused_rms_norm_backward` | 73 | 3.295 ms | 0.972 ms |
| `aten::_flash_attention_forward` | 36 | 1.829 ms | 0.634 ms |
| `aten::_flash_attention_backward` | 36 | 2.365 ms | 1.954 ms |

MI250 的 graph trace 中，名稱含 `MT64x128x16_MI32x32x8x1` 與 `ISA90a` 的一種 GEMM kernel 被呼叫 91 次，合計 6.91 ms。完整 kernel 名稱在原始 JSON。另將 GQA 的 K/V 頭手動展開後強制執行 FlashAttention，查詢批次反而由 44.13 ms 變成 46.06 ms。負載取樣期間，MI250 的 SCLK 為 1,700 MHz，核心接面溫度 38–41°C，裝置使用率為 100%。這些數字適用於這次的短序列、窄模型與軟體環境。 [原始計時與算子追蹤](../results/native-reader/capacity/mi250-12mbit-profile.json)

## BLAS API 與權重梯度熱點

用同一個 `62 × 36` 批次開啟 `ROCBLAS_LAYER=9` 和 `HIPBLASLT_LOG_LEVEL=5`。現行 `cublas` 偏好下有 492 筆 `rocblas_gemm_ex`，底層逐筆記為 `rocblas_gemm_tensile_backend`。已載入的 `libhipblaslt.so.1.4` 當步只有 handle 初始化紀錄。指定 `cublaslt` 的對照則有 492 筆 `rocblaslt_matmul`，確認記錄能辨識兩條路徑。 [rocBLAS 記錄說明](https://rocm.docs.amd.com/projects/rocBLAS/en/docs-7.0.2/how-to/logging-in-rocblas.html) · [hipBLASLt 記錄說明](https://rocm.docs.amd.com/projects/hipBLASLt/en/docs-6.4.2/logging-heuristics.html)

| 同一查詢步的 492 次 GEMM | rocBLAS／Tensile | hipBLASLt |
| --- | ---: | ---: |
| 前向 | 4.05 ms | 5.05 ms |
| 輸入梯度 `dX` | 2.96 ms | 4.60 ms |
| 權重梯度 `dW` | **11.60 ms** | **6.24 ms** |
| 合計 | 18.61 ms | 15.90 ms |

最熱的 72 次是各層 Q／O 投影的 `dW = dYᵀX`。兩個 BF16 運算元為 `[192,2232]`（stride `(1,192)`）及 `[2232,192]`（stride `(192,1)`）。rocBLAS 為 `192 × 192` 的輸出選 `64 × 128` tile 和 `GlobalSplitU=1`，所以這個 HIP kernel 把長度 2,232 的歸約留在各 tile 內。`rocprofv3` 實測全域 grid `(768,2,1)`、workgroup `(256,1,1)`，共 6 個 workgroup。單 GCD 有 104 個 CU，這個 dispatch 同時最多只有 6 個 CU 可分到工作。hipBLASLt 換用 `32 × 32` tile，實測得到 36 個 workgroup，這個 GEMM 的平均時間由 **74.59 µs** 降至 **29.30 µs**。 [Tensile kernel 參數](https://rocm.docs.amd.com/projects/Tensile/en/docs-7.1.1/src/conceptual/kernel-parameters.html) · [MI250 GCD 規格](https://rocm.docs.amd.com/en/latest/reference/gpu-arch/mi250.html)

用 GCD 0 交錯跑 `rocBLAS → hipBLASLt → hipBLASLt → rocBLAS`，六種批次尺寸依每輪實際出現頻率加權，前反向 graph replay 平均為 **45.86 ms／46.34 ms**。部分前向、輸入梯度與報告批次抵銷了 `dW` 的改善。hipBLASLt 在同一條 stream 暖機並錄製時通過六種批次的短測。GCD 6 的 `62 × 36` 交叉確認中，同 stream 成功，改用另一條 stream 錄製則重現錯誤 900 並逾時。單形狀的改善可以用來選調優目標，整輪收益仍以完整批次分布計算。 [API 計數、精確 kernel 名稱、grid 與交錯實測](../results/native-reader/capacity/mi250-blas-dispatch.json)

原始 API trace、`rocprofv3` CSV 和短測程式位於 `DiamondHill:/media/PM4500/skipllm/capacity-12mbit/logs/blas-sidework/`。

## GEMM 調優參照

下表是在 MI250 單 GCD 上對 BF16 `F.linear` 前向做的獨立 eager 微基準。形狀為 `M, K, N`，也就是輸入 `[M,K]` 與權重 `[N,K]`。兩欄是 PyTorch 的 BLAS 偏好，實際 kernel 可再用 profiler 確認。

| 代表投影 | `M, K, N` | `cublas` 偏好 | `cublaslt` 偏好 |
| --- | --- | ---: | ---: |
| Query | `2232, 192, 192` | 16.00 µs | 28.94 µs |
| FFN Gate/Up | `2232, 192, 1152` | 18.56 µs | 28.63 µs |
| FFN Down | `2232, 576, 192` | 53.79 µs | 29.57 µs |
| 詞表投影 | `1984, 192, 4096` | 43.72 µs | 55.46 µs |

目前訓練入口在 HIP graph 模式設定 `torch.backends.cuda.preferred_blas_library("cublas")`，並使用同一條 stream 暖機和錄製。上表的 `cublaslt` 數字來自 eager，只含各代表形狀的前向矩陣乘法。 [訓練入口與 Graph 實作](../native_reader_capacity.py)

## 重現

在 DiamondHill 用既有環境跑兩輪 12 Mbit 單 GCD 基準。每次試新配置可換一個 `--branch`，方便保留前次記錄。

```bash
cd /media/PM4500/skipllm/capacity-12mbit
ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/anaconda3/envs/gemma4-cpu/bin/python -u native_reader_capacity_wsd.py \
  full36 --seed 147 --entities 37500 --exposures 2 --cuda-graphs \
  --wsd-decay 600 630 --branch local-kernel-tuning-dp1
```

抓同一個 `62 × 36` 批次的 ATen GPU 時間時，可在同目錄用同一個 Python 執行下列程式。`torch.cuda` 是 ROCm 版 PyTorch 也使用的裝置介面。

```python
import torch
from torch.profiler import ProfilerActivity, profile

import native_reader_capacity as cap

torch.set_num_threads(1)
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
if torch.version.hip:
    torch.backends.cuda.preferred_blas_library("cublas")

db = cap.fact_table(37500, 147)
batches = cap.update_batches(db, 147, 1, 125, "queries", 2, 1)
ids, targets, select = next(
    (ids, targets, select)
    for ids, targets, select, weights, _ in batches
    if weights is None and ids.shape == (62, 36)
)
net = cap.model("full36", 147).to(device)
optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, betas=(0.9, 0.95), fused=True)
x = torch.as_tensor(ids, device=device)
y = torch.as_tensor(targets.copy(), device=device)
positions = torch.arange(x.shape[1], device=device)[select]

def step():
    optimizer.zero_grad(set_to_none=True)
    cap.backward(net, (), x, y, positions, None)
    optimizer.step()

for _ in range(4):
    step()
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
    step()
    torch.cuda.synchronize()

ops = [row for row in trace.key_averages() if row.key.startswith("aten::")]
for row in sorted(ops, key=lambda row: row.self_device_time_total, reverse=True)[:15]:
    print(f"{row.key:40s} {row.count:4d} {row.self_device_time_total / 1000:8.3f} ms")
```

同一負載的單 GCD、DP2 和 DP4 吞吐，以及兩台主機的梯度校驗，記在資料並行實測中。 [DP 實測](../results/native-reader/capacity/dp-12mbit.json)

## 整步訓練優化

實驗入口沿用同一個 36 層、`d=192` 模型與 12 Mbit 資料。以完整資料輪計時，每輪包含 750 次更新、180 萬個輸入 tokens 和 120 萬個事實監督位置。計時從暖機後開始，包含資料準備、前反向、梯度裁切與 AdamW。 [獨立基準程式](../native_reader_capacity_step_bench.py)

整步的主要收益來自用 `torch.compile`／Inductor 融合 RMSNorm、型別轉換、RoPE 和 SwiGLU。其後把 72 組同形狀的 Q／O 權重梯度集中成 batched GEMM。共享 KV 寫好後，Reader 只處理需要監督的連續後綴 query，仍能讀完整 KV，使用右下對齊的因果遮罩。組合版開啟 `emulate_precision_casts`，保留編譯區域的低精度捨入。 [PyTorch 區域編譯文件](https://docs.pytorch.org/tutorials/recipes/regional_compilation.html)

| 同一份完整 checkpoint 續訓到第 331 輪，MI250 GCD 2 | 加權完整更新 | 整輪 | 單欄位回憶 |
| --- | ---: | ---: | ---: |
| 原路徑 | 47.03 ms | 35.10 s | 7,944／8,192 |
| 融合＋Reader 後綴＋批次權重梯度 | **31.60 ms** | **23.86 s** | 7,940／8,192 |

兩組都從第 330 輪的 FP32 權重與 AdamW 狀態接跑，使用固定 LR `1e-4`。MI250 整輪快 **1.47×**，由 51.3k 增到 75.4k tokens/s。六種代表批次的最大梯度相對 L2 差異為 6.61%，最小梯度 cosine 為 0.9978。回憶測量涵蓋單 checkpoint 的一次續訓。

在匯出的第 330 輪 BF16 權重上另重置 AdamW 做篩選，同一組 750 次更新中，MI250 單 GCD 的原路徑為 34.97 s，只做跨層權重梯度批次化得 31.85 s，只做融合得 26.46 s。組合版在同一 GCD 的重測是 34.89 s 到 23.75 s。RTX 4090 的同卡測量從 9.89 s 到 7.56 s（1.31×），加權完整更新從 13.12 ms 到 10.00 ms。 [全部變體、數值校驗與實際吞吐](../results/native-reader/capacity/mi250-step-perf.json)

DiamondHill 上最終比對使用下列參數。對照組的 method 為 `baseline`，取相同的 `--checkpoint` 和 `--train-exposure`。

```bash
cd /media/PM4500/skipllm/capacity-12mbit
ROCR_VISIBLE_DEVICES=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/anaconda3/envs/gemma4-cpu/bin/python -u native_reader_capacity_step_bench.py \
  fused-compact-grouped --preserve-casts --train-exposure \
  --checkpoint logs/step-perf/reader36-e330-resume.pt
```

## 跨層融合與完整權重梯度批次化

在上一版的融合路徑上再做兩項改動。將 FFN 後的殘差相加與下一層的 attention RMSNorm 放進同一個 Inductor 區域，並把可批次化的權重梯度從 72 個 Q／O 投影擴到 163 個線性投影。各投影仍保留自己的權重與梯度。詞表投影與 tied embedding 照原方式累加梯度。六種批次的加權方式為 `75 / 225 / 75 / 75 / 225 / 75`，依序對應 62 與 63 個實體各配長度 30、36、54。

| 第 331 輪，同一 GCD 4 | 加權完整更新 | 整輪 | 單欄位回憶／8,192 |
| --- | ---: | ---: | ---: |
| 原路徑 | 47.05 ms | 35.12 s | 7,944 |
| 上版融合 | 31.55 ms | 23.67 s | 7,940 |
| 上版＋跨層 RMSNorm | 26.46 ms | 19.80 s | 7,957 |
| 上版＋完整權重梯度批次化 | 28.37 ms | 21.07 s | 7,943 |
| 兩項合用 | **23.05 ms** | **17.17 s** | **7,945** |

上版與兩項合用以 A/B/B/A 交錯，各取兩次暖機後的整輪均值。兩項合用相對上一版縮短約 27.5% 的整輪時間，相對原路徑快 2.05×。RTX 4090 的原路徑為 9.89 秒，兩項合用約 7.53 秒。兩台主機的第 330 輪 checkpoint 逐位元組相同，均還原了 FP32 權重與 AdamW 狀態。單 GCD 對單 4090 的整輪差距由 3.55× 縮到約 2.28×。MI250 六種批次的最大梯度相對 L2 差異為 6.63%，最小 cosine 為 0.99781。回憶分數與梯度對照來自這一次續訓協定。 [逐批計時與數值校驗](../results/native-reader/capacity/mi250-step-hotspots.json)

### 兩台主機的 kernel 時間

MI250 使用 `rocprofv3` 加 ROCTx 標記，在獨立程序追蹤每種形狀已暖機的一次 graph replay，另標記 AdamW 更新。RTX 4090 使用 PyTorch profiler，每種形狀平均三步，扣除與實際 AdamW kernel 重複的 `Optimizer.step` 事件。這裡的數字是依六種形狀加權的 GPU kernel 時間加總。整輪與完整更新的時間另由關閉追蹤的計時取得。

| 每步 GPU kernel 加總 | MI250 原路徑 | MI250 上版 | MI250 兩項合用 | 4090 兩項合用 |
| --- | ---: | ---: | ---: | ---: |
| 逐元素運算與正規化 | 13.09 ms | 9.48 ms | **8.61 ms** | 2.32 ms |
| 相加與轉型 | 8.53 ms | 4.57 ms | **0.14 ms** | <0.01 ms |
| GEMM 與 split-K 歸約 | 15.91 ms | 11.18 ms | **6.89 ms** | 2.80 ms |
| 複製與張量打包 | 6.25 ms | 3.02 ms | 3.45 ms | 1.77 ms |
| FlashAttention | 3.57 ms | 3.37 ms | 3.35 ms | 2.39 ms |
| 全部 GPU kernels | **48.56 ms** | **32.82 ms** | **23.66 ms** | **10.18 ms** |
| 每步 kernel dispatch 數 | 3,239 | 1,832 | **1,453** | 1,577 |

兩項合用後，RMSNorm 反向中一個歸約 kernel 合計 2.07 ms，SwiGLU 反向合計 1.85 ms。兩台主機剩餘的 kernel 時間差有約 78% 落在逐元素、正規化與 GEMM。用單個 `62 × 36` 批次補做 eager ATen 追蹤時，最新路徑的 GEMM 前向為 3.58 ms，輸入梯度為 3.00 ms，批次化與詞表權重梯度合計 1.07 ms。光是 FFN down projection 的前向在這個批次就佔 1.99 ms。

單獨將 FFN down 前向的 BLAS 偏好設為 hipBLASLt，在 GCD 4 跑完第 331 輪花 16.81 秒，比同 GCD 的兩項合用均值省 2.1%。該組最大的單批次梯度相對 L2 差異為 11.16%。

### 固定形狀編譯

每個資料輪只用六種批次形狀，因此在同樣的融合區域中改用靜態形狀編譯，讓 Inductor 為各形狀產生專用 kernel。GCD 6 以動態、靜態、靜態、動態順序交錯復測。RTX 4090 各配置各跑兩次。

| 第 331 輪 | 動態編譯，整輪 | 固定形狀，整輪 | 固定形狀，加權完整更新 | 固定形狀，回憶／8,192 |
| --- | ---: | ---: | ---: | ---: |
| MI250 單 GCD | 17.13 s | **14.54 s** | **19.20 ms** | 7,954 |
| RTX 4090 | 7.53 s | **7.28 s** | **9.52 ms** | 7,947 |

MI250 靜態形狀的兩次整輪為 14.63、14.44 秒。單 GCD 對單 4090 的整輪差距縮到 **2.00×**，MI250 原路徑同負載耗時 35.12 秒。時間涵蓋暖機後的一輪訓練，首次啟動會為各尺寸另外編譯並擷取 graph。

| 固定形狀版，每步 GPU kernel 加總 | MI250 | 4090 | 差距 |
| --- | ---: | ---: | ---: |
| GEMM 與 split-K 歸約 | 6.69 ms | 2.81 ms | 3.87 ms |
| 逐元素運算與正規化 | 5.71 ms | 1.84 ms | 3.87 ms |
| 複製與打包 | 3.41 ms | 1.76 ms | 1.65 ms |
| FlashAttention | 3.08 ms | 2.40 ms | 0.69 ms |
| 全部 GPU kernels | 20.26 ms | 9.71 ms | 10.55 ms |

靜態形狀在 MI250 上保留約 1,453 次 dispatch，將逐元素與正規化耗時從 8.61 ms 降到 5.71 ms。其中 RMSNorm 反向的歸約從 2.07 降到 1.22 ms，SwiGLU 反向從 1.85 降到 1.09 ms。兩台主機剩下的主要差距各約 3.9 ms，分別來自 GEMM 和逐元素運算與正規化。

### 資料並行

| 第 331 輪，固定全域批次與更新次數 | 整輪 | 整體吞吐 | 單欄位回憶／8,192 |
| --- | ---: | ---: | ---: |
| 4 GCD 原路徑，FP32 歸約 | 22.36 s | 80.5k tokens/s | 7,943 |
| 4 GCD 兩項合用，FP32 歸約 | 11.94 s | **150.8k tokens/s** | 7,956 |
| 4 GCD 兩項合用，BF16 歸約 | 11.54 s | **156.0k tokens/s** | 7,950 |
| 4 GCD 固定形狀，FP32 歸約 | 10.86 s | **165.7k tokens/s** | 7,943 |
| 4 GCD 固定形狀，BF16 歸約 | 10.61 s | **169.7k tokens/s** | 7,941 |

四個 GCD 的數字是資料並行總吞吐。在這套測試中，一張固定形狀編譯的 RTX 4090 約為 247.1k tokens/s。獨立 benchmark 使用以下命令重現單 GCD 最快路徑。以 `torch.distributed.run --standalone --nproc-per-node 4` 啟動相同程式會沿用全域批次的切片與歸約。

```bash
cd /media/PM4500/skipllm/capacity-12mbit
ROCR_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ~/anaconda3/envs/gemma4-cpu/bin/python -u native_reader_capacity_step_bench.py \
  fused-compact-grouped --preserve-casts --cross-layer-norm --group-all-gradients \
  --static-shapes --checkpoint logs/step-perf/reader36-e330-resume.pt --train-exposure
```

重抓單一形狀的 HIP trace 時，以 `--roctx-case 1` 取代 `--train-exposure`，並在 Python 命令前加上 `rocprofv3 --kernel-trace --marker-trace --output-format csv -d out -o step --`。原始 CSV、輸出與彙總程式位於 `DiamondHill:/media/PM4500/skipllm/capacity-12mbit/logs/step-hotspots/`。
