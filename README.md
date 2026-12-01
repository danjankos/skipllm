# Gemma 4 動態深度實驗

12.8 Mbit 報告實驗的多種子結果、母權重格式稽核與重跑命令已彙整。[閉卷報告複驗](docs/native-reader-12p8-report-replication.md)

使用本地 `models/gemma-4-E2B-it` 進行無訓練的文字推理實驗。Gemma 4 E2B-IT 的前 15 層皆寫入各自的 KV 快取。後 20 層的滑動視窗與全注意力分別讀取第 13、14 層的 KV，層索引從 0 起算。跳層以恆等映射略過整個共享層，包括 Attention、FFN、PLE 與層縮放。固定前綴始終完整執行。

## 原生 36 層共享 KV 與 selector 速度上限

三種從零訓練的模型皆有 247,388,928 個參數，寬 768，12 個 Query heads、3 個 KV heads。Dense 的 36 層各自寫入 KV。兩組共享模型的前 18 層保留獨立的因果自注意力，再從固定前綴輸出投影出一組全域 KV，供後 18 層 Reader 讀取。省下的 17 對 K/V 投影參數分配至後 17 層的 SwiGLU，因此全深度矩陣乘法 FLOPs 相同。兩個種子各自從隨機初始化訓練，六次均讀取完全相同的 3,145,728 個輸入 tokens。彈性組在一個 minibatch 內共用隨機連續遮罩，保留最後三層，訓練平均執行 30.57 層。完整深度組執行 36 層。此共享全域 KV 設計取自 [YOCO](https://arxiv.org/abs/2405.05254)，此處的前綴使用全因果自注意力。[資料登錄](results/native-reader/design.json) · [模型實作](native_reader_model.py)

同一批 128 篇 C4 驗證摘錄共 43,937 UTF-8 bytes。以下數值為兩種子平均 BPB。算術、變數追蹤及三種長度的 passkey 各有 96 題，用自由生成的最終數字評分。

| 預訓練方式 | 全深度 BPB | 跳 7 層 | 跳 11 層 | 跳 15 層 |
|---|---:|---:|---:|---:|
| Dense | 2.46866 | — | — | — |
| 固定深度共享 KV | 2.45906 | 2.47372 | 2.49912 | 2.54752 |
| 結構化跳層共享 KV | 2.45302 | 2.45308 | 2.45406 | 2.46048 |

相對各自全深度，跳 11 層的 BPB 代價分別為 +0.04006 和 +0.00104。固定兩個種子、按文章配對 bootstrap 的 95% 區間分別為 [0.03616, 0.04420] 和 [0.00013, 0.00194]。Dense 全深度算術在兩個種子各答對 3/96、1/96，三種長度的檢索均為 0/96。此預算可觀察文本損失對路徑的敏感度，仍不足以衡量保留推理能力的跳層率。兩種共享模型的兩個種子都通過固定歷史上的非單調快取與恢復全深度 logits 逐值相等檢查。[逐路徑結果](results/native-reader/report.json) · [自由生成與快取檢查實作](native_reader_eval.py)

獨立以 BF16 隨機權重、不同層各自載入權重，在 RTX 4090 上做 batch 1 decode。大模型形狀為寬 4,096、5,120，詞表 32,768，GQA 比例 4:1。每條件用 128 或 2,048 tokens 預填，再解碼 32 tokens。計時包含詞表投影及 argmax。以下取 2,048 前綴，各值相對同寬度的完整共享路徑。固定路徑計時七次，另外交錯長短路徑計時五次，各取中位數。混合路徑預先提供選擇，實際 selector 的計時仍待測。

| 寬度 | 全深度 ms/token | 全部跳 7 層 | 全部跳 11 層 | 全部跳 15 層 | 半數 token 跳 11 層，交錯實測 |
|---|---:|---:|---:|---:|---:|
| 4,096 | 17.59 | 1.23× | 1.41× | 1.60× | 1.170× |
| 5,120 | 25.99 | 1.23× | 1.42× | 1.67× | 1.174× |

以完整和跳 11 層兩條路徑選擇，按固定路徑延遲推算，達到 1.20× 需有 57.3% 和 56.3% 的 token 分別在兩種寬度上走短路徑。寬 4,096 的最大 15 層遮罩在另一次交錯測試的全短端點量到 1.65×，可見不同測次的差異。本輪結束於短程預訓練與速度掃描。[速度曲線](results/native-reader/selector-ceiling.png) · [逐輪原始計時](results/native-reader/speed) · [報告程式](native_reader_report.py)

### 高密度算術、狀態追蹤及檢索續訓

三種架構從同一種子 12891 的各自 315 萬 token 檢查點續訓。第一階段每組新增 503,316,480 個輸入 tokens，5,120 次更新，每批 96 個 1,024-token 視窗。三組的序列與答案監督位置相同。彈性組在 36 層中平均執行 29.54 層。Dense 與彈性組分別在四張、三張 RTX 4090 訓練，固定共享組使用四張 MI250。各組的自然語言建模損失與合成任務答案損失按 0.25 和 0.75 加權。訓練雜湊分區排除開發與確認提示，確認題在訓練早期鎖定，每項 96 題。算術為兩位數加減兩步運算，檢索從三個候選色碼中按 key 回答三位數。16、128、512 為填充詞數；確認題對應的完整提示分別為 51–61、224–250、827–880 tokens。[資料配置](results/native-reader/high-density/data.json) · [執行環境](results/native-reader/high-density/runtime.json) · [題目與路由規則](results/native-reader/high-density/oracle-design.json)

路由比較使用相同 36 層彈性模型的完整或居中跳層路徑，均保留最後三層。各任務獨立設定短路徑配額，依每條實際生成軌跡計入首個輸出與 EOS。損失排序參考正解 token，熵排序使用短路徑詞表分布。另以 batch 1 枚舉兩路徑在每個實際前綴可得到的貪婪輸出，最多生成八個 tokens，按相同數字判讀器評分，再用動態規劃求出給定配額下答對題數的上限。[數字答案上界規格](results/native-reader/high-density/exact-oracle-design.json) · [路由與上界實作](native_reader_oracle.py)

在 MI250 上另以兩個目標寬度測量預先排定的 40-token 解碼。上下文為 2,048 tokens，batch 1。寬 4,096、5,120 在 60% 跳 11 層時分別實測 1.205×、1.211×，在 45% 跳 15 層時為 1.210×、1.216×。此計時包含 LM head 與 argmax。數字題的提示較長、回答只有數個 tokens，因此另記錄從 20 至 850 tokens 提示的完整 prefill 耗時，以便估計單請求收益。[寬 4,096 配額實測](results/native-reader/high-density/threshold-width-4096.json) · [寬 5,120 配額實測](results/native-reader/high-density/threshold-width-5120.json) · [短回答計時實作](native_reader_task_speed.py)

每組新增 5.03 億 tokens 後，Dense 的開發集算術及三檔檢索依序為 94、95、96、95/96，達到預定門檻。第一批確認題中，Dense 五項依序為 95、96、96、96、96，固定共享 36 層全數為 96。固定共享直接跳 15 層後為 9、35、14、22、12，彈性組全深度為 96、79、82、70、67，靜態跳 15 層為 96、77、81、66、68。彈性組在 45% 的 token 跳 15 層時，正解損失排序為 96、81、83、74、75。模型完整路徑對檢索的基礎能力限制了這個檢查點的絕對分數。B1 枚舉在最長檢索的相同配額下亦最多答對 75 題。C4 完整／跳 11／跳 15 的 BPB 為固定共享 1.927／2.099／2.269、彈性組 1.957／1.957／1.977。[首批確認題與配對](results/native-reader/high-density/evaluated-5120/report.json) · [首批短路徑比例曲線](results/native-reader/high-density/evaluated-5120/oracle-accuracy.png)

追加對照將同一段紀錄分別詢問三個 key、同一串操作分別讀取三個變數，並加入答案相鄰的算術題。三組沿用相同資料與模型形狀，重設 AdamW，按任務對數字交叉熵加權。第一個候選檢查點（新增 31,457,280 tokens）已使 Dense 與彈性組的全深度開發算術和三檔檢索均達 82/96，隨即鎖定。比較的三份權重各見過 537,919,488 tokens。彈性組在同一批開發題的中、長檢索分別新增 37、26 題，丟失 0、1 題。Dense 的開發算術丟失 12 題。第二批確認題與第一批及開發題互斥，每欄 96 題。[資料配置與事先選擇規則](results/native-reader/high-density/extension1/runtime.json) · [權重雜湊](results/native-reader/high-density/extension1/evaluated-weights.json)

| 第二批確認題 | 算術 | 變數追蹤 | 短檢索 | 中檢索 | 長檢索 |
|---|---:|---:|---:|---:|---:|
| Dense 36 層 | 74 | 96 | 91 | 95 | 94 |
| 固定共享 36 層 | 96 | 96 | 96 | 96 | 96 |
| 固定共享，全部跳 15 層 | 8 | 34 | 52 | 47 | 41 |
| 彈性 36 層 | 96 | 67 | 95 | 94 | 93 |
| 彈性，全部跳 15 層 | 96 | 67 | 92 | 93 | 93 |
| 彈性，70% 跳 15 層，淺路徑熵排序 | 96 | 68 | 95 | 94 | 93 |
| 彈性，80% 跳 15 層，正解損失排序 | 96 | 69 | 95 | 95 | 94 |

60% 跳 11 層與 45% 跳 15 層時，熵排序各自對 480/480 題產生與彈性全深度相同的最終數值。70% 跳 15 層時為 479/480 相同，新增答對一題、丟失零題；80% 時新增一題、丟失兩題，三題都是變數追蹤。正解損失排序在 80% 時新增四題、丟失零題。B1 枚舉在該配額的五項最佳分數同為 96、69、95、95、94。設計只涵蓋這兩條路徑、單一續訓種子及短數字回答。全深度共享模型保住了 96/96 的狀態追蹤，彈性組在同題全深度為 67/96。MI250 的寬 4,096／5,120 解碼在 70% 預排跳 15 層時實測為 1.369×／1.381×。計入完整 prefill、數個答案 tokens，以代表性提示長度和實測分項延遲換算，算術為 1.23×／1.25×，最長檢索約 1.13×。這些數值供估算 selector 的開銷預算。[確認結果](results/native-reader/high-density/evaluated-5760/report.json) · [準確率曲線](results/native-reader/high-density/evaluated-5760/oracle-accuracy.png) · [逐題配對](results/native-reader/high-density/evaluated-5760/oracle-items.csv)

### 中段 Reader 的功能與線上 selector

從 step 5760 的彈性權重出發，三組讀取相同的後續 62,914,560 tokens，批次、優化器、學習率、損失與更新次數相同。原排程執行 415/1,280 次全深度，另一組保留同一串候選遮罩、將約半數短路徑提升為全深度，總計 844/1,280 次。第三組 1,280 次全部走全深度。三組每步平均執行 29.39、32.66、36 層，因此訓練計算不同。另從同一份起始權重，只訓練索引 18–32 的 Reader；索引 18 同時供應 KV 寫入的輸入正規化與整條短路徑固定，直接檢查只靠中段能否修復任務。[排程與層執行次數](results/native-reader/high-density/selector/exposure.json) · [中段對照設計](results/native-reader/high-density/selector/middle-control.json)

selector 的輸入是前 18 層處理完當前位置後、已正規化的 768 維向量。固定 Writer 先生成 KV，兩層 MLP 以 64 個隱藏單元預測長短分布間的對數 KL，方向為 KL(short ∥ full)。每個模型獨立訓練 49,281 個 probe 參數，在獨立校準集鎖定全域 70% 分位數閾值；部署只取當前向量、單次打分、執行一條路徑。每任務有 2,048 道訓練、256 道校準、256 道全新確認題。所有確認請求逐題 batch 1 貪婪生成至 EOS 或八個輸出 tokens。定量比較包括固定全深度、固定全跳、70% 隨機，以及按任務與答案位置匹配校準跳率的隨機控制。輸入的三個狀態更新指令均在提示內，任務跳率分母涵蓋輸出槽位。[登錄](results/native-reader/high-density/selector/design.json) · [探針訓練](native_reader_selector.py) · [自由生成與延遲計時](native_reader_selector_eval.py)

第一批新題每項 256 題。下列兩欄分別呈現長短路徑的變數追蹤得分，全任務共 1,280 題。每組只訓練一個種子。

| 起點與續訓方式 | 追蹤，全深度 | 追蹤，全跳 15 層 | 五項合計，全深度 | 五項合計，全跳 |
|---|---:|---:|---:|---:|
| 原彈性檢查點 | 190 | 177 | 1,202 | 1,179 |
| 原排程，32.4% 全深度 | 255 | 255 | 1,279 | 1,279 |
| 65.9% 全深度 | 256 | 251 | 1,280 | 1,273 |
| 100% 全深度 | 256 | 226 | 1,279 | 1,249 |
| 凍結短路徑，只訓中段 | 223 | 177 | 1,247 | 1,179 |
| 固定共享模型對照 | 255 | 78 | 1,277 | 452 |

原檢查點的實際線上跳率為 69.6%，五項最終答對 1,202 題，與全深度配對為新增一題、丟失一題。按算術、追蹤、短中長檢索，跳率為 97.3%、64.3%、70.5%、62.0%、57.6%。其追蹤得 189/256，32 個校準跳率匹配的隨機種子得 183–192 題，平均 187.7。固定共享模型有較大的深淺差距，線上 selector 得 211 道追蹤題，匹配隨機控制平均 170.8 題，全深度為 255 題。32.4% 排程模型全跳已得 255 道追蹤題，線上選路得 256 題。三者顯示條件路由的實際增益依賴 backbone。[逐任務結果與配對](results/native-reader/high-density/selector/report.json) · [逐題輸出與路由](results/native-reader/high-density/selector/paired-answers.csv) · [追蹤與任務跳率](results/native-reader/high-density/selector/structure-routing.png)

凍結短路徑的對照允許 101,472,000 個中段參數更新，含 KV 生產在內的 145,916,928 個其他參數與原始檢查點逐值相同。檢查原生 prompt 全部 Reader 與僅對最後位置執行 Reader 時，30 次自由生成的 token 序列相同，非單調切換時的 KV 及恢復步驟的全深度 logits 逐值相同。硬體形狀使用相同規模的即時 MLP 與 CPU 分支，在獨立輸入校準閾值；與精確重播同一條路徑的差值包含額外的打分與同步。模擬大形狀使用隨機權重，能力測量在 768 維已訓練模型進行。[中段權重稽核](results/native-reader/high-density/selector/middle-weight-audit.json) · [路徑檢查](results/native-reader/high-density/selector/implementation-checks.json)

受保護的中段適配在開發追蹤達到 86/96，全跳為 72/96。兩個後續對照再讀取同一批 31,457,280 tokens，將追蹤數字損失權重維持 0.10 或提高到 0.55，各得 83、85/96，均未跨過事先設定的 90/96 放行門檻。另一批每任務 256 道新題中，原模型、中段適配、再續訓與提高追蹤權重的全深度追蹤依序為 190、226、236、237；四者的 21 層輸出在五項 1,280 題逐 token 一致，追蹤皆為 188。由此可量出中段額外提供的能力。等資料與步數的兩種損失只有一題的確認集差距。[後續對照登錄](results/native-reader/high-density/selector/protected-followup.json) · [門檻判定](results/native-reader/high-density/selector/follow-winner.json) · [提高追蹤權重後的參數稽核](results/native-reader/high-density/selector/middle-tracking-weight-audit.json)

原彈性模型使用線上 MLP 路由時，120 個 batch 1 請求由輸入至停止的配對加速為 RTX 4090 1.276×、MI250 1.267×；相同兩台機器固定跳 15 層為 1.489×、1.501×。各請求三次交錯重測，先取每題時間中位數，再以總時間相除。大形狀寬 4,096／5,120 的 64-token decode，4090 實際跳率 67.6%／68.5%，含 MLP、讀回與分支後實測 1.331×／1.362×；MI250 跳率 66.1%／66.7%，實測 1.327×／1.348×。四組以同樣決策重播時每 token 分別省約 0.15、0.18、0.15、0.14 ms（各次計時有波動）。[大形狀計時程式](native_reader_selector_speed.py) · [完整分項與單請求區間](results/native-reader/high-density/selector/report.json)

由彈性權重再走 100% 全深度續訓的模型，在第一批題上有明確的深淺差距，另用同規格 KL selector 與第二批獨立新題複核。完整／全跳／線上三者的追蹤題分別為 255／229／254，五項合計為 1,279／1,252／1,278。線上實際跳率 71.8%，相對同一模型全跳新增 26 題、丟失零題，相對完整模型丟失一題。按任務與輸出位置匹配跳率後，追蹤隨機控制 32 個種子平均 248.3/256，範圍 242–252。對比另一份以原排程續訓且每個 token 都走 21 層的權重，同一批新題靜態得 1,275/1,280，線上相對靜態為 5 得、2 失，精確配對雙側 p=0.453。對相同的 120 個單請求另作跨模型交錯計時，RTX 4090 與 MI250 的「固定 21 層／線上」平均毫秒分別為 48.16／55.58 與 57.89／67.72。對同一模型完整 36 層計算，線上在兩台機器各有約 1.28× 加速。[完整獨立複核](results/native-reader/high-density/selector/confirmation/report.json) · [第二批逐題答案](results/native-reader/high-density/selector/confirmation/paired-answers.csv) · [全深度續訓模型的選取依據](results/native-reader/high-density/selector/full-control-confirmation.json)

### 閉卷容量掃描的 WSD 與注意力頭對照

1.6 Mbit 對照使用 5,000 實體、每實體 32 個單 token 隨機屬性，分別訓練固定 26／36 層。維持 `d=192`、18 層 Writer、4:1 GQA、4,096 詞表及原 FFN 寬度。兩個深度分別有 8／18 層 Reader。同深度、同種子的各組共用初始權重、資料順序、事實曝光量與評估題。

原配方在 150 次曝光時，26／36 層的單欄位回憶是 7.0%／3.7%。把同序的 125 實體批次拆成 62／63，維持峰值 LR 並匹配累計 AdamW decay 後，結果為 2.4%／18.8%，更新由 7,500 變成 15,000。比較應以完整學習曲線判斷起飛與平台期。拆批同時改變更新頻率、每批梯度與累計步長。原排程從第 17 次曝光開始按平方根衰減，峰值 `1e-3` 在第 150 次為約 `3.27e-4`。第 75 次曝光的 LR 重啟同時重置了優化器，提供了排程候選。WSD 的效果留給從頭訓練的配對對照。 [原優化對照](results/native-reader/capacity/d192-n5000-s147/optimizer-summary.json) · [重啟曲線](results/native-reader/capacity/followup.json)

| 首輪矩陣，在兩個深度各做一套 | 12 Q／3 KV | 8 Q／2 KV |
| --- | --- | --- |
| 原平方根排程 | 對照 | 只換頭配置 |
| WSD | 只換排程 | 兩項合用 |

每格用種子 147、211、283，訓練 250 次曝光。26 層用完整批次和 `0.02` weight decay，36 層拆成兩次更新並用 `0.01`，分別沿用各深度的 500 輪續訓配方。平方根排程、12Q／3KV 的六組直接取用既有曲線。新訓練 18 組。WSD 維持原本 96／192 次更新 warmup，隨後以 `1e-3` 持續到第 220 次曝光，再用餘弦退火到第 250 次的 `1e-4`。第 200 輪衡量退火前的差異，第 250 輪用確認集收尾。 [訓練入口](native_reader_capacity_wsd.py) · [既有多種子曲線](results/native-reader/capacity/seed-sweep.json)

| 第 250 輪單欄位回憶，三個種子平均 | 26 層 | 36 層 |
| --- | ---: | ---: |
| 平方根，12Q／3KV | 74.02% | 65.23% |
| WSD，12Q／3KV | 99.69% | 90.67% |
| 平方根，8Q／2KV | 10.89% | 7.16% |
| WSD，8Q／2KV | 41.52% | 34.65% |

維持 12Q／3KV，WSD 在兩個深度的六組配對均提升第 250 輪確認分數。36 層的三個種子為 94.48%、77.70%、99.84%，在退火前的第 200 輪分別是 70.51%、21.53%、87.62%。種子 211 達到 20% 的輪數仍約為 195，與平方根排程的 196 輪相近。換成 8Q／2KV 在兩種排程的 12 組配對中都降低確認回憶率。18 組新訓練全部完成，共用 RTX 4090 期間無 OOM。 [完整指標](results/native-reader/capacity/wsd-heads.json) · [逐種子曲線](results/native-reader/capacity/wsd-heads.png)

同為 12,500 次更新時，36 層拆批第 125 輪的值交叉熵為 7.91、9.28、7.14 bits，原配方第 250 輪為 5.10、9.44、3.89 bits。兩者的事實曝光量相差一倍，當下學習率分別為 `3.58e-4` 和 `2.53e-4`。這提供了等更新數的觀察，拆批中各因素的獨立效果仍待對照。

12 Q／3 KV、8 Q／2 KV、4 Q／1 KV 的單頭維度依序為 16、24、48，RoPE 頻率對為 8、12、24。三者的總 Query 寬度皆為 192，總 KV 寬度皆為 48，Q/K/V/O 的矩陣尺寸一致。按現有模型實作驗算，26 層皆為 11,818,944 個參數，36 層皆為 16,062,144 個參數。優先測 8 Q／2 KV，4 Q／1 KV 保留作補充對照。5,000 實體的 `(HI + e // 2048, LO + e % 2048)` 需要使用多種 HI，1,000 實體的 HI 則固定。用相同題目交換 HI 或 LO，量對原值的交叉熵與正確率。頭配置同時改變分組與 RoPE，起飛前移可作為配置效果，實體綁定仍需由介入結果支持。實際 kernel 與吞吐另行量測。 [模型與 RoPE 實作](native_reader_model.py) · [既有 HI／LO 介入](results/native-reader/capacity/d192-n5000-s147/optimizer-controls.json)

若完整 36 層在 150–200 次曝光內於確認題穩定超過 80%，再用相同配方回到 16 Mbit，評估 300–500 次曝光的長程曲線。看固定 26 層加訓後是否進入平台、36 層是否仍上升，以及差距能否維持在約 15 個百分點以上。舊配方的雙 4090 完整 36 層實測為 25 次曝光約 498 秒，線性折算 150 次約 50 分鐘、300–500 次約 1.7–2.8 小時。新排程、拆批及頭配置的實際訓練時間以短程實測為準。 [16 Mbit 雙卡基準](results/native-reader/capacity/d192-n50000-s147/full36/done-e25.json)

在 16 Mbit 的固定深度差距確認後，先用「先抄值、再逐步遮住欄位」的既有課程驗證大庫報告抽取。配對記錄閉卷欄位、抄值、整份報告全對，以及單欄位差距在自由生成下保留多少。現有課程的確認結果來自 1,000 實體。報告能保留深度差距後，再訓練動態 21↔36 與 selector，並和固定模型配對量端到端延遲。 [小庫報告課程與配對結果](results/native-reader/capacity/d192-n1000-s147/report-tuning/paired-report-eval.json)

### 12 Mbit 固定深度分叉與資料並行

同一個 37,500 實體、種子 147 的事實表供 26 層完整批次與 36 層拆批使用。`torchrun` 以 2 或 4 個 rank 切分有效批次，保留 125 與 62／63 的更新粒度。各 rank 依全批標籤權重正規化，梯度求和後再做全域裁切。短測涵蓋加權報告和一般查詢。 [吞吐與梯度校驗](results/native-reader/capacity/dp-12mbit.json)

DiamondHill 使用既有 `gemma4-cpu` 環境、rocBLAS 和 RCCL。在第 2 輪穩態，36 層單 GCD、DP2、DP4 分別為 5.15、6.58、8.03 萬 tokens/s。RTX 4090 的 36 層單卡為 18.18 萬，DP2 加 BF16 傳輸最高 18.64 萬。26 層在 4090 上從單卡的 31.27 萬提升到 DP2 的 39.18 萬 tokens/s，對單卡參照的梯度相對 L2 誤差最高 0.55%。正式作業使用本機 GPU 2／4 跑 26 層 DP2，GPU 5 跑 36 層單卡。

MI250 和 4090 的單裝置前反向計時、ATen 慢算子及可重現的 profiler 步驟見算子剖析。 [MI250 PyTorch 算子剖析](docs/mi250-pytorch-kernel-profile.md)

兩個作業各在第 300 輪保留完整 optimizer checkpoint，之後分別固定 LR 和餘弦退火 30 輪，使用同一批資料。兩條路徑共用分叉點的權重、AdamW 狀態與累計更新數。同一入口可從 330 輪接到 600 輪並分叉到 630 輪。 [分叉入口](native_reader_capacity_fork.py)

### Precision 短程容量實驗

程式位於 `Precision:/media/LexarSSD/skipllm`，使用既有的 `~/anaconda3/envs/CATH/bin/python`（PyTorch 2.12.1、ROCm 7.2）。以 `ROCR_VISIBLE_DEVICES=0` 或 `1` 各選一張 W7900。兩張卡各自完成 250 實體、兩輪曝光的訓練短測，第二輪從第一輪的 optimizer checkpoint 續跑。訓練資料由種子在本機產生。 [雙卡測試與同步檔案雜湊](results/native-reader/capacity/precision-smoke.json)

## Gemma 4 E4B-IT 尾部滑窗層蒸餾

E4B 共 42 層，索引 24–41 是共享 KV 的 Reader，滑窗與全域注意力分別讀取第 22、23 層的 KV。週期為五層滑窗接一層全域注意力。四個固定路徑保留所有全域層，微調相同的兩個原生滑窗 Block 34、40，共 180,905,472 個參數。各組使用同序的 768 道 GSM8K 訓練題和 256 段 C4，以 640 步餘弦退火依序關閉指定層，再以 384 步訓練固定路徑。總輸入為 157,896 tokens，監督 32,762 個預測位置。[配置與題目](results/gemma-e4b-pilot/design.json) · [兩台主機的模型雜湊與環境](results/gemma-e4b-pilot/runtime.json)

首輪為 32 道 RTX 4090 題與 16 道 MI250 題，各組同題配對。允許列式、貪婪生成、上限 1,024 tokens，每批四題。原生路徑處理到提示詞的倒數第二個 token，各候選路徑從最後一個提示 token 開始，負責產生第一個答案 token。答案按精確數值比較，格式不規則的輸出使用匿名判讀。

| 關閉的滑窗層（索引從 0 起） | 執行層數 | 直接關閉答對／48 | 蒸餾後答對／48 | 蒸餾後與原生答案相同／48 | 4090 解碼 ms/token |
|---|---:|---:|---:|---:|---:|
| 原生 | 42 | 46 | — | 48 | 55.63 |
| 38、39 | 40 | 42 | 46 | 48 | 53.15 |
| 36–39 | 38 | 40 | 43 | 45 | 51.29 |
| 32、33、38、39 | 38 | 23 | 29 | 30 | 51.60 |
| 30–33、36–39 | 34 | 1 | 7 | 7 | 47.21 |

在相同的 38 層深度下，尾部集中壓縮相對跨週期壓縮多答對 15 題、少答對 1 題。八層壓縮經蒸餾後，觸及長度上限的作答從 40/48 降到 2/48，最終仍僅答對 7/48。延遲為 4090 上 batch 1，固定前綴 64 tokens 後解碼 32 tokens，暖機後隨機交錯五輪的中位數。在固定歷史下，所有四個蒸餾路徑跨過 512-token 滑窗邊界再切回原生 42 層時，快取與恢復步驟 logits 均逐值相同。[首輪結果](results/gemma-e4b-pilot/summary.json) · [逐題答案](results/gemma-e4b-pilot/answers.csv) · [延遲與快取驗證](results/gemma-e4b-pilot/latency.json)

首輪後鎖定兩個尾部 checkpoint，在 E4B 首輪以外的 96 道既有 Gemma 開發題複核（4090 64 題、MI250 32 題）。原生答對 89/96，40 層答對 92/96，與原生最終數值一致 92/96，相對原生新增 3 題、丟失 0 題，配對精確 McNemar 雙側 \(p=0.25\)。38 層答對 88/96，相對原生新增 3 題、丟失 4 題。三組在這 96 題均正常結束。兩批描述性合計依序為原生 135/144、40 層 138/144、38 層 131/144。[擴測前鎖定的配置](results/gemma-e4b-pilot/confirmation/design.json) · [複核結果](results/gemma-e4b-pilot/confirmation/summary.json) · [複核逐題答案](results/gemma-e4b-pilot/confirmation/answers.csv) · [40 層學生權重](results/gemma-e4b-pilot/late2/student.safetensors)

### E4B 滑窗層的 PLE、FFN 與 Attention 配對拆分

重用 E4B 首批 48 道開發題，保持原生 prefill、提示與分組。無新增訓練。原生實作先加 Attention 殘差，再加 FFN 殘差，再加由 PLE 門控與輸出投影產生的殘差，最後乘層縮放。被測八層的縮放介於 0.711 與 0.887。「只留縮放」可隔離加回 PLE 的條件效應。每個新路徑的 logits 都與原生計算後將指定殘差歸零的參照逐值相同，也驗證了分支執行次數及恢復原生路徑的快取一致性。

| 遮罩與權重 | 整塊跳過 | 只留縮放 | PLE＋縮放 | FFN＋PLE＋縮放 | Attention＋PLE＋縮放 | 全部分支 |
|---|---:|---:|---:|---:|---:|---:|
| 36–39，原生 | 40 | 31 | 41 | 45 | 44 | 46 |
| 36–39，原有雙層蒸餾 | 43 | 43 | 40 | 46 | — | 46 |
| 30–33、36–39，原生 | 1 | 0 | 0 | 2 | 1 | 46 |
| 30–33、36–39，原有雙層蒸餾 | 7 | 0 | 0 | 5 | — | 45 |

表格為最終數值答對題數／48。尾四層原生權重從「縮放」加回 PLE 為 12 得、2 失，但與整塊跳過對比僅 3 得、2 失。尾四層蒸餾權重只跳 Attention，48 題最終數值均與原生相同。跨週期只跳八個 Attention 且保留完整 FFN、PLE 及縮放，兩套權重只答對 2 和 5 題。另在事前選定的 12 題實測單請求從 prefill 到停止，原生 106.9 秒、11 題正確；原生權重只跳八個 Attention 為 305.5 秒、0 題正確，輸出由 1,818 增至 5,588 tokens。固定歷史的 4090 解碼延遲則由 56.15 降到 51.62 ms/token。[逐路徑結果與配對比較](results/gemma-e4b-pilot/components/report.json) · [逐題答案](results/gemma-e4b-pilot/components/answers.csv) · [分支檢查](results/gemma-e4b-pilot/components/checks.json)

## 重跑

實驗環境為 Python 3.11.15、PyTorch 2.11.0+cu130、Transformers 5.12.1、Accelerate 1.14.0、Safetensors 0.8.0、NumPy 2.3.5、PyArrow 24.0.0。在 `dd` 可直接使用 `/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python`。以下假設已選好可用的 GPU，並以 `--device cuda:0` 對應第一張可見卡。

```bash
gsm8k=/srv/zhuoxu/.cache/huggingface/datasets/gsm8k/main/0.0.0/77cfb27328134481/gsm8k-test.arrow
humaneval=/srv/zhuoxu/.cache/huggingface/datasets/openai_humaneval/openai_humaneval/0.0.0/131d0dfb4ae36a5a/openai_humaneval-test.arrow

python experiment.py --output results/e0-sdpa.json e0
python experiment.py --attention eager --output results/e0-eager.json e0

python experiment.py --output results/e1-e4-sdpa.json study \
  --gsm8k "$gsm8k" --humaneval "$humaneval"

python experiment.py --output results/e1-e4-refined-sdpa.json study \
  --gsm8k "$gsm8k" --humaneval "$humaneval" --seed 20261127 --samples-per-split 24 \
  --screening-report results/e1-e4-sdpa.json

python experiment.py --output results/decode-latency-sdpa.json latency \
  --study-report results/e1-e4-refined-sdpa.json
```

本地 `model.safetensors` 的 SHA‑256 為 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`。報告記錄環境、資料檔雜湊、樣本 ID 與 token 範圍。逐 token 指標保存在與 study 報告同名的 `.npz`。

## 實驗設計

| 階段 | 測量方法 |
| --- | --- |
| E0 | 使用固定 token 序列逐步 decode。比較全深度和非單調排程的所有快取寫入層、兩組共享 KV、恢復步驟的完整 logits。三種 prefill 長度涵蓋 512-token 視窗前、跨界與截斷後。 |
| E1 | 分別跳過每個共享層，比較下一 token 的 top-1、目標 token NLL 與 `KL(full ∥ path)`。 |
| E2 | 比較從尾端、中間或等距跳過 2／4／6／8／10 層。 |
| E3 | 每個 token 從實測候選中挑選保持全深度 top-1 的最短路徑，並另行施加 KL ≤ 0.01／0.05／0.10 nats。補充分析同時限制 KL ≤ 0.05 和目標 NLL 增量 ≤ 0.10 nats。 |
| E4 | 用校準集的淺層 top-1 logit margin 中位數決定是否繼續跑到 35 層，與同平均層數的靜態策略比較。靜態策略根據校準集 KL 選擇固定路徑或兩條路徑的 token 無關混合。 |

E1–E4 使用 GSM8K 解答與 HumanEval 參考程式作為固定續寫，按題目分開校準與評估，只計算續寫 token 的指標。每條序列共用一次原生前綴和 donor KV。複驗用首輪校準集的單層 KL 排名挑選跳層組合，排除首輪全部題目。oracle 使用完整模型的預測選路。margin 規則需要先執行一次詞表投影，繼續執行的 token 另做一次投影。

延遲測試使用固定 token、批次大小 1、相同的全深度 prefill 和 warmup，只計時後續 decode。這裡測量指定靜態路徑的延遲。E1–E4 的分數則衡量固定序列下的預測品質，自由生成正確率需另外評估。

模型與資料來源見 [Gemma 4 E2B-IT 配置](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json) · [Transformers v5.12.1](https://github.com/huggingface/transformers/blob/v5.12.1/src/transformers/models/gemma4/modeling_gemma4.py) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [HumanEval](https://github.com/openai/human-eval)

## 首輪與複驗結果

- **E0**。在 34、508、1,032 token 的 prefill 下，SDPA 與 eager 都通過。兩路的 15 組歷史 K/V 和兩組共享 K/V 在每一步皆完全相同。各配置下的九次恢復全深度步驟，其完整詞表 logits 最大絕對差均為 0。[SDPA](results/e0-sdpa.json) · [eager](results/e0-eager.json)
- **E1–E2**。首輪 64 題、複驗 96 道不重疊的題。複驗的 3,174 個評估 token 上，跳過第 30 或 32 層分別有 96.38% 或 95.53% top-1 一致率。合併跳過第 30、32 層仍有 94.23% 一致率，平均 KL 為 0.1028，目標 NLL 改變 −0.0052 nats。以題目為抽樣單位的配對 bootstrap 95% 區間為 [−0.0527, +0.0491] nats。[首輪](results/e1-e4-sdpa.json) · [複驗](results/e1-e4-refined-sdpa.json)
- **E3**。對同一批複驗 token，要求 top-1 一致且逐 token KL ≤ 0.05 時，原始 50 條候選路徑的 oracle 平均執行 32.32 層。新增 16 條校準候選後降到 29.48 層，平均 NLL 增加 0.1677 nats。同時限制逐 token NLL 增量 ≤ 0.10 nats 時，需要 29.74 層。後者也使用參考答案做事後選擇。[逐 token 指標](results/e1-e4-refined-sdpa.npz)
- **E4**。31／35 層 margin 規則平均執行 33.08 層。其 top-1 一致率為 95.78%，同平均深度的靜態策略為 94.34%。動態規則的 KL 較高（0.361 對 0.099），目標 NLL 也高 0.275 nats。27／35 層的規則在三項指標上都落後其配對靜態策略。[複驗](results/e1-e4-refined-sdpa.json)

## 固定路徑 decode 延遲

RTX 4090、BF16、SDPA。每條路徑在每種起始上下文長度各跑五次，每次 32 個 decode token。下表是各組的中位數，單位為 ms/token。[計時原始結果](results/decode-latency-sdpa.json)

| 路徑 | 128 token | 512 token | 1,024 token |
| --- | ---: | ---: | ---: |
| 全深度 | 46.21 | 47.39 | 47.42 |
| 跳過 30、32 層 | 44.35 | 45.13 | 45.10 |
| 跳過 27、30、31、32 層 | 42.04 | 43.10 | 42.62 |
| 跳過最後四層 | 41.76 | 42.68 | 42.69 |

跳過第 30、32 層的配對加速為 1.041–1.050×。跳過四個校準選出的層可達 1.099–1.110×，其複驗 NLL 增量為 0.484 nats。

## E5／E6 首三個 shared-KV 層的漸進蒸餾

這裡把設想中的「30、31、32」解讀為共享區的第一、第二、第三層。E2B-IT 實際索引是 15、16、17。將第 17 層整塊複製為學生 `Skip`，保留該層的注意力、FFN、PLE 和 KV 來源。教師模型全程凍結。學生的 63,708,928 個參數在 FP32 下更新，前向與匯出的 checkpoint 使用 BF16。

| 階段 | 第 15 層 | 第 16 層 | 第 17 層的位置 |
| --- | --- | --- | --- |
| 起點 | 全量 | 全量 | 原層的等值副本 |
| 第一段 | 餘弦退火到零 | 全量 | 訓練同一個學生 |
| 第二段 | 已關閉 | 餘弦退火到零 | 延續第一段學生 |
| E6 短路徑 | 略過 | 略過 | 只執行蒸餾出的學生 |

對正在退火的原層，以 `h + α (B(h) − h)` 混合整個 block 的輸入與輸出。每段用 256 次更新把 α 從 1 降至 0，接著固定為 0 再做 128 次更新。教師提供三層群組末端的隱狀態及模型最終的詞表分布。損失為逐 token 的 `KL(teacher ∥ student)` 加上按教師隱狀態能量正規化的平方誤差。驗證集從權重歸零後的 checkpoint 中依 KL 選優。進入下一段的條件是 KL 與 top-1 一致率都至少達到直接略層、沒有蒸餾的對照，其中 KL 必須嚴格改善。

E6 的兩層 MLP 讀取進入第 15 層之前的殘差向量，預測短路徑的 `log(1 + KL)`。路由器用另外 384 份文件訓練，在獨立校準題上設定中位數門檻。線上解碼每個 token 只執行選中的路徑。比較組包含同等平均深度的靜態混合，以及同深度範圍內已知較不敏感的後段層。

重用的材料來自 [Phase H 資料建置](../moetodense/scripts/phaseH_build_trainset.py)、[Phase H 自蒸餾](../moetodense/scripts/phaseH_train.py) 與 [DWMoE 的 selector 設計](../moetodense/scripts/dwmoe/stage1_train.py)。從 `../moetodense/data` 讀取 C4 train shard 和現有的 UltraChat test_sft 原文，以 Gemma tokenizer 重新編碼。GSM8K 和 HumanEval 的評估、校準及訓練文件各自分開，並排除先前兩輪研究用過的 benchmark 題目。

```bash
python train_depth.py --output results/e56-first-shared
python train_depth.py --schedule abrupt-control --output results/e56-abrupt-control
python check_trained_decode.py results/e56-first-shared
```

每組的 `registration.json` 記錄文件索引、token 雜湊、模型和執行環境。對照組使用相同起點、資料、優化器和每階段更新步數，將該階段原層的 α 從第一步起設為 0。GSM8K 自由生成預設請模型列出算式，並在最後以 `####` 標出數值。各路徑都採貪婪解碼，上限 384 個 token。回覆以 EOS 結束後，取最後一個 `####` 後的數值評分，缺少標記時則取回覆的最後一個數值。

固定序列複驗共 24 題、1,630 個續寫 token，GSM8K 與 HumanEval 各 12 題。相同訓練預算的直接歸零對照也更新學生權重，可以用來區分蒸餾與退火的效果。

| 首三層的執行方式 | 總深度 | 與教師 top-1 一致率 | KL（nats/token） |
| --- | ---: | ---: | ---: |
| 直接略過 15、16，保留原層 17 | 33 | 65.21% | 1.7085 |
| 第一段退火蒸餾後，執行 16 和學生 | 34 | 83.87% | 0.5079 |
| 第二段退火蒸餾後，只執行學生 | 33 | 81.17% | 0.6007 |
| 相同更新步數逐段歸零並蒸餾，只執行學生 | 33 | 80.98% | 0.5857 |
| E6 在原始三層和單一學生之間選路 | 34.11 | 92.76% | 0.2390 |

第一段第 128 步，半權重時驗證 KL 為 0.215，對照組此時已歸零、KL 為 0.648。第一段結束並進入第二段時，驗證 KL 同為 0.5073。這次單一 seed 的結果顯示，退火緩和了過渡期間的分布偏移，兩種蒸餾排程的最終品質接近。[E5 退火歷程](results/e56-first-shared/e5.json) · [等步數對照](results/e56-abrupt-control/comparison.json)

E6 在 44.36% 的評估 token 選用學生。在同平均深度下，隨機按相同比例混合這兩條路徑的 KL 為 0.2664，校準集選出的後段靜態跳層混合為 0.0406。單張 RTX 4090 的 batch-one 線上測試涵蓋 142 個固定 decode token、22 次路徑切換。每次選路的 logits 都與獨立執行該路徑逐元素一致，11 次恢復全深度的 logits 都與原模型一致。全深度與 E6 的中位延遲分別為 46.50、45.69 ms/token，配對加速 1.016×。[E6 與線上計時](results/e56-first-shared/e6.json)

使用下列指令可逐條路徑重跑列式評估。

```bash
for mode in full stage_1 stage_2 learned; do
  python check_trained_decode.py results/e56-first-shared --mode "$mode"
done
```

允許列式後，全模型答對 10/12，第一段和第二段固定短路徑各答對 7/12，E6 答對 10/12。E6 與全模型在這 12 題的對錯逐題相同，並在 2,042 個 decode 步驟中選了 945 次短路徑。第二段固定短路徑有 5 題在 384 token 上限內未遇到 EOS，全模型有 1 題，E6 全部正常結束。樣本量和長度限制會影響數字的解讀。[配對自由生成結果](results/e56-first-shared/gsm8k-worked.json)

早期的 48-token 短回答對照可用 `--answer-only` 重現。[短回答逐題輸出](results/e56-first-shared/gsm8k-greedy.json)

## 以完整注意力週期作為壓縮單位

E2B-IT 每個週期有 4 個 512-token 滑窗層和 1 個全域注意力層。第一個共享 KV 週期由 15–18（滑窗）和 19（全域）組成，下一個是 20–24。15–18 讀取第 13 層的 KV，19 讀取第 14 層的 KV。這裡把 `Skip` 實作成有注意力和 FFN、可訓練的一個學生 block。[模型設定](models/gemma-4-E2B-it/config.json)

五個方案從相同的 15–17 蒸餾學生出發，沿用兩段餘弦退火及同一批 C4／UltraChat 文件。每段 256 次更新降權，接著 128 次維持零權重。教師是原始 35 層模型，各方案共同對齊第 22 層輸出與最終 logits。整週期方案先把原本的 15–17 學生退火至零，再把第 18 層退火至零，留下從第 19 層初始化的全域學生。推理時以單一 block 承接五層的工作。

| 31 層短路徑 | 第二次蒸餾的權重數 | 教師 top-1 一致率 | KL | 長文本 KL |
| --- | ---: | ---: | ---: | ---: |
| 15–17 和 18–20 各三壓一 | 70.0M | 65.8% | 1.399 | 1.349 |
| 保留並凍結 18，壓 19–21 | 70.0M | 64.5% | 1.431 | 1.425 |
| 保留並微調 18，壓 19–21 | 133.7M | 66.6% | 1.270 | 1.351 |
| 凍結 18、19，壓 20–22 | 63.7M | 64.8% | 1.531 | 1.570 |
| 15–19 整週期五壓一 | 70.0M | 69.1% | 1.136 | 1.189 |

固定答案序列沿用 GSM8K／HumanEval 的 24 題、1,630 個 token。KL 為逐 token 的 KL(教師 ∥ 短路徑)，越低越接近教師。長文本欄使用 8 篇 C4 validation 文件，每篇 1,025 個 token，評分末 48 個 token，合計 384 個。只壓 15–17 的 33 層基準在兩組資料上的 KL 分別為 0.601 和 0.761。直接略過 15–19、共執行 30 層的對照，在固定答案序列的一致率是 43.9%，KL 為 4.960。[整週期指標與對照](results/second-skip/cycle/metrics.json)

整週期學生在輸入長度 128 和 1,024 的單張 RTX 4090、batch 1 測試中，解碼加速分別為 1.102× 和 1.111×。每個長度交錯測量三回，每回暖機 4 個 token、計時 24 個 token。跨 512-token 滑窗邊界進行 12 步交替路徑檢查時，各方案的 KV 每一步都與全深度相同，4 次全深度輸出也逐元素相同。以上均為 Transformers SDPA 的本機測量。[實作與計時方法](second_skip.py)

E6 的整週期路由器在第 15 層前選擇 35 層或 31 層路徑。使用獨立的 384 份文件訓練路由器，再以校準集預測分數的中位數設定閾值。固定序列測試中，45.0% 的 token 使用學生，平均深度 33.20，教師一致率 89.4%，KL 為 0.400。同一比例隨機分配這兩條路徑的期望 KL 為 0.512。相同平均深度、改從後段略過 30 或 30 和 32 的靜態混合為 0.102。線上解碼 142 個固定 token 時切換了 48 次，23 次恢復全深度的 logits 均與教師逐元素相同，含路由開銷的配對加速為 1.036×。[E6 配對比較](results/second-skip/cycle/e6.json)

| 同一批 12 題 GSM8K 的自由生成 | 列式答對 | 列式正常結束 | 只答數字答對 |
| --- | ---: | ---: | ---: |
| 完整 35 層 | 10 | 11 | 2 |
| 固定壓 15–17，33 層 | 7 | 7 | 1 |
| 固定 31 層的五種方案 | 各 0 | 各 0–2 | 各 0 |
| 整週期 E6 逐 token 選 35 或 31 層 | 8 | 9 | 1 |

固定用整週期學生時，11 題到達 384-token 上限，其中可見重複題幹。E6 列式生成的 2,498 個步驟中有 967 步走學生，答對原模型答對的 10 題中的 8 題。此處使用同一個 seed 及同一批 12 題，長文本指標來自下一個 token 的預測。數學泛化、長文檢索與程式執行正確率需要各自的評測。[固定整週期逐題輸出](results/second-skip/cycle/gsm8k-worked.json) · [動態列式逐題輸出](results/second-skip/cycle/gsm8k-worked-learned.json) · [動態短回答逐題輸出](results/second-skip/cycle/gsm8k-greedy-learned.json)

```bash
for layout in adjacent keep18 tune18 keep19 cycle; do
  python second_skip.py "$layout" --output "results/second-skip/$layout"
  python check_trained_decode.py "results/second-skip/$layout"
  python check_trained_decode.py "results/second-skip/$layout" --answer-only
done
python second_skip.py cycle --route-cycle --output results/second-skip/cycle
python check_trained_decode.py results/second-skip/cycle --mode learned
python check_trained_decode.py results/second-skip/cycle --mode learned --answer-only
```

## 從原始權重蒸餾固定深度

這輪估計每個 decode token 都走短路徑時的實際能力。七條路徑分別從同一份 35 層 Gemma 4 E2B-IT 權重開始。前 15 層固定寫 KV，各組的學生各自複製原生 block，從第一步開始聯合訓練。每組都使用同一批 768 份 C4／UltraChat 文件、相同順序及學習率。每條路徑分四段退火，每段 128 次更新將當段指定原層的殘差權重以餘弦降至零，接著固定零權重再更新 64 次。相隔的週期可以同時退火。教師提供最終詞表分布及各組末端的隱狀態，各組的正規化隱狀態誤差等權平均。以 32 份獨立驗證文件在第 704、768 步兩個全短路徑 checkpoint 中選 KL 較低者。

| 設計 | 執行層數 | 參與訓練的原生層索引 | 退火至零的層 |
| --- | ---: | --- | --- |
| 保留 18、壓 15–17 與 19–21 | 31 | 17、19；微調 18 的對照另訓練 18 | 15、16、20、21 |
| 第一個共享週期五壓一 | 31 | 19 | 15–18 |
| 後兩週期各把四個滑窗壓成一個，保留全域層 | 29 | 28、33 | 25–27、30–32 |
| 後兩週期各五壓一 | 27 | 29、34 | 25–28、30–33 |
| 四個週期各省兩個滑窗層，保留全域層 | 27 | 18、23、28、33 | 16、17、21、22、25、27、30、32 |
| 後三週期各五壓一 | 23 | 24、29、34 | 20–23、25–28、30–33 |

數學能力以 GSM8K 自由生成的最終數值評定。沿用的 12 題同時測列式與短回答，兩者都要求輸出 EOS。確認集另從 GSM8K test 隨機取 24 題，排除歷輪研究已抽取的 104 題，訓練前固定清單。登記的初篩順序是列式答對數、節省層數、驗證 KL。初篩的七條路徑均答對零題，四種省至少六層的方案全部進入確認，依實際答對數呈現。同時存檔的 1,630 個 GSM8K／HumanEval 固定序列 token 可供檢查蒸餾實作。[路徑、排程與資料分割](fixed_depth.py) · [確認集設計](results/fixed-depth/confirmation-plan.json)

```bash
for arm in keep18 tune18 cycle late6 late8 spread8 late12; do
  python fixed_depth.py "$arm" --output "results/fixed-depth/$arm"
  python check_trained_decode.py "results/fixed-depth/$arm" --mode fixed
  python check_trained_decode.py "results/fixed-depth/$arm" --mode fixed --answer-only
done
```

完整模型在原 12 題與新 24 題列式評估分別答對 10、16 題。七條重新蒸餾的固定路徑在原 12 題列式與短回答均為 0/12。新 24 題中，後兩週期各五壓一答對 1 題，其餘三種省 6–12 層的路徑各答對 0 題。未蒸餾的相同省六層與後段省八層位置在原 12 題也各答對 0 題。[逐路徑答對題號與配對結果](results/fixed-depth/math-results.json)

## 加大數學訓練預算與滑窗權重平均

比較 29 層（保留全域注意力，四個滑窗壓成一個）及 27 層（後兩個週期各五壓一）。每個模型從原始權重開始，用兩張 RTX 4090 同步更新，每張卡每一步讀一份不同文件。前 768 次更新的退火排程相同，之後固定為短路徑繼續訓練到 3,072 步，學習率從 2.5e−5 餘弦降至 5e−6。兩個預算的權重都在指定步數匯出。

| 更新次數 | 不重複訓練文件 | 其中 GSM8K train 列式解答 | 一般語料 | 參與損失的答案與續寫 token |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 1,536 | 1,152 | 384 | 125,257 |
| 3,072 | 6,144 | 4,608 | 1,536 | 490,846 |

數學題讀取正式 train split，排除與整份 GSM8K test 完全相同的正規化題幹，同一訓練題幹只用一次。數學損失包含整段參考解答及最後數字與回合結束符的交叉熵，並保留教師分布、各組末端隱狀態的蒸餾損失。一般語料沿用 C4 和 UltraChat。和前一輪相比，資料領域、監督目標及每次更新的文件數同時改變。同一數學訓練下的 768 與 3,072 步比較，使用相同的前 768 次更新。評估包括既有題組及額外 48 題預先指定的 GSM8K test，這 48 題與先前全部題組互斥。[訓練程式](math_budget.py)

29 層的末層初始化分別從原生滑窗層 28、33 複製學生。平均初始化在相同位置放入學生，對 25–28、30–33 各自四個 block 的同名浮點張量以 FP32 逐元素求均值。涵蓋注意力查詢與輸出投影、FFN、正規化、層內 PLE 投影及 layer scalar。層外提供的 PLE 輸入仍依照學生實際位置取值。兩組學生都讀原生共享 KV，兩個全域層 29、34 使用原有權重。平均初始化會改變起始模型函數，兩種初始化之後使用相同的訓練文件、優化器、退火排程及評分器。

```bash
torchrun --standalone --nproc_per_node=2 math_budget.py late6 --output results/math-budget/late6
torchrun --standalone --nproc_per_node=2 math_budget.py late8 --output results/math-budget/late8
torchrun --standalone --nproc_per_node=2 math_budget.py late6 --four-sliding-mean --output results/math-budget/late6-mean
python check_trained_decode.py results/math-budget/late6/step-3072 --mode fixed --panel unseen
```

### DiamondHill 的 MI250 複驗

專案位於 `/media/PM4500/skipllm`。該主機既有 Gemma 模型與 dd 的 SHA-256 一致。四張 MI250 提供八個 ROCm 裝置，每張卡有兩個 GCD。使用 `/home/pc/anaconda3/envs/alse` 的 ROCm PyTorch 及 Accelerate，從既有 DS conda 環境連結 Transformers 5.12.1，專案的 `.python-libs` 補上 PyArrow 24.0.0。共用一份模型，`data` 保留本實驗用到的 C4、UltraChat、GSM8K 和 HumanEval 資料檔。移植訓練時，`math_budget.py` 可指定 `--model models/gemma-4-E2B-it --data-root data`。

MI250 按題號將同一面板分給四個 GCD，每題仍使用 batch one 和貪婪解碼。32 道 GSM8K test 題預先抽取，排除前面全部 176 題；每條路徑依相同順序合併答案。完整模型和三個 3,072 步學生各自生成。以下是在該主機複驗四滑窗平均學生的指令。[題號](results/diamondhill-math/question-ids.json)

```bash
cd /media/PM4500/skipllm
export PYTHONPATH="$PWD/.python-libs" HF_HUB_OFFLINE=1 GLOO_SOCKET_IFNAME=lo
ROCR_VISIBLE_DEVICES=4,5,6,7 /home/pc/anaconda3/envs/alse/bin/torchrun \
  --standalone --nproc_per_node=4 check_trained_decode.py results/math-budget/late6-mean/step-3072 \
  --mode fixed --model models/gemma-4-E2B-it --gsm8k data/benchmarks/gsm8k/gsm8k-test.arrow \
  --question-ids results/diamondhill-math/question-ids.json --output results/diamondhill-math/late6-mean.json
```

### 固定短路徑的最終數學答案

表中為列式後答對的題數。前三個學生的 48 題及 24 題欄分別列出 768 步與 3,072 步的分數。MI250 的 32 題都是另一批題，只評估 3,072 步權重。同一欄的模型使用同一後端、題序、提示與 EOS 評分規則。

| 固定路徑 | 24 題，768 → 3,072 步 | 新 48 題，768 → 3,072 步 | MI250 新 32 題，3,072 步 |
| --- | ---: | ---: | ---: |
| 完整 35 層 | 16 | 43 | 25 |
| 29 層，複製末個滑窗再微調 | 3 → 7 | 8 → 20 | 11 |
| 29 層，四滑窗平均再微調 | 2 → 8 | 5 → 18 | 11 |
| 27 層，兩個週期各五壓一 | 1 → 6 | 3 → 13 | 4 |

以相同訓練和架構比較兩種 29 層初始化，新 48 題中兩者共同答對 15 題，末層版額外答對 5 題，平均版額外答對 3 題。MI250 的 32 題中兩者共同答對 7 題，各自額外答對 4 題。這次一個 seed 的結果支持追加數學訓練；四層平均的優勢未在各面板持續出現。3,072 步時在原 12 題只答數字的測試中，兩種 29 層模型皆答對 0 題，27 層答對 1 題，完整模型答對 2 題。[各題組分數與逐題配對](results/math-budget/math-results.json) · [MI250 原始生成](results/diamondhill-math)

## 29 層滑窗學生的冪律融合

上一輪完成時，29 層路徑的預設是複製每組末個滑窗層再微調。相同 3,072 步預算下，末層初始化與均勻平均在 48 題分別答對 20 與 18 題，在 24 題為 7 與 8 題，在 MI250 的 32 題各答對 11 題。這個預設反映目前的小樣本結果，跨題組的優勢仍待驗證。

這輪沿用 25–28 與 30–33 各四壓一，保留原生全域層 29、34。令末層距離為零，向前依序為 1、2、3。四層同名張量的初始係數為 `(1+d)^(-p)`，除以係數總和後得到下表的比例。僅在初始化時融合一次，隨後照原排程微調兩個學生。

| 融合方式 | 最早層 | 第二層 | 第三層 | 末層 |
| --- | ---: | ---: | ---: | ---: |
| 均勻平均 | 25% | 25% | 25% | 25% |
| 冪律 p=1 | 12% | 16% | 24% | 48% |
| 冪律 p=2 | 4.39% | 7.80% | 17.56% | 70.24% |
| 只取末層 | 0% | 0% | 0% | 100% |

沿用同一 seed 的 6,144 份訓練文件、雙卡梯度同步與 768／3,072 步 checkpoint。主要指標是 3,072 步時在另外 64 題 GSM8K 的列式最終數值正確率。抽題時排除歷輪已用的 208 題，題號在看本輪分數前固定。完整模型、只取末層、均勻平均及兩種冪律使用相同 MI250 後端、提示及 EOS 規則。原有 NVIDIA 題組提供配對對照。[研究登記](results/power-decay/study.json) · [64 題題號](results/power-decay/question-ids.json)

```bash
torchrun --standalone --nproc_per_node=2 math_budget.py late6 --four-sliding-power 1 --output results/power-decay/p1
torchrun --standalone --nproc_per_node=2 math_budget.py late6 --four-sliding-power 2 --output results/power-decay/p2
```

在 DiamondHill 既有環境中，兩種冪律共用同一份 64 題清單。例如可用以下指令重跑第二組。

```bash
ROCR_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH="$PWD/.python-libs" GLOO_SOCKET_IFNAME=lo \
  /home/pc/anaconda3/envs/alse/bin/torchrun --standalone --nproc_per_node=4 check_trained_decode.py \
  results/power-decay/p2/step-3072 --mode fixed --model models/gemma-4-E2B-it \
  --gsm8k data/benchmarks/gsm8k/gsm8k-test.arrow --question-ids results/power-decay/question-ids.json \
  --output results/power-decay/mi250-p2.json
```

3,072 步時各方案的 GSM8K 列式最終數值如下。每欄都是同一批題的配對測量，64 題為本輪的主要評估。

| 初始化 | 舊 24 題 | 舊 48 題 | 本輪新 64 題 |
| --- | ---: | ---: | ---: |
| 完整 35 層模型 | 16 | 43 | 53 |
| 29 層，只取末層 | 7 | 20 | 29 |
| 29 層，均勻平均 | 8 | 18 | 26 |
| 29 層，冪律 p=1 | 8 | 20 | 23 |
| 29 層，冪律 p=2 | 9 | 16 | 28 |

在新 64 題，p=2 解出末層版答錯的 8 題，也漏掉末層版答對的 9 題。p=1 分別是 5 題與 11 題。p=2 在舊 24 題領先末層兩題，在舊 48 題則少四題。[逐題配對與各預算分數](results/power-decay/math-results.json)

**後續滑窗壓縮只取每組末層初始化學生，再做蒸餾微調。** 均勻平均、冪律 p=1 和 p=2 的結果保留為初始化消融。目前採用的 29 層固定路徑壓縮共享 KV 區四個注意力週期中的後兩個。每個週期的四個滑窗層壓成一個學生，分別以第 28、33 層初始化。各週期末端仍執行原生全域注意力（第 29、34 層）。兩組合計將八個滑窗層壓成兩個，淨省六層。[29 層路徑登記](results/math-budget/late6/step-3072/registration.json)

## 29 層學生的訓練資料與教師列式軌跡

從 3,072 步訓練登記逐筆重建 4,608 份 GSM8K train 的提示與解答，token 雜湊全部吻合。另有 C4、UltraChat 各 768 份文件。數學佔文件數的 75%，佔參與損失 token 的 85.0%（417,118／490,846）。320 token 上限計入提示、解答和結束符。表中解答長度只計回覆與結束符，算式數取自官方解答的計算機標註。[資料分布與各組長度](results/rollout-pilot/data-audit.json)

| GSM8K train | 不重複題數 | 參考解答 token 中位數 | 標註算式數中位數 | 至少五個算式 |
| --- | ---: | ---: | ---: | ---: |
| 參與原訓練 | 4,608 | 83 | 3 | 725（15.7%） |
| 未用，總長度 ≤ 320 | 2,733 | 83 | 3 | 409（15.0%） |
| 未用，總長度 > 320 | 132 | 222 | 6 | 104（78.8%） |

在先前的 MI250 64 題 GSM8K test 上，若只看有 0–2 個標註算式的 26 題，完整模型答對 24 題，學生答對 13 題。在有 3–4 個算式的 31 題，分別答對 25、11 題。在至少五個算式的 7 題，分別答對 4、5 題。保留常見的短題和中等步數題，才能覆蓋本次觀察到的大部分錯題。[同題教師、學生與官方解答比較](results/rollout-pilot/heldout-diagnostics.json)

### 固定 3,072 步時，新文件與重播的比較

兩組都初始化自第 28、33 層，使用相同的種子、退火、學習率、雙卡同步與 6,144 次文件呈現。前 768 步讀取的 token 完全相同。兩次執行的 768 步權重未達逐位元一致，在既有 48 題上答對的是完全相同的 8 題。原組每次讀不同文件；重播組將原本的前 1,536 份按相同順序讀四遍。兩組的數學與一般文件比例都是 3:1。原組共監督 490,846 個 token，重播組共監督 501,028 個。一般文件也隨數學題一起更換，這項對照量到的是兩種資料混合策略的差異。主要指標為在與過往 272 道題互斥的新 96 題上列式後的最終數值正確率，每題最多生成 384 token，要求正常結束。[比較設計](results/data-budget-replay/study.json) · [題號](results/data-budget-replay/question-ids.json)

```bash
torchrun --standalone --nproc_per_node=2 math_budget.py late6 \
  --repeat-first-budget --output results/data-budget-replay/late6
```

| 3,072 步的資料安排 | 新 96 題列式 | 舊 48 題列式 | 舊 24 題列式 | 舊 12 題只答數字 |
| --- | ---: | ---: | ---: | ---: |
| 6,144 份不同文件，含 4,608 道數學題 | 31 | 20 | 7 | 0 |
| 1,536 份文件各讀四遍，含 1,152 道不同數學題 | 29 | 15 | 5 | 0 |
| 完整 35 層教師 | 81 | 43 | 16 | 2 |

新 96 題兩組共同答對 20 題，持續讀新資料額外解出 11 題，重播組額外解出 9 題。淨差 +2.1 個百分點，配對精確雙尾檢定 p=0.824。三組列式面板的方向相同，這個 seed 在主要面板提供的證據仍弱。所有列式對照另以結尾 `####` 欄位嚴格核對，兩個學生的分數皆與既有判分器一致。3,072 步多樣資料學生在新 96 題有 77 題產生了結束符和答案欄，其中 46 題填入錯誤數字；教師的 82 題正常結束中只有 1 題填錯。[逐題配對結果](results/data-budget-replay/math-results.json) · [學生生成](results/data-budget-replay/fresh96-diverse.json) · [教師生成](results/data-budget-replay/fresh96-full.json)

### X570 教師軌跡

X570 使用 `~/Code/skipllm/gemma-4-E2B-it` 與既有的 `~/anaconda3/bin/python`，在單張 Radeon AI PRO R9700 上以 BF16、SDPA、batch 8 貪婪解碼。提示與學生列式評測相同。每題最多產生 512 個新 token，此處的 512 只計回答。產生階段只接收題幹與提示 token。驗收時重新解碼 token，以最後一個 `####` 欄位的數值比對官方答案，要求自然結束。這項核對只涵蓋最終數字。原始文字、token、停止原因和逐題驗收結果分開保存。

在 dd 產生抽樣清單，把程式、`plan.json` 及 `prompts.jsonl` 複製到 X570 專案中相同的相對位置後執行生成。將 `runtime.json`、`raw.jsonl` 取回 dd 即可驗收。以下是第一批 64 題的指令。第二批 192 題在 prepare 時另指定 `--eligible-count 144 --long-count 48 --seed 67202 --exclude-plan results/rollout-pilot/plan.json`，輸出目錄為 `results/rollout-extension`。[生成與驗收程式](teacher_rollouts.py)

```bash
# dd
python teacher_rollouts.py prepare --model models/gemma-4-E2B-it --output results/rollout-pilot
# X570，在 ~/Code/skipllm 執行
~/anaconda3/bin/python teacher_rollouts.py generate --model gemma-4-E2B-it --output results/rollout-pilot
# dd
python teacher_rollouts.py verify --model models/gemma-4-E2B-it --output results/rollout-pilot
```

總共生成 256 道不同訓練題，通過最終答案及結束條件 212 條。另有 20 條數值錯誤、23 條觸及生成上限、1 條在答案欄列出多個數字。為估計長題的可用產量，特意從參考解答總長超過 320 的 132 題中抽了 64 題。各組分母反映抽樣設計。下表的訓練長度按實際教師輸出加上提示計算。

| 官方解答的題目分組 | 已生成 | 驗收通過 | 可放入 320 token | 可放入 512 token | 可放入 768 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 總長 ≤ 320 | 192 | 171 | 111 | 162 | 171 |
| 總長 > 320 | 64 | 41 | 0 | 24 | 41 |
| 合計 | 256 | 212 | 111 | 186 | 212 |

最長的合格樣本連提示為 650 token。單張 RTX 4090 上以一筆 638 token（其中 511 個回覆 token）的合格樣本測試現有 29 層蒸餾損失，正反向與一次 AdamW 更新成功，峰值配置 14.2 GiB；該次更新未匯出。表中的學生分數皆來自官方解答訓練。教師軌跡對學生能力的影響仍待比較。[合併軌跡](results/teacher-rollouts/verified.jsonl) · [驗收與長度統計](results/teacher-rollouts/summary.json) · [顯存測試](results/rollout-pilot/long-update-smoke.json)

下一輪可先將官方解答從 4,608 題擴至現有長度可容納的 7,341 題。對教師軌跡另做同題對照，控制一般語料、更新次數與參與損失的 token 預算，以完整列式的最終答對數判斷收益。512 token 可容納 186 條驗收樣本，其餘 26 條可使用 768 token 上限。X570 的合併資料位於 `~/Code/skipllm/results/teacher-rollouts/verified.jsonl`，與本機檔案的 SHA-256 一致。

## 前三個共享 KV 解碼週期的長序列訓練

Gemma 4 E2B-IT 的共享 KV 後段依零起算層號分為 15–19、20–24、25–29、30–34。每個週期為四個滑窗層接一個全域層。下表列出靜態短路徑，每個解碼 token 執行相同層數；前面 15 個產生 KV 的層均保留。各路徑由原生模型獨立初始化。

| 路徑 | 吸收原層功能的可訓練位置 | 合計執行層數 |
| --- | --- | ---: |
| 後兩個週期的滑窗各四壓一 | 28、33 | 29 |
| 前三個週期的滑窗各四壓一 | 18、23、28，保留 19、24、29 三個全域層 | 26 |
| 後三個週期的滑窗各四壓一 | 23、28、33，保留 24、29、34 三個全域層 | 26 |
| 前三個完整週期壓成一個五層週期 | 保留並微調整組 25–29，退火移除 15–24 | 25 |
| 前三個完整週期壓成一個原生層 | 保留並微調全域層 29，退火移除 15–28 | 21 |

每組獨立訓練 4,982 次更新，一張 4090 每次累積兩份文件。前 2,520 步分波退火。每一波的前 2/3 以餘弦將指定層的殘差係數從 1 降到 0，之後維持 0。壓三組滑窗時，各組按相同順序先後移除前三個滑窗。將三週期壓成整個末週期或單層時，依升冪順序每波移除一層。最後 2,462 次更新使用完全壓縮的路徑，學習率以餘弦衰減。每組都在第一次更新前驗證原生權重的輸出一致。[路徑定義](fixed_depth.py) · [訓練程式](front_three_train.py)

所有組別依相同順序使用全部 7,473 道 GSM8K 訓練題，以及 2,491 份一般文件。訓練長度上限為 1,280 token。X570 對之前達到 512 個生成 token 上限的 23 道訓練題重新生成，放寬至 1,024 個新 token，得到另外 8 條符合最終答案及 EOS 條件的軌跡。混合解答組以這 8 條和原有 212 條取代同題官方解答，其餘題目沿用官方解答。最長的實際混合樣本共 792 token，官方樣本最長 472 token。[延長生成的逐題驗收](results/front-three/extended-rollouts/verification.json) · [資料登記](results/front-three/data.json)

另訓練一個同架構的 29 層純官方解答對照。對 220 個替換位置，兩種解答各自完整送入模型；正文與尾端答案欄分別取兩版共有的可監督 token 數，在較長的一側等距選取位置並保留 EOS。這些題目的輸出層與邊界蒸餾使用相同的選取位置。各組監督的詞表目標總數皆為 812,746。其餘文件保留原本的損失。[資料建置](front_three_data.py) · [實驗登記](results/front-three/study.json)

主要評估為同一批事先抽取的 96 道新 GSM8K test 題，已排除先前使用的 368 題。所有模型在 DiamondHill 的 MI250 上逐題貪婪解碼，允許列式，最多 1,024 個回答 token。主要指標要求正常結束，且最後一個 `####` 欄位的數值等於官方答案。另保留歷史 12 題的只答數字對照以及逐題與完整教師的最終數值一致數。[評估題號](results/front-three/question-ids.json) · [評分程式](front_three_report.py)

可用 `python front_three_train.py front-sliding mixed` 重跑前段 26 層組。程式在第 1,000、2,000、3,000、4,000 步原子寫入含優化器的續訓檔，完成指定步數後匯出學生權重。六組的輸出均在 `results/front-three/<layout>-<solution>/`。DiamondHill 評估可用 `bash front_three_eval.sh 0,1,2,3 front-sliding-mixed` 啟動。全部逐題輸出齊全後，`python front_three_report.py` 會將配對的最終數學結果寫入 `results/front-three/math-results.json`。五種路徑已在最長的 792 token 樣本上，以原生權重核對完全退火後的訓練路徑與固定推理路徑，最後位置的 logits 逐值相同。[長序列路徑檢查](results/front-three/long-path-check.json)

在五個可訓練層的 25 層方案另以最長輸入及最多預測目標的兩筆真實批次測試正反向和 AdamW 更新。含 792 token 樣本的批次峰值配置為 17.91 GiB，梯度有限；測試權重未匯入正式訓練。[長批次訓練檢查](results/front-three/long-update-check.json)

這批 96 題已全部評完。29 層 mixed 由上一輪的 28 題升到 35 題，同樣 4,982 步、使用純官方解答的 29 層也答對 35 題。在 26 層預算下，壓後三個週期滑窗比壓前三個週期多答對 9 題。繼續把前三個週期壓成一個完整週期或單一層，分別只保留 14 題和 1 題。[逐題配對與答案一致數](results/front-three/math-results.json)

| 靜態路徑 | 允許列式，答對／96 | 最終數值與 35 層相同／96 | 只答數字，答對／12 |
| --- | ---: | ---: | ---: |
| 原生 35 層 | 83 | 92 | 2 |
| 上一輪 29 層 | 28 | 28 | 0 |
| 29 層，官方解答 | 35 | 36 | 0 |
| 29 層，mixed | 35 | 34 | 0 |
| 26 層，壓前三組滑窗 | 21 | 20 | 0 |
| 26 層，壓後三組滑窗 | 30 | 29 | 1 |
| 25 層，前三個週期壓成一個週期 | 14 | 13 | 0 |
| 21 層，前三個週期壓成一層 | 1 | 1 | 0 |

一致數以全體題目為分母，雙方皆須有可解析並正常結束的答案。這批題目中原生 35 層有 92 題符合格式。

## 29 層 mixed 的自適應解碼與數學續訓

以完成 4,982 步的 29 層 mixed 權重為起點。在第 25 層入口讀取當前 token 的殘差狀態，用 98,433 參數的 RiskRouter 選擇後段路徑。淺路徑使用第 28、33 層的蒸餾學生；深路徑執行原生 35 層，包含原生第 28、33 層。下一個 token 可自行恢復深度或再次走短路徑。完整 prompt 前綴只做一次原生 prefill，各項計算深度從產生第一個回答 token 開始計。

主要策略每八個 decode token 分配四次深路徑，次要策略分配六次。selector 在窗口中依據當前分數和剩餘配額調度，無須預知接下來的 token。週期對照依相同配額排程，初始相位由題號決定。末尾不完整窗口按實際執行層數計費。另測固定 29、固定 32（保留第 25–29 層原生週期）和原生 35 層。固定 32 層使用原有的第 33 層學生，沒有為這條混合路徑另行微調。[研究登記](results/adaptive-29/study.json) · [線上 selector 與訓練](adaptive29_router.py)

selector 只用 GSM8K train 的提示和回答位置學習，1,024 道擬合題與 160 道校準題按題號互斥；29 層學生的既有訓練已見過這些訓練題。加入該學生為其中 192 題實際生成的前綴，涵蓋偏離參考解答後的狀態。用同一前綴分別計算 29／35 層的下一 token，標記貪婪預測是否相異。共取 70,571 個擬合位置和 12,707 個校準位置。校準集中分數較高一半的兩路分歧率為 25.7%，較低一半為 0.8%。[題號](results/adaptive-29/router-splits.json) · [校準參數與權重雜湊](results/adaptive-29/router.json)

固定 29 層的資料對照從完全相同的學生權重繼續訓練，以相同的新 AdamW 優化器、學習率排程、1,024 次更新和 148,422 個詞表預測目標比較。每組各有 1,024 道共同的舊題；另 1,024 個位置在重播組給不同的舊題，在擴充組給 MathQA train 的新題。採用可精確重算的四則運算式，以有理數計算後要求結果與資料集標記的正確選項相等，移除選項並用算式產生解答。先排除同一正規化題幹及與 GSM8K train/test 或已選題四詞片段 Jaccard 相似度達 0.60 的題幹。此程序驗證算式與選項數值相符，公式和題意的對應仍依賴原有標註。新舊題的解答形式也有差異。[原始 MathQA 資料](https://math-qa.github.io/index.html) · [接受題目與逐步算式](results/adaptive-29/mathqa-verified.jsonl) · [兩組資料指紋](results/adaptive-29/continuation-data.json)

所有新路徑在同一批 96 道 GSM8K test 題以 RTX 4090、batch one、貪婪解碼和最多 1,024 個新 token 評估。抽題排除過去研究用過的 464 題，事先固定配額、種子和題號。主要判分要求 EOS 和最後一個 `####` 欄位的數值與官方答案相同。[題號](results/adaptive-29/question-ids.json) · [配對評分程式](adaptive29_report.py)

以下指令使用已訓練的 29 層學生與 selector，採用主要的八取四預算。推理時在原生 prefill 後啟用 `route`，每題重新建立 `BudgetPolicy`。selector 只讀當前隱狀態，更新後的 token 直接共用前部供給的 KV，整個回答都可非單調切換深度。另在 MI250 以同一固定前綴逐 token 比對始終執行 35 層的參考路徑：每步的歷史 KV 相同，恢復為 35 層時 logits 逐值相同。[原生歷史狀態對照](results/adaptive-29/native-restore.json) · [selector 權重](results/adaptive-29/router.safetensors)

```bash
python check_trained_decode.py results/front-three/late6-mixed --mode fixed \
  --depth-policy selector --deep-quota 4 --selector-dir results/adaptive-29 \
  --question-ids results/adaptive-29/question-ids.json --max-new-tokens 1024 \
  --output results/adaptive-29/selector4.json
```

若需重新建置，`adaptive29_data.py` 讀取 `results/adaptive-29/sources/MathQA.zip` 並檢查原檔雜湊。`adaptive29_continue.py new`、`adaptive29_continue.py replay` 各自從父 checkpoint 出發；`adaptive29_router.py` 使用父 checkpoint 訓練 selector。所有路徑評估後以 `adaptive29_report.py` 核對題號、硬體、EOS 與最終數字，統計逐題得失和每個生成 token 實際執行的層數。

### 自由列式的最終答案

以下各列共用本輪的 96 道新題。教師有 95 題正常結束且答案欄可解析，當中 88 題答對。答案一致數以全部 96 題為分母。每題合計執行層數包含從第一個回答 token 到結束的所有 decode 步。各路徑可以生成不同長度的解答。[逐題最終數字、配對得失與計算量](results/adaptive-29/math-results.json)

| 深度策略 | 每 token 平均層數 | 答對／96 | 最終數字與教師相同／96 | 每題合計執行層數 |
| --- | ---: | ---: | ---: | ---: |
| 固定 29 | 29.00 | 39 | 39 | 6,884 |
| 固定 32，恢復 25–28 原生滑窗 | 32.00 | 81 | 82 | 7,930 |
| 原生 35 | 35.00 | 88 | 95 | 8,099 |
| 週期，八取二 | 30.50 | 50 | 51 | 7,750 |
| selector，八取二 | 30.50 | 66 | 67 | 8,168 |
| 週期，八取四 | 32.00 | 68 | 74 | 8,513 |
| selector，八取四 | 31.99 | 82 | 86 | 7,784 |
| 週期，八取六 | 33.50 | 69 | 74 | 8,665 |
| selector，八取六 | 33.49 | 83 | 90 | 7,559 |
| 29／32／35 三檔週期 | 32.00 | 68 | 70 | 7,753 |
| 29／32／35 三檔 selector | 31.99 | 80 | 83 | 7,715 |
| 固定 29，原資料續訓 | 29.00 | 45 | 44 | 6,330 |
| 固定 29，加入 MathQA 續訓 | 29.00 | 46 | 43 | 6,207 |

主要的八取四 selector 和同配額週期對照逐題相比，多解出 19 題、少解出 5 題，雙側配對精確檢定 p = 0.0066。與固定 32 層相比，selector 多解出 7 題、少解出 6 題，p = 1.00。八取六和八取四相比多解出 6 題、少解出 5 題。兩種固定 29 層的續訓方式相比，新題組多解出 5 題、少解出 4 題。

八取二和三檔調度是看到主要結果後，在同一批題目上追加的探索。三檔策略每八個 token 分配兩次 29 層、四次 32 層和兩次 35 層，沿用同一個 selector 及校準集分位數。它比三檔週期多解出 18 題、少解出 6 題，與固定 32 層相差一題。可將上述指令中的策略改成 `--depth-policy tiered` 重跑。[八取二登記](results/adaptive-29/low-budget-study.json) · [三檔策略與週期登記](results/adaptive-29/three-depth-study.json)

X570 的 Radeon AI PRO R9700 在 batch one 下重播六段相同的訓練集 token，每段各測兩次，每次計 64 個 decode 步，排除 prefill。原生 35 層、固定 32 層、八取四與三檔 selector 的中位延遲分別是 31.77、29.46、29.75 與 29.83 ms/token。八取四相對完整模型的配對中位加速為 1.066 倍。自由生成時回答長度會變化，表中另列實際每題合計執行層數。[七條路徑的同輸入計時](results/adaptive-29/latency-all-depths.json) · [計時程式](adaptive29_latency.py)

## 第 25–28 層的作用與整個解碼週期移除

層號從零起算。第 25–29 與 30–34 層各含四層滑窗和一層全域注意力。這兩個全域層讀取第 14 層提供的 KV，滑窗層讀取第 13 層的 KV。以同一段 token 跨過 512 滑窗邊界，逐層記錄 attention 及 FFN 呼叫，確認整組跳過時五層內的這兩個模組均未執行。兩種位置的跳法都保留了原生歷史 KV，下一步回到 35 層時 logits 逐值相同。[實際呼叫與快取檢查](results/whole-block/verified-cache.json)

96 題主實驗沿用上一輪已知分數的 GSM8K 題，在 RTX 4090 逐題貪婪解碼。用同一父模型交換哪一組滑窗恢復原生，構成兩組都壓、只壓其中一組、兩組都恢復的四個條件。另從原生 35 層依序測試只去掉四個滑窗層、只去掉收尾的全域層，以及五層全部去掉。全域層整層移除時，該層的 attention、FFN、每層輸入分支與縮放一起移除。每題允許列式並生成最多 1,024 個 token，主要指標要求正常結束且最後的 `####` 數字正確。[實驗登記](results/whole-block/study.json) · [解碼干預](whole_block.py)

定位機制時取這批題目的前 32 題，在 MI250 上為每項比較重跑相同硬體、題號與提示的對照。先在固定 32 層路徑上逐一移除第 25、26、27、28 層，再分開切換第 25–27 層和第 28 層的蒸餾／原生權重。另在第 25–28 層各自將注意力、FFN 或每層輸入（PLE）的 post-norm 殘差分量歸零，各自保留同層的其他分量及輸出縮放。歸零只用於歸因，速度測量使用實際跳過整層的路徑。

兩種深度各有同預算的成對訓練。從原生 35 層開始時，將要移除的五層依序餘弦退火，全域層最後移除，以相鄰保留週期的五層蒸餾至 30 層。各使用原有 9,964 份文件、4,982 步更新和第 34 層輸出作為共同蒸餾邊界。從既有 mixed 29 層開始時，接續已蒸餾的滑窗權重，依序退火移除選定週期尚有的滑窗學生及全域層。只微調另一個週期保留的滑窗學生與全域層。兩個 27 層組各用相同的前 3,072 份文件，768 步退火、768 步完全跳層，監督來源均為原生 35 層教師。[30 層訓練](front_three_train.py) · [29→27 層續訓](whole_block_continue.py)

觀察到第 26 層在初步診斷的降幅大於第 27 層後，從歷輪未用的 GSM8K test 題另抽 48 題，排除共 560 道舊題。複驗在 MI250 重跑原生 35、固定 32、固定 29、分別去掉第 26 或 27 層，以及兩個已訓練的 27 層方案。兩個 30 層權重匯出後，也在看到其 96 題分數之前將它們加入 48 題複驗。報告分開列出三個面板及各自的配對結果。[獨立複驗的題號及選擇依據](results/whole-block/replication.json)

下列指令使用從原生 35 層訓練至 30 層的權重，從第一個 prompt token 開始就繞過第 30–34 層。若從 mixed 29 層進一步壓至 27 層，對應的路徑為 `results/whole-block/mixed-drop30`。主比較沿用舊實驗的原生 prefill 以配對既有基線。也可用 `--ablation zero30` 搭配父權重 `results/front-three/late6-mixed` 測原生 35 層直接跳過第 30–34 層的對照。

```bash
python check_trained_decode.py results/whole-block/drop30-cycle-mixed --mode fixed --prefill path \
  --model models/gemma-4-E2B-it --question-ids results/whole-block/replication-ids.json \
  --max-new-tokens 1024 --output results/whole-block/drop30-cycle-path-prefill.json
```

原生四滑窗與蒸餾滑窗的搭配影響很大。在同一批 96 題上，如果 25–28 與 30–33 都使用蒸餾滑窗，答對 39 題。只恢復 25–28 答對 81 題，只恢復 30–33 答對 31 題，兩組都恢復則為 88 題。兩條 32 層路徑逐題相比，保留原生 25–28 多答對 50 題，反方向多答對 0 題。這是在指定學生與解碼任務上的位置效應。

| 從原生 35 層直接移除的部分 | 第 25–29 週期，答對／96 | 第 30–34 週期，答對／96 |
| --- | ---: | ---: |
| 只去掉四個滑窗層，剩 31 層 | 2 | 48 |
| 只去掉該週期的全域層，剩 34 層 | 76 | 75 |
| 去掉整個週期，剩 30 層 | 3 | 21 |

完整教師有 90/96 題的提示加上回答都在 512 的滑窗內。只移除原生全域層 29 或 34 時，參考與干預兩條軌跡都在滑窗內的題數分別為 84、82；在各自的短序列子集，兩組都各失去 11 題、追回 1 題。刪掉全域層的影響也出現在仍可看見完整前綴的題目。這項干預同時移除了該層的其他殘差分支。

| MI250 上的干預 | 診斷題答對／32 | 獨立複驗答對／48 |
| --- | ---: | ---: |
| 固定 32 層，25–28 原生、30–33 蒸餾 | 28 | 41 |
| 在固定 32 層上去掉第 25 層 | 15 | — |
| 去掉第 26 層 | 6 | 10 |
| 去掉第 27 層 | 20 | 29 |
| 去掉第 28 層 | 17 | — |
| 第 25–28 層的注意力殘差歸零 | 17 | — |
| 第 25–28 層的 FFN 殘差歸零 | 0 | — |
| 第 25–28 層的 PLE 殘差歸零 | 28 | — |

FFN 干預有 25/32 題到達長度上限，0 分包含無法正常結束的情況。第 26 與第 27 層在同樣 31 層的預算下比較，兩次面板都是保留 26、去掉 27 較好。獨立 48 題多解出 20 題、少解出 1 題。兩組滑窗都讀第 13 層的 KV，各層的 FFN gate 權重形狀也相同，均為 12,288 × 1,536。

把第 28 層的權重與第 25–27 層的存在分開考察，32 道診斷題中，在蒸餾第 33 層固定的情況下，略過 25–27 時用蒸餾 28 答對 15 題、用原生 28 答對 3 題。保留 25–27 時，同一順序的結果為 24 題與 28 題。原生 28 的收益取決於前面三層是否執行。

| 從 35 層選擇整個週期移除 | 原生權重直接跳五層，答對／96 | 同樣五層完全移除、訓練相鄰週期，答對／96 | 已訓練的 30 層獨立複驗，答對／48 |
| --- | ---: | ---: | ---: |
| 刪 25–29，微調 30–34 | 3 | 38 | 20 |
| 刪 30–34，微調 25–29 | 21 | 80 | 37 |
| 完整 35 層參考 | 88 | 88 | 45 |

兩個 30 層組各微調 324,836,352 個參數並監督 812,746 個詞表目標。兩個 27 層組各微調 133,709,568 個參數並監督 252,247 個詞表目標。各深度內的兩個位置使用同一訓練預算，30 與 27 層之間另有初始化、可訓練參數和資料量的差異。

| 從 mixed 29 層進一步移除整組 | 直接移除，答對／96 | 續訓 1,536 步，答對／96 | 續訓後與教師同答／96 | 續訓後獨立複驗，答對／48 |
| --- | ---: | ---: | ---: | ---: |
| 刪 25–29，原路徑只剩 28、29 需要移除 | 1 | 17 | 17 | 9 |
| 刪 30–34，原路徑只剩 33、34 需要移除 | 4 | 33 | 36 | 20 |
| mixed 29 層參考 | 39 | 39 | 39 | 23 |

從 35 層蒸餾並移除 30–34 的方案，在 96 題答對 80 題，85 題的最終數字與教師相同。固定 32 層答對 81 題，82 題與教師同答。兩條路徑逐題相比，30 層多解出 5 題、少解出 6 題；獨立 48 題多解出 3 題、少解出 7 題。在四個訓練過的移除方案上，各用複驗的前八題比較原生與裁剪 prefill，回答文字、步數和 EOS 均相同。匯出的學生權重搭配原生 Gemma 載入，推理時直接繞過整個指定週期。[各題最終數字、配對與快取對照](results/whole-block/math-results.json) · [30 層學生權重](results/whole-block/drop30-cycle-mixed/student.safetensors)

MI250 另在同一組 12 道訓練題上做 batch one 的自由生成計時，直接用各自的固定路徑做 prefill，逐題隨機安排執行順序。每個 decode 步的中位時間分別為原生 35 層 48.65 ms、固定 32 層 45.04 ms、蒸餾後刪除 30–34 的 30 層 42.86 ms。三條路徑在 1,024-token 上限下分別生成 4,003、3,592、5,148 個 token，總時間為 196.7、164.0、222.6 秒，分別有 11、11、9 題正常結束。30 層在逐題配對的加速比中位數是 1.21 倍，但這批題的總耗時增加 13%。這項計時排除模型載入與文字編碼。另在 X570 的 R9700 上重播相同輸入，完整 35 層為 31.83 ms/token，固定略過原生 30–34 為 28.19 ms/token。[MI250 自由生成逐題計時](results/whole-block/latency-free.json) · [X570 固定輸入計時](results/whole-block/latency-frozen.json)

## 前兩個共享 KV 週期的整組移除

層號一律使用從零起算的模型索引。15–19 是第一個共享 KV 的完整週期，20–24 是第二個；四個滑窗層分別為 15–18、20–23，全域層為 19、24。兩組都讀索引 13、14 提供的滑窗與全域 KV。另對 15–19、20–24、15–24 三種遮罩逐層掛上 forward hook，在 prefill 與跨過 512-token 邊界的 decode 驗證 attention 和 FFN 的實際執行位置，並和原生歷史快取比較。[快取與恢復檢查](results/early-cycles/verified-cache.json)

單組移除從原生 35 層開始，依序退火該組的四層滑窗，最後退火全域層。刪 15–19 時微調 20–24；刪 20–24 時，以相同預算分開微調 25–29 或 15–19。三個學生都用相同的 9,964 份 mixed 文件、4,982 步更新、2,520 步退火和索引 34 的蒸餾邊界，與上一輪單組移除對齊。兩組一起移除的 25 層組直接重用既有的 `front-cycle-mixed` 權重；此組在同樣的文件及步數上分十波退火、微調 25–29，蒸餾邊界為索引 29。[實驗登記](results/early-cycles/study.json) · [訓練路徑](fixed_depth.py)

主比較沿用上一輪的 RTX 4090 96 題，第二批沿用 MI250 的另一組 48 題。兩批題目互斥，這輪均重用既有題號。所有組別逐題貪婪解碼、允許列式，最多 1,024 個回答 token，以正常結束及最後 `####` 數字完全正確判分。48 題另各測只移除四個滑窗層或只移除一個全域層。以下指令可重現第一組學生的訓練與 96 題主比較。

```bash
python front_three_train.py drop15-cycle mixed --output-root results/early-cycles
python check_trained_decode.py results/early-cycles/drop15-cycle-mixed --mode fixed \
  --question-ids results/whole-block/question-ids.json --max-new-tokens 1024 \
  --output results/early-cycles/recheck-drop15-cycle.json
```

按原先要求 EOS 與 `####` 數字的嚴格規則，從原生權重直接跳過 15–19、20–24 或 15–24，三組在兩批評估均答對 0 題。格式較寬鬆的盲審結果見本節後表。三組分別有 41、8、16 題在主測的生成上限內正常結束，48 題上分別為 15、2、5 題。下表比較以相鄰週期蒸餾後的結果。

| 從 35 層移除的索引 | 微調的原生層 | 執行層數 | 答對／96 | 與教師同答／96 | 答對／48 | 與教師同答／48 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 完整教師 | — | 35 | 88 | 95 | 45 | 48 |
| 15–19 | 20–24 | 30 | 52 | 51 | 31 | 31 |
| 20–24 | 15–19 | 30 | 35 | 36 | 18 | 17 |
| 20–24 | 25–29 | 30 | 30 | 29 | 12 | 14 |
| 25–29 | 30–34 | 30 | 38 | 39 | 20 | 21 |
| 30–34 | 25–29 | 30 | 80 | 85 | 37 | 38 |
| 15–24 | 25–29 | 25 | 16 | 18 | 7 | 7 |

同答要求學生與教師都正常結束、交出可解析的最後數字，且兩數相同。教師在 96 題中有一題未交出符合格式的最終數字。刪 20–24 時，微調前一組比微調後一組在主測多解出 17 題、少解出 12 題，48 題上分別是 11 題與 5 題。兩面板的雙尾精確配對檢定分別為 p = 0.46、0.21。

在 48 題上，只移除 15–18 或只移除 20–23 的四層滑窗均答對 0 題，只移除索引 19 或 24 的全域層分別答對 40、11 題。以單獨移除 19 與移除 24 逐題比較，前者多解出 31 題、少解出 2 題。這些干預會一併移除該層的 FFN 等分支。四個蒸餾學生各取同樣四題比較裁剪與原生 prefill，全部 16 對的生成文字、長度和 EOS 狀態相同。[逐題答案、同答數與配對比較](results/early-cycles/math-results.json)

### 從原始作答挑出數學答案

目前判讀這兩批 GSM8K 結果時，採用下面的寬鬆分數。三個 Luna 審閱者收到匿名的題目和原始回答。明確的數字答案欄由正則抽取；596 份格式不明的回答交由 Luna 逐份判讀，再針對有推導、截斷或讀法衝突的回答複核。先鎖定每份模型答案與原文引句，才比對標準答案。輸出可以用英文數字、帶單位、漏寫 `####` 或未正常結束。若模型已明確列出目標量的完整算式，也按自己的式子求值，逐題標成 `expression`。模型自行寫錯的等式，保留它聲稱的結果。

兩批共有 1,824 次生成，去除完全相同的同題回答後有 1,822 份文本。原規則能抽出 1,086 次，寬鬆判讀能抽出 1,194 次；多找回 108 個模型答案，其中 22 個與標準答案相符。新增的 22 筆中，11 筆沒有 EOS。1,194 個答案裡，30 個來自對模型所列算式求值，其中 5 個答對。以下答對與同答均以整批題數為分母。

| 移除／微調索引 | 挑出答案／96 | 答對／96 | 與教師同答／96 | 挑出答案／48 | 答對／48 | 與教師同答／48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 35 層 | 96 | 89 | 96 | 48 | 45 | 48 |
| 直接跳 15–19 | 1 | 0 | 0 | 1 | 0 | 0 |
| 直接跳 20–24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 直接跳 15–24 | 0 | 0 | 0 | 0 | 0 | 0 |
| 直接跳 25–29 | 74 | 8 | 9 | — | — | — |
| 直接跳 30–34 | 63 | 31 | 31 | — | — | — |
| 15–19／20–24 | 95 | 52 | 53 | 44 | 31 | 31 |
| 20–24／15–19 | 92 | 35 | 36 | 45 | 18 | 17 |
| 20–24／25–29 | 87 | 30 | 29 | 37 | 13 | 15 |
| 25–29／30–34 | 95 | 38 | 40 | 47 | 20 | 21 |
| 30–34／25–29 | 95 | 81 | 87 | 47 | 37 | 38 |
| 15–24／25–29 | 89 | 16 | 18 | 39 | 7 | 7 |

在 48 題的控制組，單獨移除全域層 19 或 24 分別挑出 48 與 46 個答案，答對 41 與 14 題。只刪 15–18 或 20–23 的四層滑窗，分別挑出 3 與 2 個答案，兩組均答對 0 題。

逐題 CSV 包含題目、完整作答、引文、抽出值、原嚴格值、標準答案與同答標記。630 份沒有可判定的最終答案，其中 402 份仍有數字，記錄在 `last_numeric_token_if_unresolved` 供核查。使用 `python answer_recovery.py score` 可從鎖定的判讀重建全部數字。[逐題作答與答案](results/early-cycles/recovered-answers.csv) · [統計](results/early-cycles/recovery-summary.json) · [盲審證據與其他讀法](results/early-cycles/blind-readings.jsonl)

## Qwen3.5-2B 的 Writer 遷移實驗

使用本機原生權重、BF16、SDPA 與 Transformers 5.12.1。文字模型有 24 層，索引 3、7、11、15、19、23 為全域 Attention，其餘 18 層使用 Gated DeltaNet。實驗保留所有原生參數與歷史記憶容量。索引以零起算，「入口 16」指執行完索引 0–15 後的 hidden state。

比較兩種布局。集中布局用入口 16 的表示產生索引 16–23 的全部寫入。分散布局用入口 16 產生索引 16–19 的寫入，再用入口 20 產生索引 20–23 的寫入。每個目標層仍使用自己的投影與正規化權重。GDN 在固定路徑更新卷積與 recurrent state，當場算出該 token 的 readout，深層 Reader 可選擇執行自己的 gate、輸出投影與 FFN。全域 Attention 在固定路徑寫入帶 RoPE 的 K 與 V，執行 Reader 時才計算深層 query。每次淺路徑依然支付全部 Writer 的成本。

### 快取、能力與深度

把拆開的讀寫放回原層入口，原生和拆分版本的 BF16 prefill、單步 decode logits 與快取逐元素相等。在固定文字上，各布局分別做一次 32-token prefill，再跑 8 個含深淺切換的 token。兩條歷史的 48 個 cache tensors 在每一步完全相等，恢復完整深度的 logits 與該布局始終走完整深度的對照也完全相等。兩個布局在第 40 個 token 的持久快取各為 10,813,440 bytes。[檢查結果](results/writer-trial/cache-checks.json)

| Writer 布局 | 執行 Reader 深度 | 每 token NLL | 和原生的 top-1 同答 |
| --- | ---: | ---: | ---: |
| 原生 | 24 | 3.025 | 100.0% |
| 集中 | 24 | 3.325 | 72.9% |
| 分散 | 24 | 3.168 | 79.6% |
| 集中／分散 | 20 | 7.808 | 24.4% |
| 集中 | 16 | 11.169 | 3.9% |

取自 WikiText-103 原始測試集 32 個段落、4,096 個預測位置，各布局使用完全相同的 token。固定 20 層時，兩布局已執行的 Reader 與其可讀歷史相同，所得分數相等。若 Oracle 可事後選取與**各自完整模型** top-1 相同的最淺深度，平均深度為集中 22.59、分散 22.82。可選深度分別為 16/18/20/22/24 與 20/22/24。即使允許 Oracle 在全部候選中挑選，能與**原生模型**同答的位置也只分別有 3,355 與 3,537 個。這些都是固定 token 下的診斷值。[逐布局總數](results/writer-trial/writer-layouts.json)

在同一批 32 個段落，先原生執行滿 49 個 token，再單獨將某層第 49 個 token 的 recurrent write 還原到前一步；該 token 自己的讀取與輸出照常保留。接下來八個強制輸出位置共 256 個，第 4、12、20 層各自單次漏寫的 top-1 同答為 98.0%、97.3%、97.3%。將整個第 20 層 recurrent state 替換成第 16 層 state 降至 87.5%。用另 16 個 WikiText 驗證段落校準逐 head 的 rank-8 residual ridge adapter 後升至 90.6%；相對原生的平均 NLL 增量由 0.052 降至 0.035。單次漏寫的結果僅描述這八步預測。[逐次干預與校準段落](results/writer-trial/state-interventions.json)

### 自由生成的任務結果

每項封閉任務各 8 題，各組使用相同 prompt、greedy batch one 及原模型和 tokenizer 的結束符。檢索要從 40 組代碼中取回一個值，狀態追蹤要歷經 15 次賦值後取回指定標籤，指令遵循須只輸出指定的單鍵 JSON。數學採 GSM8K 並允許列式，最多 1,024 個新 token；格式不完整的答案按匿名原文判讀。數學每一題相當於 12.5 個百分點。

| 布局、深度 | 精確檢索／8 | 狀態追蹤／8 | JSON 指令／8 | 數學終答／8 |
| --- | ---: | ---: | ---: | ---: |
| 原生 24 | 8 | 3 | 8 | 5 |
| 集中 24 | 8 | 2 | 8 | 2 |
| 分散 24 | 8 | 3 | 8 | 6 |
| 集中 20 | 1 | 1 | 0 | 0 |
| 分散 20 | 1 | 1 | 0 | 0 |

另做 4 個開放生成題，追查退化原因。兩個 20 層路徑生成完全相同的文字，平均 70.2% 的 4-gram 為重複，包含整串同字和中英混雜的生成。原生、集中 24、分散 24 的相同比例各為 0.7%、0.0%、1.1%。重複率只診斷退化，數學結論以上表的最終答案計。[任務統計](results/writer-trial/task-summary.json) · [原始作答](results/writer-trial/generation.json) · [數學盲審](results/writer-trial/blind-math.jsonl) · [模型與資料校驗值](results/writer-trial/runtime.json)

在單張 RTX 4090，以相同輸入做 32 步 decode、六段文字配對計時。原生 24 層中位為 28.58 ms/token，集中及分散 24 層為 30.20、29.90 ms，集中及分散 20 層為 27.78、27.49 ms。集中 16 層可達 25.23 ms，但語言建模已大幅退化。計數器實際觀察到，兩布局在相同的 24 層深度各執行 3.763 GFLOP 的線性／矩陣算子，在 20 層均為 3.385 GFLOP。每組在第 41 個 token 的持久快取皆為 10,825,728 bytes。計數僅含所列 ATen 矩陣算子與其邏輯輸入量；實體 HBM 流量仍未量測。這組原型使用 PyTorch GDN fallback。[算子計數與配對延遲](results/writer-trial/latency.json)

重跑時，在專案根目錄執行 `python writer_trial.py`，其後以 `python writer_report.py` 使用凍結的數學判讀重建表格。`python writer_latency.py` 另以相同的強制輸入量單 GPU decode 時間。

### 與既有工作的關係

截至 2026-11-27 的原文核對，直接相關的比較有以下幾項。

- CHASE v2 在純 Looped Mamba 上實際略過循環，並靠續訓適應漏寫。作者在 limitations 說明，混合 Attention 的 KV 空槽尚待處理。ELR 的混合模型支援不同 loop 數，最後一輪 KV 會覆寫上一輪，GDP 層保留每輪狀態。[CHASE v2](https://arxiv.org/html/2607.10110v2) · [ELR](https://arxiv.org/html/2610.12582v1)
- SambaY/GDNY 已將深層讀取與前部的記憶生產分開。ADEPT 在 Transformer 的 prefill 和 decode 解耦 KV 生成，以支援 token 級早退。Anchor 在預訓練 Transformer 的 SWA–TTT 轉換中按檢索能力放置記憶，並學習各層的讀取映射。[GDNY 附錄 I](https://arxiv.org/html/2507.06607v3) · [ADEPT](https://arxiv.org/abs/2601.03700) · [Anchor](https://arxiv.org/abs/2611.04327)
- SwiftKV 在後部各層用早期表示與各自投影預先產生 KV，另可透過 AcrossKV 合併快取。附錄 B.4 蒸餾額外的早退 head，解碼時按每個 token 的最大機率決定退出或繼續，並演示了 0.95 閾值下的生成。預先備齊 KV 後逐 token 早退已有直接先例。[SwiftKV §3 與附錄 B.4](https://arxiv.org/html/2410.03960v3)
- FusedKV 的上層 cache 重構實驗觀察到 V 較依賴底層、K 同時依賴底層與中間層。不同記憶成分依賴不同來源深度已有實證。RidgeFill §6.6 在 Qwen3.5-9B 分開替換估算的 K、V 或兩者；五個後部注意力層一起接受干預，十五個後部 GDN 層仍使用估算狀態，對應的是 prefill 的快取品質。[FusedKV §2.3](https://arxiv.org/html/2512.03870v3) · [RidgeFill §6.6](https://arxiv.org/html/2611.09709v1)
- RidgeFill 和本實驗的轉換尤其接近。它已在原生 Qwen3.5-9B 上測過用淺層表示和閉式 ridge 映射為深層寫入 KV/GDN state，推理加速發生在 prefill，每次 decode 仍執行完整模型。跨混合模型的 cache translation 也已有 GDN state 複製和閉式校正的先例。[RidgeFill](https://arxiv.org/abs/2611.09709) · [Translating KV Caches Between Hybrid-Attention Language Models](https://arxiv.org/abs/2611.12062)
- uTTT 明確區分總容量、可達容量、每 token 活躍狀態和計算量，並測過分組。BASS 的按層 rank 配置器在 v1 名為 HARP，v2 改為 SPAR。兩者都直接限制了僅比較 bank 數目或 rank 的新穎性。[uTTT §3.3](https://arxiv.org/html/2610.05484v1) · [BASS v1](https://arxiv.org/abs/2610.36617v1) · [BASS + SPAR v2](https://arxiv.org/html/2610.36617v2)
- 在純 Attention 模型上，Wu 等已系統比較跨層 KV 共享布局的速度與能力，Stochastic KV Routing 也已用隨機跨層 Attention 讓模型適應不同深度的快取共享。原生線性／混合模型的 causal intervention 研究另已涵蓋讀寫、檢索與行為控制。[NAACL 跨層 KV 研究](https://aclanthology.org/2025.naacl-short.34/) · [Stochastic KV Routing](https://arxiv.org/abs/2604.22782) · [How Linear Attention Remembers](https://arxiv.org/abs/2609.33093) · [What Attention Recalls and Recurrence Controls](https://arxiv.org/abs/2609.04434)

可檢驗的研究主張是，在既有混合模型中，以可跳過的實際 decode 耗時及能力保留共同選擇 Writer 的輸入位置。對一組固定寫入運算，先列出其完整前置依賴，再量測候選遷移的時間與能力代價。相同 bank、相同 Reader 深度的布局可作為配對對照；改變 Reader 深度後，還要重測整題生成時間和終答。這次的兩組人為布局提供起點，布局搜尋演算法及其優於固定規則的效果仍待驗證。

## 三個完整 Gemma 週期與逐 token 深度選擇

Gemma 4 E2B-it 的每個共享 KV 週期有四個 sliding Attention 和一個 full Attention。20 層學生在短路徑跳過零起算的 15–19、20–24、30–34，使用原生 0–14 層及微調過的 25–29 層。35 層路徑使用所有原生權重。兩者的 prompt prefill 使用相同原生前綴。四個靜態學生各從相同原生權重開始，按遮罩逐層餘弦退火 2,520 步，再固定短路徑訓練 2,462 步。每個學生皆微調完整的 25–29 層（324,836,352 個參數），使用相同的 7,473 道 GSM8K 訓練題、1,246 篇 C4、1,245 則 UltraChat，合計 812,746 個 vocabulary targets。[遮罩與題號](results/three-cycles/study.json) · [真三週期學生](results/three-cycles/three15-tail-mixed/training.json)

selector 讀第 15 層入口的 hidden state，預測短路徑和長路徑的 greedy 首選 token 是否不同。用 1,024 道訓練題擬合、另取零重疊的 160 道訓練題校準；其中部分題目另加入學生自己生成的前綴。共 70,556 個訓練位置、12,732 個校準位置，selector 有 98,433 個參數。固定配額版本每八個 token 分配四或七次完整深度，每個配額均設相同深層比例的週期對照。另一個版本允許全程保持深路徑，只在預測風險低於校準門檻時走短路徑；登記時要求最多涵蓋 12.5% 校準位置、經驗首選分歧率不超過 2%。實際取中 1,591 個位置、6 個分歧。在跨過 512-token 滑窗的測試中，完整路徑恢復的 logits、兩種歷史的所有 KV 都逐元素相等。[selector 登記](results/three-cycles/selector-study.json) · [校準與快取檢查](results/three-cycles/selector/router.json)

兩個既有 GSM8K 配對面板各為 96 題（RTX 4090）及 48 題（MI250）。另在看到 48 題結果後，鎖定保守 selector 與原生模型，排除既有實驗題號，抽取 192 道新測試題做確認。所有生成採批量一、greedy、自由列式、最多 1,024 個新 token。盲審可從沒有 EOS 的回答採錄明確的答案，或求出模型對目標量已列完整的算式。所有正確率以整批題數為分母。[新題登記與排除清單](results/three-cycles/fresh-study.json)

### 最終數學答案與實測時間

| Decode 路徑 | 主測平均層數 | 答對／96 | 和原生同答／96 | 答對／48 | 和原生同答／48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生 35 | 35.00 | 89 | 96 | 45 | 48 |
| 蒸餾，跳 19–24 | 29.00 | 25 | 23 | 11 | 11 |
| 蒸餾，跳 20–24、30–34 | 25.00 | 10 | 11 | 9 | 9 |
| 蒸餾，跳 19–24、30–34 | 24.00 | 11 | 10 | 4 | 4 |
| 蒸餾，跳三個完整週期 | 20.00 | 5 | 6 | 1 | 1 |
| 週期 4/8 | 27.50 | 26 | 26 | 9 | 9 |
| selector 4/8 | 27.48 | 52 | 54 | 20 | 21 |
| 週期 7/8 | 33.12 | 65 | 69 | 37 | 37 |
| selector 7/8 | 33.11 | 75 | 79 | 43 | 45 |
| 可放棄跳層的 selector | 33.37 | 89 | 96 | 45 | 48 |

- 96 題中，保守 selector 答對 89，原生答對 89，最終數字同答 96。答對轉答錯 0，答錯轉答對 0。保守單側 95% 答對率差下界為 -3.77 個百分點。
- 48 題中，保守 selector 答對 45，原生答對 45，最終數字同答 48。答對轉答錯 0，答錯轉答對 0。保守單側 95% 答對率差下界為 -7.40 個百分點。
- 192 題中，保守 selector 答對 165，原生答對 165，最終數字同答 190。答對轉答錯 0，答錯轉答對 0。保守單側 95% 答對率差下界為 -1.90 個百分點。

下界對題目配對，以「淺路徑獨得」和「原生獨得」兩種機率的單側 Clopper–Pearson 界作 Bonferroni 合併。事先採用的探索性非劣界為 −5 個百分點。48 題單獨的精度不足以跨過這個界線。四種直接移除且完全不蒸餾的遮罩均以原始生成重新判分，詳細的抽出數與原文引句存於逐題結果。[最終答案與統計](results/three-cycles/math-summary.json) · [逐題 CSV](results/three-cycles/recovered-answers.csv) · [匿名判讀](results/three-cycles/blind-readings.jsonl)

| 12 題原生 prefill、自由生成到結束或 1,024 步 | 原生總秒數 | 保守 selector 總秒數 | 原生／selector | 按題配對 bootstrap 95% 區間 |
| --- | ---: | ---: | ---: | ---: |
| R9700，GSM8K 訓練集計時題 | 116.03 | 114.73 | 1.011× | 0.998–1.029× |
| MI250，48 題面板子集 | 160.71 | 159.08 | 1.010× | 0.981–1.037× |

計時排除權重載入與分詞，計入原生 prefill、selector、所有生成步與 EOS。每題隨機排列七個策略；MI250 的 84 份計時作答逐份比對原準確率實驗的文字指紋。R9700 上重播相同 token 時，固定 20 層相對原生的配對中位加速為 1.542×，強制 4/8 和 7/8 的 selector 各為 1.194×、1.041×，可放棄跳層的 selector 為 1.005×。[配對時間與區間](results/three-cycles/performance.json) · [相同 token 重播](results/three-cycles/latency-forced.json) · [MI250 逐題時間與文字](results/three-cycles/latency-test.json)

重建分數可執行 `python three_cycle_score.py` 和 `python three_cycle_performance.py`。要在登記的主測題號重跑保守路徑，可使用以下指令。

```bash
jq '.primary_ids' results/three-cycles/study.json > /tmp/three-cycle-primary-ids.json
python check_trained_decode.py results/three-cycles/three15-tail-mixed \
  --mode fixed --depth-policy confidence --selector-dir results/three-cycles/selector \
  --max-new-tokens 1024 --question-ids /tmp/three-cycle-primary-ids.json \
  --output /tmp/three-cycle-confidence.json
```

## Gemma 固定減層的前後側蒸餾

新增 16 個學生，均從 Gemma 4 E2B-it 的原生權重開始。每組同序讀取 9,964 份文件、監督 812,746 個位置，更新 4,982 步。先用 2,520 步逐層餘弦退火，再固定遮罩訓練 2,462 步。前後側指第一段被刪層的前後；有尾段遮罩時，中間保留的週期同時位於尾段之前。每個遮罩沿用它歷史對照的蒸餾邊界，15–24 使用第 29 層，其餘使用第 34 層。

每格依序為同一組 96 題主測與另 48 題複測的答對題數。允許自由列式，完整模型在兩批答對 89、45 題。兩張面板分別固定在 4090 與 MI250，表中的單側包含歷史組及本輪補測。

| 移除索引 | 固定深度 | 只訓前側 | 只訓後側 | 前後合訓 | 合訓與原生同答 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15–19 | 30 | 46／30 | 52／31 | 63／33 | 62／33 |
| 20–24 | 30 | 35／18 | 30／13 | 46／26 | 46／26 |
| 25–29 | 30 | 48／21 | 38／20 | 57／24 | 58／25 |
| 30–34 | 30 | 81／37 | — | — | — |
| 15–24 | 25 | 5／3 | 16／7 | 21／9 | 21／9 |
| 19–24 | 29 | 35／8 | 25／11 | 39／23 | 37／23 |
| 20–24 + 30–34 | 25 | 24／7 | 10／9 | 36／16 | 34／16 |
| 19–24 + 30–34 | 24 | 14／5 | 11／4 | 26／10 | 26／10 |
| 15–24 + 30–34 | 20 | 5／0 | 5／1 | 16／2 | 16／2 |

第 15 層開始共享 KV。刪除區從 15 開始時，前側僅調整第 14 層寫完 KV 後的 FFN（2,831 萬參數）；六個涉及該 FFN 的學生都在短前綴及跨滑窗切換時通過原生快取和完整 logits 的逐元素核對。刪 30–34 後沒有後側 decoder。四個完整保留層、五個保留層以及兩側合訓的參數量各不相同，CSV 逐格列出實際訓練層、硬體、參數和權重位置。[實驗矩陣](results/flank-matrix/matrix.csv) · [逐題數學答案](results/flank-matrix/recovered-answers.csv)

刪 20–24 時，前後各五層合訓（6.50 億參數）答對 46／26，與教師同答 46／26。參數固定為 3.25 億，將同樣四層滑窗加一層全域 Attention 分配為前二後三（17、18、27、28、29），答對 26／10，與教師同答 24／10。此配置低於只訓前五層的 35／18 及只訓後五層的 30／13。兩側完整合訓在可比較的八個遮罩上，兩批答對數都高於同列任一單側。當固定刪除三個完整週期，合訓複測仍只有 2/48。[遮罩與訓練設定](results/flank-matrix/study.json) · [配對得失與同答](results/flank-matrix/math-summary.json) · [盲審引文](results/flank-matrix/blind-readings.jsonl)

## Qwen3.5-2B 的 Writer 入口搜尋與記憶對齊

E7、E8 全程執行 24 層。入口 16 指執行完前 16 層的表示。六個 GDN 與兩個全域 Attention 各有獨立的後段記憶，調整的是寫入所用的 hidden state。W1–W6 每次實測快取解碼均執行 22 次後段 Writer 投影。含 LM head 的矩陣運算為 3,762,552,832 FLOPs，序列長 41 時的全部持久快取為 10,825,728 bytes。最深入口之前的 Reader 都是固定依賴，之後仍須支付各 Writer 的成本。

位置搜尋使用 48 段 WikiText 驗證文本，在固定兩個入口的七個候選中，依 native→student KL 選定第二入口 23；4090 與 R9700 獨立選到同一位置。主測以 4090 對另 96 段、12,288 個預測位置評分。另以其中 32 段的 256 個固定 token 執行真實 cached decode。48 道新 GSM8K 題均自由生成到 EOS 或 1,024 個 token，同題各組固定用相同硬體，24、16、8 題分別分配給 4090、MI250、R9700。數學答案以完整題數為分母，包含模型聲稱的數字和可判讀的完整算式。[資料與預算登記](results/writer-placement/study.json) · [數學逐題硬體配置](results/writer-placement/math-device-plan.json)

| 布局 | 入口 | 可選 Reader | 原生 top-1 同答 | NLL | Cached top-1 同答 | 數學答對／48 | 數學與原生同答／48 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W0 | 原生逐層 | 0 | 100.00% | 3.062 | 100.00% | 38 | 48 |
| W1 | 16 | 8 | 73.83% | 3.344 | 74.61% | 20 | 21 |
| W2 | 16、20 | 4 | 80.88% | 3.189 | 81.25% | 40 | 37 |
| W3 | 16、18、20、22 | 2 | 86.98% | 3.120 | 86.33% | 40 | 39 |
| W4 | 16、18 | 6 | 77.21% | 3.242 | 77.34% | 33 | 28 |
| W5 | 16、22 | 2 | 82.66% | 3.185 | 85.16% | 39 | 37 |
| W6 | 16、23 | 1 | 82.60% | 3.170 | 86.72% | 23 | 19 |

W3 與 W5 的最深入口同為 22，後面都剩兩個可選 Reader。W3 多用入口 18、20，在 96 段文本上與原生同答增加 4.32 個百分點，依段落配對重抽樣的 95% 區間為 +3.69 至 +4.96。W6 和 W5 的文本 top-1 接近，W6 在數學上相對 W5 多解出 2 題、少解出 18 題。W0 的 24 層是原生整層執行的深度；若也將最後一層的讀寫分開，原生最後一個寫入所需的串行 Reader 前綴是 23 層。[讀寫依賴與 4090 測量](results/writer-placement/e7.json) · [R9700 獨立測量](results/writer-placement/r9700/e7.json) · [校準搜尋](results/writer-placement/selection.json)

E8 固定 W2，只微調 54,919,168 個既有 Writer 參數，包含 GDN 的 K、V、a、b 及 Attention 的 K、V 投影。GDN 的 Q 權重與所有 Reader 凍結。四組各使用 384 份 C4 和 384 條 GSM8K 訓練解答，在 MI250 上更新 768 步，監督 108,100 個位置。所有組計算相同的輔助分支，按組別更改損失係數。用教師卷積及 head expansion 後的 query 讀取兩套 GDN 狀態，對齊讀出；Attention 對齊套用 RoPE 的 K 與原生 V。表中誤差均為按教師訊號能量正規化的 MSE。

| W2 的蒸餾設定 | 原生 top-1 同答 | Cached top-1 同答 | 教師 query 讀出誤差 | KV 誤差 | 數學答對／48 | 數學與原生同答／48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 W2 | 80.88% | 81.25% | 0.0211 | 0.1561 | 40 | 37 |
| 僅 logits KL | 89.58% | 91.02% | 0.0284 | 0.1367 | 37 | 36 |
| KL + GDN 讀出 | 89.75% | 90.23% | 0.0137 | 0.1364 | 38 | 39 |
| KL + KV + hidden | 89.64% | 91.02% | 0.0269 | 0.0966 | 38 | 39 |
| 全部對齊 | 89.93% | 89.06% | 0.0136 | 0.0967 | 36 | 39 |

在同一組 32 段文本，原始 W2 同答 80.64%。補入教師 Attention KV 與教師 GDN 狀態、仍用學生 GDN query，同答升至 96.88%。只換教師 GDN query 則為 80.79%；兩者一起換回時完整 logits 逐值等於教師。這項介入支持記憶內容是這批文本的主要誤差來源。只探測單一教師 query 仍無法辨識完整狀態矩陣，數學表現也須另外量測。完整對齊比純 KL 的自由作答多解出 3 題、少解出 4 題。[E7、E8 彙總與配對區間](results/writer-placement/report.json) · [數學逐題答案](results/writer-placement/math-results.json) · [數學盲審引文](results/writer-placement/blind-math.jsonl)

原始 32 段的 W1／W2 同答計數在 4090 逐一重現。這裡的 Writer 入口在 prefill 與 decode 都持續生效。RidgeFill 的映射用於提前填寫晚層 prompt 快取，每個 decode 步仍恢復原始完整計算；Anchor 的跨層單寫多讀則共享狀態。本實驗保持各層獨立狀態，直接測量 Writer 的輸入深度。[RidgeFill](https://arxiv.org/abs/2611.09709) · [Anchor](https://arxiv.org/abs/2611.04327)

就 W5、W6 的數學差距，把原先分配給 4090 的全部 24 題以相同 prompt、greedy 與長度上限搬到 MI250 再測。W5 在兩台均答對 19/24，W6 在 4090 答對 6/24，在 MI250 答對 7/24。MI250 上 W6 相對 W5 多解出 1 題、少解出 13 題。這是看到主結果後做的同題硬體複核，重用題目；此批答對數差距在兩種硬體上皆出現。[複測題號](results/writer-placement/math-replay-plan.json) · [逐題跨硬體結果與作答引文](results/writer-placement/math-replay-results.json)

## Qwen3.5-2B 的 Writer 來源與 Reader 深度

這輪固定模型權重，完整執行為 24 層。層號從 0 起算，入口 20 指第 20 層計算前的 hidden state。W2、W7、W8、W9、W10 都必須完成前 20 個 Reader，接下來的 4 個 Reader 可選。每個後部記憶仍由該層原有的投影寫入一次。Gemma 實驗已暫停。

### 最終數學答案與布局選擇

從 GSM8K train 抽 48 題作為布局驗證，排除先前 Qwen 蒸餾用題。另從 GSM8K test 抽 96 題，排除先前開發及測試題，並檢查題目文本互異。主要選擇規則先比較驗證數學答對題數，同分再比較 WikiText 驗證 KL。確認集的基礎對照預先指定。在看到驗證分數後、評閱確認集答案前，另加入 W11、W12，檢查多留一至兩個可選 Reader 的代價。所有布局對同一題使用同款 GPU、相同非 thinking 提示、greedy decode，最多 1,024 個新 token。允許列式作答。規則無法解析時，評閱者只看題幹與生成原文，接受明確結論或已列出的最終算式。兩個集合共完成 2,000 條生成，819 份不同輸出逐一盲讀。[實驗設計](results/writer-oracle/design.json) · [驗證選擇](results/writer-oracle/selection.json) · [擴展確認對照](results/writer-oracle/frontier-confirmation.json) · [逐題答案、引文與配對統計](results/writer-oracle/report.json)

| 布局 | 入口 | 可選 Reader | 文字一致率 4090／R9700 | 數學驗證 /48 | 數學確認 /96 |
|---|---|---:|---:|---:|---:|
| W0 原生 | 原層 | 0 | 100%／100% | 42 | 80 |
| W2 | 16、20 | 4 | 80.88%／80.98% | 40 | 73 |
| W7 | 16、18、20 | 4 | 82.00%／81.94% | 40 | 69 |
| W8 | 16、17、18、19、20 | 4 | 82.78%／82.80% | 41 | 76 |
| W9 | 16、17、20 | 4 | 82.30%／82.58% | 39 | — |
| W10 | 16、19、20 | 4 | 81.36%／81.25% | 39 | — |
| W3 | 16、18、20、22 | 2 | 86.98%／86.82% | 41 | 75 |
| W11 | 16、17、18、19 | 5 | 78.39%／78.52% | 42 | 61 |
| W12 | 16、17、18 | 6 | 78.00%／77.82% | 34 | 62 |

文字欄使用同一批 96 段 WikiText、12,288 個預測位置，在兩台機器各跑一次。W8 對 W2 在 4090 提高 1.90 個百分點，以段落為單位配對 bootstrap 的 95% 區間為 [1.37, 2.44]。確認數學 W8 多解出 10 題、少解出 7 題，精確配對檢定 p = 0.63。W8 對原生少 4 題，準確率差的配對 95% 區間為 [−12.5, +4.2] 個百分點。W11 的驗證成績未在確認集重現。這裡的可選 Reader 數描述結構可以省略的上限，表中的數學與一致率都實際執行了 24 層。[4090 逐段結果](results/writer-oracle/placement-text.json) · [R9700 逐段結果](results/writer-oracle/r9700/placement-text.json)

### 教師記憶與執行深度

教師及學生各持有一份獨立快取。每一步教師都讀學生剛產生的 token。FA 介入替換教師歷史 K、V，保留學生 query。GDN 介入替換因果卷積後的 k、v、g、beta，保留學生 query，對齊各步更新後的遞迴矩陣。三款 GPU 的原生重播檢查均通過；另外替換教師 GDN query，可在完整深度逐值重現原生 logits。主比較使用學生自己的 query。[Oracle 實作](writer_oracle.py) · [4090 檢查](results/writer-oracle/oracle-ready.json) · [MI250 檢查](results/writer-oracle/mi250/oracle-ready.json) · [R9700 檢查](results/writer-oracle/r9700/oracle-ready.json)

| W2 前綴執行層數 | 自身記憶數學 /96 | 教師 GDN＋KV 數學 /96 | 自身記憶文字 Top‑1 | 僅教師 GDN | 僅教師 KV | 教師 GDN＋KV |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 73 | 80 | 80.88% | 85.45% | 90.35% | 96.71% |
| 22 | 0 | 0 | 37.73% | 38.48% | 38.08% | 38.66% |
| 20 | 0 | 0 | 23.52% | 23.12% | 23.81% | 23.44% |

24 層同時替換兩類記憶後，與原生均答對 80/96，兩者各獨自答對 6 題。對 W2 自身，替換記憶多解出 11 題、少解出 4 題，精確配對 p = 0.118。僅替換單類記憶的配對數學診斷使用確認集前 32 題；完整深度下，自身記憶、僅 GDN、僅 KV、兩者一起分別為 23、20、23、24 題，原生為 27 題。這批文字位置對精確 KV 更敏感，單類記憶的數學優勢則尚未確立。20 與 22 層的四個 /96 條件全部碰到長度上限。這個結論限於未做退出點適配、直接接原生末端 normalization 與 LM head 的連續截斷路徑。輸出表示與停止行為也是可能原因，已訓練退出點的可壓縮程度仍待實驗。連同 GDN query 一起修正，兩個深度分別仍是 0/32。[完整干預矩陣](results/writer-oracle/memory-text.json) · [R9700 複測](results/writer-oracle/r9700/memory-text.json)

看過文字早退結果後，另在確認集閱卷前固定一項補充對照。W2 固定執行前 20 層，剩餘配額保留最後一至三層，並與同層數的連續前綴比較。數學樣本是同一組 32 題。22 層保留第 22、23 層，23 層保留第 21、22、23 層。後者相對連續前綴多解出 15 題、少解出 0 題，精確配對 p = 0.000061；同批完整 W2 為 23/32、原生為 27/32。層的位置會改變早退結論。[補充設計](results/writer-oracle/tail-control.json) · [文字結果](results/writer-oracle/tail-text.json)

| 實際層數 | 連續前綴數學 /32 | 保留末層數學 /32 | 連續前綴文字 Top‑1 | 保留末層文字 Top‑1 |
|---:|---:|---:|---:|---:|
| 21 | 0 | 0 | 30.59% | 42.85% |
| 22 | 0 | 9 | 37.73% | 55.27% |
| 23 | 2 | 17 | 52.12% | 67.60% |

### 單層 Writer 的來源敏感度與成本

以 W8 為基準，一次只改一個記憶的來源，共 22 種干預。所有實驗都完整執行 24 層，最深 Writer 入口固定為 20。將第 23 層 FA 的 KV 來源從 20 移至 16，使 4090 的一致率下降 4.57 個百分點，R9700 下降 4.64 點。對第 22 層 GDN 作同一移動，分別下降 0.86、0.72 點。兩種移動在 4090 上的效應相差 3.71 點，配對段落 95% 區間為 [3.04, 4.37] 點。第 19 層 FA 的來源從其原生入口 19 移到 16，只下降 0.11 點。單層探針量測來源敏感度，尚未訓練或驗證逐層最優布局。[4090 全部單層干預](results/writer-oracle/bank-probe.json) · [R9700 複測](results/writer-oracle/r9700/bank-probe.json)

完整深度各布局在 B1、快取從 40 增至 41 個 token 時，實測均有 22 次後部 Writer 投影、3,762,552,832 個計數範圍內的矩陣 FLOPs，以及 10,825,728 bytes 持久快取。矩陣計數涵蓋 linear、mm、bmm、addmm 與 LM head。以下是未融合 PyTorch GDN / SDPA 原型的部署路徑，未納入 Oracle。端到端採 5 輪配對中位數，每輪 16 步；kernel 數字是 3 次單步裝置 trace 的 kernel 時間總和中位數。每個計時實驗的 GPU 單獨使用。

| 4090 主測 | 端到端 ms/token | GPU kernel 合計 ms/token |
|---|---:|---:|
| 原生 24 | 37.12 | 7.11 |
| W2 完整 24 | 39.49 | 7.24 |
| W8 完整 24 | 39.39 | 7.25 |
| W2 連續前 20 | 36.21 | 6.58 |

另一輪同場配對中，W2 保留末三層的 23 層路徑在 4090 為 39.42 ms/token，同輪原生 37.92；R9700 分別為 23.69 與 23.14。前 20 層路徑有少量端到端收益，但確認集數學為 0/96。這輪尚未觀察到兼顧原生數學準確率與實測加速的路徑。[布局成本及 kernel traces 統計](results/writer-oracle/latency.json) · [4090 末層路徑](results/writer-oracle/path-latency.json) · [R9700 末層路徑](results/writer-oracle/r9700/path-latency.json)

主要入口為 `writer_followup.py prepare`、`writer_oracle.py smoke`、`writer_oracle.py text`、`writer_followup.py worker <site>`。site 使用 `local`、`diamond`、`x570`，每題的執行機型已封存在 design。用 `writer_followup_score.py review` 匯出盲讀檔，`select` 鎖定驗證集選擇，`report` 產生配對統計。單層干預與末層路徑文字探針使用 `writer_bank_probe.py` 及其 `--tail` 選項；GPU 計時使用 `writer_profile.py` 與 `--tail`。

## W8 完整 24 層的第 23 層 KV 修復

第 23 層 KV 的來源從入口 20 前移到 16 時，一致率下降 4.57 個百分點。這次分開測兩件事：在原有入口 20 的位置換回教師 KV 能改善多少，以及保留入口 20、只更新 K/V 投影能學回多少。兩種實驗均完整執行 24 層，保留學生的 Query、Reader 及所有獨立記憶庫。對第 22、23 層的單庫結果仍須同時考慮層位置、記憶類型與後續可補償的層數。[設計與封存題號](results/writer-kv23/design.json) · [總表與控制檢查](results/writer-kv23/report.json)

### 先換記憶，再選擇訓練範圍

96 個固定 WikiText 段落共 12,288 個預測位置。只在第 23 層讀取處替換經原生 K normalization 和 RoPE 後的 K，或原生 V。自由生成時教師與學生分別維護快取；教師接收學生實際發出的 token。三款 GPU 都以相同前綴檢查，替換前後第 23 層的 Query 投影輸入與學生所有持久快取逐值一致，教師也可獨立重播。Oracle 作為干預參照，入口 20 的可學性能仍需實測。[單庫干預](results/writer-kv23/text-kv.json) · [K/V 成分對照](results/writer-kv23/text-components.json)

| 第 23 層讀到的記憶 | 原生教師 Top‑1 一致率 | 教師到學生 KL |
|---|---:|---:|
| W8 自身 | 82.78% | 0.1339 |
| 僅教師 K | 83.09% | 0.1290 |
| 僅教師 V | 92.64% | 0.0247 |
| 教師 K 與 V | 93.60% | 0.0214 |

沿用先前的 96 題作診斷。同時替換第 23 層 K/V 得 **78/96**，原 W8 為 **76/96**，新增答對 8 題、丟失 6 題，精確配對 p = 0.791。平均生成長度（不含 EOS）從 388.6 增至 411.5 token，中位數從 341.5 至 343，觸及 1,024-token 上限由 6 至 5 題。單換 K 或 V 只做文字評測。觸發小規模訓練的依據是明確的文字改善，這 96 題的數學差異仍有很大不確定性。[診斷逐題結果及得失題號](results/writer-kv23/diagnostic-scores.json)

### 固定資料與更新步數的蒸餾

兩個訓練組使用相同排序的 384 份 GSM8K train 問答與 384 段 C4、108,100 個預測位置、768 次更新、相同的 AdamW 與學習率排程。唯一的 loss 是原生教師到學生的完整詞彙 logits KL。最終權重取第 768 步。定點組只更新原本的兩個 2048 → 512 無偏置 K/V 投影。多 Writer 組沿用 E8 的範圍，包含第 16–23 層的 FA K/V 與 GDN 的 K/V、a、b 寫入參數。兩組在首步及末步均核對，送入第 23 層 K/V 投影的張量等於該層對實際 W8 入口 20 hidden state 做 input layernorm 的結果。多 Writer 組在末步檢查的樣本上，該入口已與教師不同。[定點訓練與來源檢查](results/writer-kv23/target23/training.json) · [多 Writer 訓練與來源檢查](results/writer-kv23/multi/training.json)

確認集使用預先封存的 **192 道新 GSM8K test 題**，排除先前評測題及訓練資料中的相同題幹。同題三組使用同一款 GPU、允許列式的相同提示、greedy decode 與 1,024-token 上限。解析含糊時以題幹與生成原文盲讀最終答案。配對估計以題目為單位。GPU 分鐘是單張專用 RTX 4090 從首個教師 forward 至最後一個 optimizer step 的同步牆鐘時間，包含來源檢查，排除載入模型、寫入權重與評測。

| 訓練範圍 | 可訓參數 | GPU 分鐘 | 文字 Top‑1 | 數學 /192 | 平均生成 token | 截斷題數 |
|---|---:|---:|---:|---:|---:|---:|
| W8 原樣 | 0 | 0 | 82.78% | 141 | 393.7 | 11 |
| 僅第 23 層 K/V | 2,097,152 | 3.98 | 91.06% | 148 | 388.8 | 11 |
| 多 Writer | 54,919,168 | 5.55 | 92.07% | 146 | 354.5 | 6 |

| 相同新題上的比較 | 新增答對 | 丟失答對 | 準確率差（百分點） | 逐題配對 bootstrap 95% 區間 | 精確 McNemar p |
|---|---:|---:|---:|---:|---:|
| 定點相對 W8 | 19 | 12 | +3.65 | [−2.08, +9.38] | 0.281 |
| 多 Writer 相對 W8 | 18 | 13 | +2.60 | [−3.12, +8.33] | 0.473 |
| 定點相對多 Writer | 12 | 10 | +1.04 | [−3.65, +5.73] | 0.832 |

定點組使用多 Writer 組 3.82% 的可訓參數，在這批新題淨增 7 題。單次訓練和 192 題仍不足以確立數學優勢或兩組等效；兩組的有效適配容量也不同。多 Writer 組的文字一致率較高，作答較短，截斷較少。[逐題答案、原文引證與得失題號](results/writer-kv23/confirm-scores.json) · [定點權重](results/writer-kv23/target23/writer.safetensors) · [多 Writer 權重](results/writer-kv23/multi/writer.safetensors)

研究問題限於預訓練 GDN–Attention 混合模型中，在固定記憶與依賴預算下，各庫的來源敏感度能否指導有效的適配分配。SwiftKV 的逐 token 早退、FusedKV 的來源差異與 RidgeFill 的 K/V 替換探針均為直接先例，詳見「與既有工作的關係」。

重跑入口為 `writer_kv23.py prepare`、`text`、`components` 與 `worker SITE SPLIT ARM`。診斷使用 `diagnostic oracle`；確認集使用 `confirm W8`、`confirm target23`、`confirm multi`。`writer_kv23_train.py train ARM` 蒸餾，`evaluate ARM` 產生文字結果。合併各站的數學輸出後可用 `writer_kv23_score.py review SPLIT` 建立盲讀清單、`score SPLIT` 重建逐題分數、`report` 核對兩組訓練投入並重建總表。

### W8 第 23 層的 K 與 V 等參數蒸餾

維持全部 24 層 Reader。K-only 與 V-only 各更新 1,048,576 個既有投影參數，使用相同的 768 份有序樣本、108,100 個預測位置及 logits KL。來源取自實際 W8 的入口 20。以下 192 題沿用上輪確認集，本輪作開發集。三種硬體均採同題配對生成，答案依既有規則抽取，保留可求值的最終算式。

| 訓練範圍 | 與原生教師的文字 Top-1 一致率 | 數學答對 /192 | 相對 W8 新增／丟失 | 撞到 1,024-token 上限 |
|---|---:|---:|---:|---:|
| W8 原樣 | 82.78% | 141 | — | 11 |
| K-only | 84.51% | 140 | 9／10 | 14 |
| V-only | 90.54% | 140 | 14／15 | 12 |
| K/V 合訓 | 91.06% | 148 | 19／12 | 11 |

V-only 相對 W8 的正確率差為 −0.52 個百分點，逐題配對 bootstrap 95% 區間為 [−6.25, +5.21]。V-only 與 K-only 各有 12 題獨自答對。第 23 層 V 能恢復大部分文字一致率，增加數學答對數的預設條件未達成，因此 263 題新測試集保持封存。本輪沒有啟動後續的 V 來源 16 與 20 蒸餾比較。詳見 [訓練與解封規則](results/writer-kv23/component-design.json) 和 [逐題結果](results/writer-kv23/component-dev-scores.json)。

### 為什麼第 23 層對 V 的來源特別敏感？

用同一批 96 段 WikiText、12,288 個位置比較兩個 Full Attention 層。各層的參照為以自身 W8 Reader 入口產生 K/V；干預將指定投影的來源前移三層，19→16 或 23→20。固定其他記憶讀出，改動的 hidden 正常流經後續 Reader。原配置的重播 logits 在每段均逐位相符。Top-1 翻轉率的分母是比較位置數。各層以自己的參照預測為準。

| 干預 | 第 19 層翻轉率 | 第 23 層翻轉率 |
|---|---:|---:|
| 僅 K 前移 | 3.24% | 3.04% |
| 僅 V 前移 | 4.59% | 16.08% |
| K/V 同時前移 | 5.26% | 16.67% |
| 將 V 差向量縮放到原 V 範數的 10% | 2.19% | 4.55% |
| 沿實際 V 造成的誤差方向，統一注入層出口 hidden 範數的 1% | 1.67% | 1.60% |

僅 V 前移時，翻轉率的層間差為 +11.49 個百分點，按段落配對的 95% 區間為 [+10.74, +12.25]。第 23 層的原始相對 V 誤差較小（40.97%，第 19 層為 46.12%），但 attention 分支輸出的變化已達該層輸入範數的 23.98%（第 19 層為 9.42%）。在層出口注入等幅小擾動時，兩層翻轉率差的 95% 區間為 [−0.35, +0.20] 個百分點。這將受測差異定位到 Reader 將 V 轉為 residual 更新的過程；等幅測試只涵蓋指定幅度與方向。[配對機制測試](results/writer-kv23/why23.json)

進一步將 K 固定在 W8 實際部署的入口 20，第 23 層 V 改由學生自身入口 23 產生作參照。V 分別取自入口 20、21、22 時，翻轉率為 16.14%、15.69%、14.16%。在入口 20 表示上只加回第 22 層 FFN 的實際 residual 增量，再照原流程正規化並投影，翻轉率降至 5.92%。從入口 23 單獨扣掉這筆增量則為 11.70%；單獨扣掉第 20、21 層 FFN 增量時分別為 2.99%、4.00%。各項都是固定 W8 前向軌跡的干預，殘差來自當次完整運算。[逐段殘差干預](results/writer-kv23/value-path.json)

R9700 在相同 96 段複測，V 來源前移三層使第 19、23 層的首選翻轉率分別為 4.26%、16.12%；只將 FFN22 增量加回入口 20 時為 5.97%，單獨扣掉該增量時為 11.89%。[R9700 層間對照](results/writer-kv23/why23-r9700.json) 與 [R9700 殘差干預](results/writer-kv23/value-path-r9700.json)。

最後用已使用過的 96 道 GSM8K 診斷題做探索性自由生成。每一步使用學生實際生成的歷史，固定第 23 層 K 在入口 20，僅修改新增的 V，並逐步保留已生成 token 的干預值。每個 worker 均檢查原樣重播的 logits 和快取逐位一致，處理 prompt 與兩次 decode 時，其餘記憶庫逐位一致。

| 第 23 層 V 使用的學生表示 | 答對 /96 | 對照 | 新增／丟失 | 截斷題數 |
|---|---:|---|---:|---:|
| W8 入口 20 | 76 | — | — | 6 |
| 自身入口 23 | 75 | W8 | 8／9 | 5 |
| 入口 20 加回 FFN22 增量 | 77 | W8 | 11／10 | 5 |
| 自身入口 23 扣掉 FFN22 增量 | 75 | 自身入口 23 | 7／7 | 4 |

第 22 層 FFN 的增量對第 23 層 V 的文字預測影響可跨硬體重現，但改用更深的 V 或單獨加回增量，均未在這批數學題顯示穩定的淨收益。實驗使用完整 24 層，未測推論加速。[自由生成逐題結果](results/writer-kv23/value-math-scores.json)

等參數訓練與文字測試可用 `writer_kv23_train.py train|evaluate k23|v23`。兩項機制測試各自執行 `writer_fa_depth_probe.py`、`writer_value_path.py`。數學干預使用 `writer_kv23.py worker SITE value-math ARM`，ARM 可選 `v-own23`、`v-plus-ffn22`、`v-omit-ffn22`；用 `writer_kv23_score.py review|score SPLIT` 盲抽與計分。

### 拆開同一個第 23 層 K/V 合訓 checkpoint

使用既有 W8、完整 24 層 Reader、入口 20，以及原有 192 道 GSM8K 開發題。從同一份合訓權重單獨裝回 K 或 V，共新增 384 條自由生成。每個 worker 核對指定投影與 checkpoint 逐位一致、另一投影與載入模型逐位一致。同一題的所有配置使用相同型號的 GPU、提示、greedy decode 和 1,024-token 上限。答案沿用原規則，包括可求值的最終算式；新遇到的 35 份含糊輸出按相同盲讀流程處理。這次訓練步數為零，263 題保留作將來確認。

| 第 23 層投影 | 數學答對／192 | 相對 W8 新增／丟失 | 文字 Top-1 對教師 | 截斷／192 |
|---|---:|---:|---:|---:|
| 原 K、原 V | 141 | — | 82.78% | 11 |
| 合訓 K、原 V | 142 | 11／10 | 83.34% | 13 |
| 原 K、合訓 V | 136 | 13／18 | 90.49% | 14 |
| 合訓 K、合訓 V | 148 | 19／12 | 91.06% | 11 |

文字欄沿用同一 checkpoint 已有的 96 段 WikiText 測試。與先前各自獨立訓練的 K-only、V-only 比，合訓分別為 19 得 11 失、16 得 8 失，兩組均淨增 8 題。在同一個合訓解中，將合訓 K 加回合訓 V 為 16 得 4 失，+6.25 個百分點，逐題配對 bootstrap 95% 區間為 [+1.56, +10.94]；將合訓 V 加回合訓 K 為 15 得 9 失，+3.13 個百分點，區間為 [−1.56, +8.33]。所有區間均為各項比較的開發集區間。

以答對率計算，兩項更新的交互對比為 (148 − 142 − 136 + 141)／192，即 +5.73 個百分點。按題配對重抽 20,000 次的 95% 區間為 [−0.52, +11.98]。合訓相對 W8 新答對的 19 題中，單留 K、單留 V 各自獨有 5 題、7 題，兩種單留配置都答對 4 題，只有完整合訓答對 3 題。這批題對「給合訓 V 配回合訓 K 有助於最終答案」的支持較清楚；整體交互作用的大小與能否推廣到新題仍待確定。研究決策為保留完整合訓當開發基線，V-only／FFN22 補償分支收束於文字機制結果。

[逐題答案、得失題號、配對區間與四組正誤分布](results/writer-kv23/joint-dev-scores.json) · [同一 checkpoint 的文字拆解](results/writer-kv23/target23/component-swap-text.json)。重跑使用 `writer_kv23.py worker SITE joint-dev joint-k` 或 `joint-v`；用 `writer_kv23_score.py review joint-dev --batch TAG` 整理盲讀資料，收齊後執行 `writer_kv23_score.py score joint-dev`。

### 原生模型在同一批 192 題上的能力保留

同題同硬體補跑原生 W0 的 192 條生成，沿用非 thinking 提示、允許列式、greedy 解碼及 1,024-token 上限。W0 答對 150 題，W8 答對 141 題，第 23 層 K/V 合訓答對 148 題。合訓與 W0 比，各自獨有 12 題與 14 題，總分差兩題。

| 依 W0 最終答案分組 | W8 | K/V 合訓 | 合訓相對 W8 得／失 |
|---|---:|---:|---:|
| W0 答對的 150 題 | 128 | 136 | 14／6 |
| W0 未答對的 42 題 | 13 | 12 | 5／6 |
| 全部 192 題 | 141 | 148 | 19／12 |

合訓救回 W8 漏掉的 22 題中的 14 題，同時丟失 W0、W8 共有的 128 題中的 6 題。在原生答對子集的淨收益為 +5.33 個百分點，按題配對 bootstrap 95% 區間為 [0.00, +11.33]，雙側精確 McNemar p=0.115。整體淨增七題由該子集的 +8 及其餘題的 −1 構成。[原生逐題對照與區間](results/writer-kv23/native-dev-scores.json)

### 以第 19 層的 Attention 後殘差寫入

保持層 16–19 自身的寫入來源，將第 20–23 層各自的 Writer 集中到第 19 層 Attention 後、FFN 前的殘差。比較完整執行與全程略過 FFN19。兩組都在可選分支前完成四庫寫入；prefill 和三次 cached decode 交替執行長短路徑時，所有快取逐位相同，恢復完整路徑的 logits 也逐位相同。以 W8 的同一殘差在入口 20 延後執行投影作獨立對照，完整路徑得到相同的 logits 及快取。

| 配置 | 4090 文字一致率 | R9700 文字一致率 | 既有開發 96 題答對 |
|---|---:|---:|---:|
| W11，入口 19 | 78.39% | 78.52% | 61 |
| Attention 後取值，保留 FFN19 | 78.30% | 78.52% | 65 |
| Attention 後取值，略過 FFN19 | 71.09% | 70.97% | 54 |
| W8，入口 20 | 82.78% | 82.80% | 76 |
| W0 原生 | 100% | 100% | 80 |

即使保留 FFN19 的 Reader 計算，只將寫入來源從 FFN 後前移到 FFN 前，相對 W8 仍為 8 得、19 失。固定中間來源後再略過 FFN19，則為 9 得、20 失。略過 FFN19 使每個 cached token 所計矩陣 FLOPs 由 3.763G 降至 3.687G（−2.01%），快取容量及後部 Writer 的 22 次投影維持一致。短路徑的中位數耗時在 4090 為 31.36 ms/token，原生為 29.76；R9700 為 23.50，原生為 22.22。以 40-token prompt、32 個固定 decode step、八個配對段落評估。這個落點未呈現數學或速度優勢。[逐題得失](results/writer-kv23/sublayer-dev-scores.json) · [4090 文字與快取檢查](results/writer-kv23/sublayer-text-local.json) · [4090 延遲](results/writer-kv23/sublayer-profile-local.json) · [R9700 延遲](results/writer-kv23/sublayer-profile-x570.json)

### 凍結權重的 512 題複驗與第 23 層蒸餾

從 GSM8K train 另抽 512 題，排除本研究中 Qwen 適配與選型題，亦以題幹去除與官方 test 的重複。原生 W0、W8 與第 23 層合訓均採相同提示、逐題相同硬體和 1,024-token 上限。凍結既有 checkpoint，模型未根據這 512 題更新。此處的獨立性限於本研究的 Qwen 後訓練與選型。

| 按 W0 作答分組 | W8 | K/V 合訓 | 合訓相對 W8 新增／丟失 |
|---|---:|---:|---:|
| W0 答對的 400 題 | 340 | 353 | 33／20 |
| W0 未答對的 112 題 | 43 | 33 | 8／18 |
| 合計 512 題 | 383 | 386 | 41／38 |

主要配對比較為 +0.59 個百分點，按題 bootstrap 95% 區間 [−2.73, +3.91]，精確 McNemar p=0.822。原生答對子集為 +3.25 個百分點，區間 [−0.25, +6.75]；原生未答對子集為 −8.93 個百分點，區間 [−17.86, 0.00]。在 W0 給出明確錯誤數字的 102 題中，W8 有 30 題給出相同錯誤數字，合訓為 40 題，配對 14 得、4 失；W8 原先答對又被合訓弄錯的 18 題中，7 題轉為 W0 的同一錯誤數字。此項一致性分析為探索性。W0、W8、合訓的截斷數分別為 17、42、26；原生答對組救回的 33 題中，18 題的 W8 輸出觸及上限。[預先鎖定的複驗設計](results/writer-kv23/retention-design.json) · [逐題與分組結果](results/writer-kv23/retention-dev-scores.json)

### 原生 Writer 用於讀題或作答

固定完整 24 層與原生權重，在原有 192 題切換一次 W0 與 W8。prefill 包含完整提示並產生第一個答案 token，decode 延用同一份 KV、卷積與遞迴快取。逐題同款 GPU。原生讀題、W8 作答為 143/192（相對 W8 為 11 得、9 失）；W8 讀題、原生作答為 146/192（18 得、13 失）。全程 W8 為 141，原生為 150。兩個混合方案相對 W8 的配對區間均含零。在相同的 192 題 prompt 上直接比對 token ID，190 題具有相同的首個輸出 token；兩個混合方案對 W8 的答對狀態變化均發生於這 190 題。固定後續為 W8 時，即使首 token 相同，換入原生 prompt 快取仍能改變個別答案。[逐題結果與首 token 對照](results/writer-kv23/phase-dev-scores.json)

### 第 19 層 FFN 先寫，Attention 可選

給定入口 hidden state h，第 19 層以原有權重計算 f=FFN(post_attention_layernorm(h))，從 h+f 寫入第 20–23 層的四庫記憶。完整 Reader 回傳 (h+Attention(h))+f，略過 Attention 時回傳 h+f；第 19 層自身的 K/V 仍照常寫入。這同時調整 Writer 表示與該層 Reader 的分支組合，完整路徑僅執行一次 FFN，計數的矩陣 FLOPs、Writer 投影次數、快取容量與 W8 相同。交替長短路徑的固定輸入檢查確認所有快取精確相等，恢復完整路徑時 logits 逐位相同。公式省略 Attention 既有的輸入正規化與輸出閘門。

| 模型 | 舊 96 題 | 文字 Top-1（4090） |
|---|---:|---:|
| W0 | 80 | 100.00% |
| W8 | 76 | 82.78% |
| FFN19 先寫，保留 Attention | 82 | 79.44% |
| FFN19 先寫，略過 Attention | 61 | 76.45% |

完整配置相對 W8 為 11 得、5 失，略過 Attention 相對完整配置為 2 得、23 失。此為重複使用的 96 題上的探索結果。略過 Attention Reader 在這個上下文的計數矩陣 FLOPs 僅降低約 0.67%。[逐題配對](results/writer-kv23/ffnsource-dev-scores.json) · [文字、執行計數與快取檢查](results/writer-kv23/ffn19-text-local.json) · [4090 計時](results/writer-kv23/ffn19-profile-local.json) · [512 題延伸評估設計](results/writer-kv23/ffn19-replication-design.json)

### 512 題上延長作答時間與 FFN19 複驗

同一題在同一款 GPU 做 greedy decode。對四個配置在 1,024 token 仍未終止的全部 124 條輸出，重跑至 EOS 或 2,048 token，逐條核對前 1,024 個 token ID 的雜湊。其他已終止輸出沿用原文。括號內為碰到該上限的題數。

| 生成上限 | 原生 W0 | W8 | 第 23 層 K/V 合訓 | FFN19 先寫，完整 Reader |
|---|---:|---:|---:|---:|
| 1,024 token | 400（17） | 383（42） | 386（26） | 382（39） |
| 2,048 token | 400（10） | 395（23） | 394（14） | 386（23） |

放寬上限後，W8 新增 14 題、丟失 2 題，合訓新增 8 題、丟失 0 題，原生則為 2 得、2 失。以 2,048 token 比較合訓與 W8，結果為 35 得、36 失，正確率差 −0.20 個百分點，95% 配對 bootstrap 區間 [−3.52, +3.13]。在原生答對的 400 題內為 25 得、19 失，在原生失分的 112 題內為 10 得、17 失。[延長前後的逐題配對](results/writer-kv23/retention-long-scores.json)

FFN19 配置由舊 96 題選出，和這 512 題無重疊。在 1,024 token 上相對 W8 為 49 得、50 失；在 2,048 token 上為 47 得、56 失，區間 [−5.66, +2.15] 個百分點。後者在原生答對子集中為 36 得、36 失。據此結束以 FFN19 先寫入改善數學分數的這輪試驗。[1,024-token 複驗](results/writer-kv23/ffnsource-repl-scores.json) · [2,048-token 複驗](results/writer-kv23/ffnsource-long-scores.json)

### 原蒸餾的長度門檻與數學表現

原蒸餾收錄的 384 份數學資料皆符合「部署提示加完整人工參考解答至多 192 token」。用相同 tokenizer 與門檻將上述 512 道開發題分組（235／277 題）。在 1,024-token 評估中，K/V 合訓相對 W8 在門檻內為 19 得、8 失，超出門檻為 22 得、30 失。放寬至 2,048 token 後，分別為 16 得、8 失與 19 得、28 失，兩組的改善幅度相差 6.65 個百分點，探索性的分層 bootstrap 95% 區間 [0.26, 12.98]。這些分組同時反映題幹、參考解答長度及題目難度等差異。[長度定義與分組結果](results/writer-kv23/training-length-coverage.json)

另一組對照將原訓練的 128 道數學題換成完整長度 193–320 token 的解題軌跡，其他 256 道數學題與 384 份 C4 保持原順序。兩組從相同的 W8 權重開始，均更新同一對 K/V 投影，前向計算使用完全相同的 768 段序列、118,759 個位置；每一步的 KL 目標數相同，合計 108,100 個。只在替換的 128 題調整位置，一組保留提示與解答前段，另一組保留提示並將同樣多的目標均勻分散到解答末段。兩個遮罩各有 3,922 個對方未用的目標位置，佔全部目標的 3.63%。主比較為另抽 512 道開發題上、2,048-token 上限下的逐題最終答案；263 道保留題繼續封存。[資料及預設比較](results/writer-kv23/coverage-design.json)

以 GSM8K 人工解答中標記的算式數，將第一批 512 題分成至多兩式、三式、四式以上。各組落在 192-token 門檻內／外的題數分別為 138／24、84／59、13／194。對每組內的短長差異，按兩邊共同覆蓋的題數加權後，原合訓相對 W8 的短長差距從 6.65 個百分點縮為 0.66，分層 bootstrap 95% 區間 [−7.93, +8.94]。這裡的算式數取自人工參考解答，無法直接測出模型用了多少步；估計也受各組重疊題數影響。[分組、權重及配對得失](results/writer-kv23/reference-step-retention.json)

### 同一組長解題軌跡，只改蒸餾位置

五個配置在第二批 512 道開發題上完成 2,560 條生成。每題固定相同 GPU、完整 24 層和 2,048-token 上限，允許列式，評分採逐題最終數值。兩個新訓練組各更新 768 步、2,097,152 個參數，訓練資料雜湊相同；以單張 RTX 4090 計時，解答前段組為 235 秒，分散位置組為 233 秒。

| 配置 | 最終答對／512 | 觸及上限 | 相對 W8 新增／丟失 |
|---|---:|---:|---:|
| 原生 W0 | 411 | 14 | 45／38 |
| W8 | 404 | 17 | — |
| 原第 23 層 K/V 合訓 | 405 | 15 | 35／34 |
| 長題只蒸餾解答前段 | 403 | 21 | 35／36 |
| 長題蒸餾位置分散至末段 | 403 | 19 | 32／33 |

兩個新訓練組各獨有 19 題答對，主要比較的配對差為 0.00 個百分點，95% bootstrap 區間 [−2.34, +2.34]。原訓練長度門檻內，分散組對前段組為 9 得、7 失，門檻外為 10 得、12 失。依原蒸餾門檻與參考算式數分組的區間皆屬探索性。這次干預觸及 128 份長解答，兩份遮罩各有 3,922 個不同目標；兩組實際產生不同的 K、V 權重。維持這個預算時，尚未看到擴散蒸餾位置帶來數學收益。[逐題答案和配對比較](results/writer-kv23/coverage-dev-scores.json) · [前段組訓練記錄](results/writer-kv23/early-targets/training.json) · [分散組訓練記錄](results/writer-kv23/spread-targets/training.json)

將兩批互不重疊的 512 題合併，只比較兩批皆使用的凍結配置及 2,048-token 上限。原生 W0 答對 811/1,024，W8 和原第 23 層 K/V 合訓各答對 799/1,024，合訓相對 W8 為 70 得、70 失，差值 95% 配對區間 [−2.25, +2.25] 個百分點。在原生答對的 811 題上，合訓對 W8 有 49 得、38 失；原生失分的 213 題上則為 21 得、32 失。兩批都是本研究從 GSM8K train 抽取的開發題；池化結果用來描述任務得失。原生和 W8 在 180 題上得失互換，W8 取回 84 題，同時丟掉原生答對的 96 題。[兩批共同配置的完整配對](results/writer-kv23/pooled-retention.json)

### 在原生與 W8 答案不同的題上恢復個別記憶來源

從第一批 512 題的 2,048-token 結果中，依 W0 與 W8 正誤分層隨機抽出 96 題。以相同 GPU、凍結權重及完整 24 層生成。第一種干預把 GDN21、GDN22 的來源從入口 20 各移到學生自己的入口 21、22，維持第 23 層 K/V 取自入口 20。第二種干預只將第 23 層的 K/V 改取學生入口 23。所有狀態跟隨各自實際生成的歷史。在 4090 的 prefill 和 cached decode 中，hook 核對兩個 GDN 的 QKV 與末層 K、V 投影實際讀取的正規化輸入。GDN 干預包含其循環讀出使用的 Q；兩種干預各自把最深記憶來源推至 22 或 23，推理彈性因而降低。[抽樣設計與實際來源](results/writer-kv23/bank-recovery-design.json) · [投影輸入核對](results/writer-kv23/bank-recovery-source-check.json)

| 原有最終答案 | 抽樣題數 | 恢復 GDN21、22 答對 | 恢復第 23 層 K/V 答對 |
|---|---:|---:|---:|
| 原生對，W8 錯 | 32 | 18 | 17 |
| 原生錯，W8 對 | 32 | 22 | 18 |
| 兩者都對 | 16 | 15 | 15 |
| 兩者都錯 | 16 | 3 | 0 |

32 道原生獨有的正解中，兩種干預共同救回 12 題，僅 GDN 救回 6 題，僅末層 K/V 救回 5 題，兩者都未救回 9 題。兩種恢復方式會影響不同題目；本次規模不足以排定 GDN 與 Attention 的整體優先度。表格按原答案正誤刻意富集，應解讀各組內得失。[已盲讀的最終答案、逐題比較及獨有題號](results/writer-kv23/bank-recovery-scores.json)

### 固定最深入口 20 的 GDN21 × GDN22 位置對照

以 GDN21、GDN22 各自的來源入口（18 或 20）組成四個配置。第 23 層 Attention 的 K/V 一律來自入口 20，16–20 層沿用 W8，全程執行 24 層。每道題沿用相同 GPU、允許列式的提示、greedy 解碼與 2,048-token 上限。主要評估為第二批隨機抽取的 512 道開發題；第一批按 W0/W8 正誤富集的 96 題單獨分析。主效應取另一庫兩種來源下的平均正確率變化，交互作用為兩者同時移動的變化減去兩個單獨移動的變化。按題配對重抽樣 50,000 次，對三項對比採 Bonferroni 調整區間。[配置、抽樣與預設統計](results/writer-kv23/gdn-placement-design.json)

在 4090、MI250、R9700 的 prefill 和 cached decode 上，hook 逐值核對 GDN21/22 的 QKV、a、b 三項投影及 Attention23 的 K、V 投影都讀到指定入口。四個配置在每一款 GPU 的同一階段都使用相同的計數矩陣 FLOPs 與快取容量。以 32-token prefill 後再解碼一個 token 計算，4090 的四組均為 3,762,552,832 個矩陣 FLOPs 和 10,727,424 bytes 的快取；這組測量涵蓋 LM head。[4090](results/writer-kv23/gdn-placement-check-local.json) · [MI250](results/writer-kv23/gdn-placement-check-diamond.json) · [R9700](results/writer-kv23/gdn-placement-check-x570.json)

### 在單個 GDN 分開選擇 Query 與狀態更新來源

沿用凍結權重。以先前獨立的富集 96 題選定後續干預對象，規則為單獨前移後改變最終正誤題數較多的庫。GDN21 改變 35 題，GDN22 改變 34 題；據此選 21。第二批 512 題的來源干預結果不參與選層。四個配置使用同樣的分拆投影實作：Query 取自入口 18 或 20，K、V、a、b 也取自入口 18 或 20。卷積會保留各組自身的歷史 Q 通道，輸出閘門一直在 Reader。四組無須增加持久快取。另以原有融合投影在兩個同源端點的自由生成作數值實作對照。[預設比較](results/writer-kv23/gdn-component-design.json) · [選層逐題記錄](results/writer-kv23/gdn-component-selected.json)

512 題的整庫位置對照如下。入口 20 的 W8 為同題的逐題比較基線。

| GDN21 來源 | GDN22 來源 | 數學答對／512 | 相對 W8 新增／丟失 | 在原生與 W8 都答對的 366 題內保住 |
|---|---|---:|---:|---:|
| 20 | 20 | 404 | — | 366 |
| 18 | 20 | 397 | 28／35 | 347 |
| 20 | 18 | 394 | 32／42 | 337 |
| 18 | 18 | 397 | 40／47 | 334 |

原生 W0 在這批答對 411 題。在原生答對、W8 失分的 45 題中，單移 GDN21 救回 18 題，單移 GDN22 救回 24 題，兩種方式共同救回 12 題、各自獨有 6 題和 12 題。兩庫都前移救回 23 題。以百分點計，前移 GDN21 的平均主效應為 −0.39，校正區間 [−3.32, +2.54]；GDN22 為 −0.98 [−4.20, +2.25]，交互作用為 +1.95 [−2.93, +7.03]。在富集 96 題中，W8、單移 21、單移 22 和雙移分別為 48、51、56、54 題。兩批抽樣分布不同，分開解讀。[兩批逐題得失、交互作用與各庫獨有題號](results/writer-kv23/gdn-placement-scores.json)

對分拆 Q/KV 的實作，額外以全寬投影切片作診斷對照。在融合與分拆實作各自內部，更改 Q 來源時，GDN21 的遞迴矩陣和卷積的 K/V 通道在固定輸入上都精確匹配原狀態來源；Q 通道匹配所選 Query 來源。八個配置（兩庫各四種）在每款 GPU 上交替執行 24、20、22、21、24 層，快取與各自全深度路徑逐值相等，恢復 24 層的 logits 逐位相等。相同來源下改變投影矩陣切分可能引入數值差異；因此數學主比較四組均使用分拆算子，並獨立報告融合端點。[4090](results/writer-kv23/gdn-component-check-local.json) · [MI250](results/writer-kv23/gdn-component-check-diamond.json) · [R9700](results/writer-kv23/gdn-component-check-x570.json)

### 原生模型與 W8 在兩項 BBH 數學任務的能力保留

固定原生 W0 與完整深度 W8，在本機的 BBH 多步整數算式、物件計數兩個完整任務各取 250 題。兩個配置逐題配對 GPU，沿用允許列式的提示與 2,048-token 上限。此比較獨立於 GDN 選層結果。逐題核對多步算式的抽象語法樹只含整數、加、減、乘與一元負號，運算結果與 250 個標準答案完全相符。兩任務各自報告配對得失與 Bonferroni 調整 bootstrap 區間。[題目清單、資料檔雜湊與評估協定](results/writer-kv23/math-transfer-design.json)

GDN21 的分拆投影在第二批 512 道 GSM8K 上得到以下結果。Q 指包含卷積的 Query 通道；狀態來源供應 K、V、a、b。逐題得失以同樣採分拆算子的 20／20 組為基線。

| Q 入口 | 狀態入口 | 答對／512 | 新增／丟失 | 觸及上限 |
|---:|---:|---:|---:|---:|
| 20 | 20 | 400 | — | 21 |
| 18 | 20 | 395 | 23／28 | 14 |
| 20 | 18 | 401 | 37／36 | 14 |
| 18 | 18 | 400 | 34／34 | 22 |

前移 Q 的平均主效應為 −0.59 個百分點，同時 95% 區間 [−3.03, +1.86]；前移狀態為 +0.59 [−2.64, +3.81]，交互作用為 +0.78 [−3.52, +5.27]。將相同來源 20／20 的融合投影改成分拆投影，相對原 W8 出現 8 得、12 失；在 18／18 對應的融合端點則為 14 得、11 失。這些端點提供實際生成的數值實作對照。[逐題答案與主效應](results/writer-kv23/gdn-components-scores.json)

以同一批八段、每段 32 個 cached token 的配對計時比較，4090 的 W8、Q18／狀態20、Q20／狀態18 中位數分別為 31.72、32.07、31.88 ms/token，原生為 29.80；R9700 依序為 23.22、23.37、23.37，原生為 22.25。這次兩個混合來源路徑均完整執行 24 層，牽涉不同的投影切分與快取讀取。[4090 計時](results/writer-kv23/gdn-component-profile-local.json) · [R9700 計時](results/writer-kv23/gdn-component-profile-x570.json)

| BBH 任務 | 原生 W0 | W8 | W8 相對原生新增／丟失 | 正確率差，同時 95% 區間 |
|---|---:|---:|---:|---:|
| 多步整數算式（250 題） | 244 | 242 | 5／7 | −0.8 pp [−4.0, +2.4] |
| 物件計數（250 題） | 194 | 202 | 24／16 | +3.2 pp [−2.4, +8.8] |

兩任務所有輸出均可擷取最終數值，原生在物件計數有一條觸及 2,048-token 上限。按最外層運算子檢查，75 道乘法題原生答對 75、W8 答對 72，88 道加法題則為 83 與 85；這些分組僅作描述。物件計數有 40 題在兩模型間改變正誤，算式為 12 題，兩任務難度與原生成績也不同。[逐題最終答案與配對結果](results/writer-kv23/math-transfer-scores.json)

### 同一道計數題改變物件順序

從既有 BBH 物件計數 250 題出發，保留每一項的數量和名詞片語、題目類別、生成提示及原 GPU。全部 250 題測逆序，另在至少三項的 227 題測一個預先固定、和原序與逆序都不同的排列。兩項清單有 23 題，原序與逆序已窮盡排列。每個新提示均檢查片語多重集合未變，依類別獨立重算數量，核對原標準答案。主要指標為一題在所有受測順序都答對，推論單位是原題。另計算嚴格多數票；沒有過半數值時取原序答案，所需生成次數為每題二至三次。[順序、題號和評估定義](results/writer-kv23/count-order-design.json)

為進一步測試能否按題目選擇類別，將原本單一具名類別的 148 題，在相同硬體內配對，要求類別及正確數字均不同。共得到 73 對，每個來源最多使用一次，另有 2 題未配對。將每對物件隨機交錯，保留各自內部順序，對同一份混合清單分別問兩個原始問題；逐一重算後，兩答案都與原題一致。以兩問都答對為每對的主要結果。四種配置為全程 W0、全程 W8，以及在 prompt 和 decode 邊界切換一次的兩個方向；全部執行 24 層，prefill 包含第一個輸出 token，後續沿用同一份持久快取。這是依原題構造的配對干預。[配對清單、來源與協定](results/writer-kv23/count-select-design.json)

| 物件計數的同題讀法 | 題數 | 原生 W0 | W8 | W8 相對 W0 得／失 |
|---|---:|---:|---:|---:|
| 原序 | 250 | 194 | 202 | 24／16 |
| 逆序 | 250 | 194 | 184 | 17／27 |
| 第一個固定打亂排列 | 227 | 183 | 165 | 12／30 |
| 所有受測順序皆答對 | 250 | 156 | 150 | 17／23 |
| 同題多數票，無過半回到原序 | 250 | 205 | 203 | 19／21 |

「所有受測順序皆答對」的 W8 差值為 −2.4 個百分點，按原題配對的 95% 區間為 [−7.6, +2.4]。每道原題等權，先平均其不同順序的正確率，再在 250 題上平均，W0 為 79.2%、W8 為 76.4%，差值區間 [−6.27, +0.53] 個百分點。原序只有 W8 答對的 24 題中，W8 在 9 題能保持所有受測順序都答對；這 9 題中原生也都曾在其他順序答對。原序只有原生答對的 16 題中，原生有 10 題能保持全對，其中 6 題 W8 在每個受測順序都答錯。多數票相對原序，W0 為 17 得、6 失，W8 為 9 得、8 失；每題支付 2 或 3 次生成。[每題各順序答案與配對區間](results/writer-kv23/count-order-scores.json)

原題中有 46 份清單包含非目標類別；這一組在原序上為 W0 25 對 W8 32，逆序為 26 對 23，所有受測順序都答對則為 14 對 15。其他 204 題在原序上的分數為 W0 169、W8 170。這是觀察原作答後做的探索性分組。[原題組成與分組得失](results/writer-kv23/count-order-scores.json)

為區分讀題和作答階段，在同一批具有至少三項的 227 題另取一次固定打亂排列，每題均排除原序、逆序與前一個排列，且逐題重算標準答案。用完整 W0、完整 W8 與兩個 prompt/decode 混合配置重新生成。這項複驗提供新排列，原題與前一批相同。[新排列與預設比較](results/writer-kv23/count-phase-design.json)

### 同一清單切換目標類別

| 提示階段的 Writer | 後續生成的 Writer | 兩類都答對／73 份 | 個別答案答對／146 題 |
|---|---|---:|---:|
| W0 | W0 | 35 | 92 |
| W8 | W0 | 36 | 98 |
| W0 | W8 | 27 | 88 |
| W8 | W8 | 31 | 86 |

各自詢問原本的兩張單類清單時，W0 在 53 對中兩題皆對，W8 為 55 對。合併並交錯清單後，W0 降到 35 對，W8 降到 31 對。合併同時增加清單長度與另一類物品。混合清單上，W8 相對 W0 為 9 得、13 失，差 −5.48 個百分點，按清單配對重抽的 95% 區間為 [−17.81, +6.85]。以兩題皆對衡量，改用 W8 提示寫入的平均效應為 +3.42 個百分點，後續生成改用 W8 為 −8.90 個百分點，兩者的同時 95% 區間都跨零。所有配置逐題保持相同硬體、完整 24 層、greedy 生成與 2,048-token 上限。[584 條生成的逐題答案、配對清單和階段效應](results/writer-kv23/count-select-scores.json)

### 第二個固定排列上的提示寫入與生成寫入

| 提示階段的 Writer | 後續生成的 Writer | 答對／227 | 觸及生成上限 |
|---|---|---:|---:|
| W0 | W0 | 177 | 2 |
| W8 | W0 | 178 | 0 |
| W0 | W8 | 166 | 1 |
| W8 | W8 | 165 | 0 |

W8 在這個新排列相對 W0 為 18 得、30 失，差 −5.29 個百分點，按題配對的 95% 區間為 [−11.45, +0.44]。在相同的 227 題上將原序、逆序及兩個打亂排列等權平均，W0 為 77.31%，W8 為 74.01%，差 −3.30 個百分點，按原題配對重抽的 95% 區間為 [−6.61, −0.11]。四種排列都答對則為 118 對 114，W8 為 15 得、19 失。區間適用於這些受測排列，尤其後一輪的題目已在前一輪見過。[908 條生成的逐題答案與四排列比較](results/writer-kv23/count-phase-scores.json)

在第二個排列，切換至 W8 提示寫入的平均效應為 0.00 個百分點，同時 95% 區間 [−3.96, +3.96]。切換後續生成至 W8 的平均效應為 −5.29 個百分點 [−11.23, +0.66]。兩個計數干預上，373 個提示的兩種 Writer 均產生相同的首個 token ID。在固定原生生成時，只換提示寫入仍使 227 題中的 13 題由錯轉對、12 題由對轉錯；固定 W8 生成時則為 11 得、12 失。提示快取能改變個別答案，答對總數的差異主要隨後續生成的配置移動。[首 token、提示快取與固定生成配置的配對結果](results/writer-kv23/count-prefill-analysis.json)

### 第 23 層合訓與原生模型的錯誤數字

在前述兩批 512 道 GSM8K 開發題的 2,048-token 生成中，原生模型有 197 題給出可擷取且錯誤的數值。在這些題上，W8 與原生給出相同錯誤數字的有 60 題，第 23 層 K/V 合訓為 73 題。第一批的相符數從 32/106 到 41/106，第二批從 28/91 到 32/91。合併後新出現相同錯誤數字 26 題、消失 13 題，配對差 +6.60 個百分點，95% bootstrap 區間 [+0.51, +12.69]，雙側精確 McNemar p=0.053。可追溯到 15 題原先 W8 答對、合訓後改答與原生相同的錯誤數字，也有 9 題從原生同款錯答改為答對。兩模型在全部 1,024 題同為 799 題答對。這是既有答案的探索性比較，無法從數字相符推定兩者犯錯的推理步驟。[兩批配對與逐題轉換](results/writer-kv23/pooled-retention.json)

### 人工解答前綴對數字還留下多少預測誤差

回到原本蒸餾使用的 384 道 GSM8K 訓練題，將題幹及人工解答重新分詞，逐題核對實際訓練 token ID。定位 `####` 末行的數值以及 897 個 `<<...=結果>>` 中等號右側的數值，只計涵蓋數字的 token。在相同人工前綴下逐位置檢查原生 W0、W8、合訓的 top-1；同一個多位數內也供給正確前綴。359/384 題的末行答案與最後一個標記算式結果數值相同。

| 數值中全部數字均預測正確 | 原生 W0 | W8 | 第 23 層 K/V 合訓 |
|---|---:|---:|---:|
| 384 個末行答案 | 384 | 380 | 383 |
| 897 個算式結果 | 889 | 879 | 884 |

按單個數字 token 計，原生在末行為 835/835，在算式為 1,876/1,884。完整人工解答下，教師的首選與算式或末行標註數字相異的地方僅 8 個。這項檢查固定了人工解題過程，錯誤的運算選擇、算式左側和學生自行生成的推理歷史都在量測範圍外。[三組預測、數字跨度與平均負對數機率](results/writer-kv23/numeric-targets-summary.json)

### 重播 W8 自己生成的推理前綴

從兩批 GSM8K 的 225 個 W8 錯答和 84 個 W8 答對、原生答錯的案例出發，在末行取可核對的明確數值。以完整輸出 token ID 雜湊核對反分詞，再定位實際答案與對照值首次出現相異單個數字 token 的位置。錯答對照正解；W8 獨有的正解對照原生當時給出的錯值。每個配置都用自己的 Writer 從頭處理相同的 W8 題幹與推理前綴，保留完整 24 層，沿用原 GPU 型號。這項診斷觀察兩個候選數字的 logit 排序及全詞表首選。

| 固定的 W8 推理歷史 | 可定位／來源題數 | 原生較偏好正確數字 | W8 較偏好正確數字 | 合訓較偏好正確數字 |
|---|---:|---:|---:|---:|
| W8 自由生成答錯 | 166／225 | 0 | 0 | 0 |
| W8 自由生成答對、原生自由生成答錯 | 59／84 | 59 | 59 | 59 |

W8 一次重算完整前綴時，全詞表首選在 224/225 個位置重現逐 token 生成時的數字。166 個錯答中包含 67 道原生自由生成原本答對的題；給定 W8 的這段歷史，原生在這 67 個位置全部將錯誤數字排在正確數字前。59 個 W8 獨有的正解中，原生把正確數字排在自身先前所選錯誤數字前的有 59 個，全詞表首選就是正確數字的有 40 個。錯答組中有 153/166 題在末行前的最後一個獨立數值已等於最終錯答，正解對照組有 56/59 題已寫出正解。數字子詞與前綴的選取依賴已有自由生成，因此這些比率只描述可定位子集。[逐題前綴與納入流程](results/writer-kv23/rollout-digit-design.json) · [三款 GPU 的重播結果與分組](results/writer-kv23/rollout-digit-summary.json)

為估計學生軌跡裡能直接用算術程式核對的材料量，在 1,024 條 W8 輸出中提取完整數學標記或獨立一行內形如 `A op B = C` 的整數等式；除法限整除。225 個最終錯答中有 108 條含可核算等式，共 465 式，其中 3 條軌跡的 4 式有算術錯誤。799 個最終正解中有 416 條含可核算等式，共 1,189 式，其中 1 式算錯。`1638 ÷ 42 = 390` 是可核對的錯誤範例。複合算式、運算選擇、選錯輸入數量、單位與自然語言推理都超出這個掃描器的覆蓋範圍。以是否有假等式判定整題正誤會漏掉大量錯答，也會誤判一道正解。[兩批覆蓋數、錯式及原文位置](results/writer-kv23/rollout-equations.json)

### 在 W8 第一行明確算式前後接手

沿用上述 67 個只有原生答對的案例與 59 個只有 W8 答對的案例。從 W8 的原始輸出找第一個含明確數值運算的整行；文字敘述中單純提及分數不算。126 題全有可定位的行，125 行含等號。切點取原始 token 邊界，算式行的中位長度為 22 個 token，最短 10、最長 94。對每個切點逐 token 重播同樣的 W8 歷史，之後讓原生模型自由生成。沿用 W8 快取與用原生 Writer 從頭重建相同文字的快取是兩個獨立對照。這批樣本按舊答案正誤篩選，分組報告救回率與保留率。[逐題算式、切點及預設比較](results/writer-kv23/reasoning-handoff-design.json)

另對每題只撥出等同該行長度的原生 Writer 步數。依序比較配置在該行之前、之內或之後，其他生成由 W8 負責，所有切換沿用即時快取。窗口取自原始 W8 軌跡；首次切換後會自由生成，實際產生的文字可與原始算式不同。另將窗口內的輸出 token 和記憶寫入來源交叉，用兩個已生成對角組和兩個強制相同 token 的對照組，觀察歷史記憶在後續 W8 自由生成時對答案的影響。四組沿用相同提示、硬體、2,048-token 總預算和完整 24 層。[相同原生步數的放置比較](results/writer-kv23/reasoning-pulse-design.json) · [交叉干預協定](results/writer-kv23/reasoning-memory-design.json)

另外抽取 256 道 GSM8K train 開發題，用題幹去重，排除本研究 Qwen 訓練資料、已用開發題及與官方 test 同文的題目。線上規則在模型第一次輸出等號後，使用原生 Writer 22 步再切回 W8；固定時間對照在輸出第 80 個 token 後使用相同步數。窗口長和固定時間均取自上述 126 條舊軌跡的中位數。各題四組同硬體，主要比較為等號觸發對全程 W8 的逐題最終答案得失。這批生成全程只利用已產生的 token。[新題、種子與固定規則](results/writer-kv23/online-pulse-design.json)

| 交給原生模型後一路生成至結束 | 救回原生獨有正解／67 | 保住 W8 獨有正解／59 |
|---|---:|---:|
| 算式前接手，沿用 W8 快取 | 35 | 41 |
| 算式後接手，沿用 W8 快取 | 26 | 44 |
| 算式前接手，原生重建相同前綴 | 37 | 44 |
| 算式後接手，原生重建相同前綴 | 34 | 43 |

126 個全程 W8 對照的完整生成 token 雜湊、EOS 和步數均重現原始結果。沿用快取時，提早接手在救回組為 12 得、3 失，差 +13.43 個百分點，配對 95% bootstrap 區間 [+2.99, +23.88]；在保留組為 4 得、7 失，差 −5.08 個百分點 [−15.25, +5.08]。固定算式後的文字並保持相同後續原生運算，將前綴快取改為原生重建，救回組為 10 得、2 失，保留組為 3 得、4 失。這個重建對照也改變了題幹與算式前所有記憶的寫入來源。[630 條自由作答的逐題結果](results/writer-kv23/reasoning-handoff-scores.json)

在 4090、MI250 和 R9700 上，另以相同的固定 token 序列，將實際生成程式的切換路徑與每步單獨設定 Writer 的參照逐項比較。11 種路徑各檢查 11 次模型調用，每一步的 logits 和完整快取均逐值一致。[4090](results/writer-kv23/reasoning-switch-audit-local.json) · [MI250](results/writer-kv23/reasoning-switch-audit-diamond.json) · [R9700](results/writer-kv23/reasoning-switch-audit-x570.json)

| 只在指定窗口使用原生 Writer，隨後回到 W8 | 救回／67 | 保住／59 |
|---|---:|---:|
| 算式行前的等長窗口 | 13 | 50 |
| 算式行內 | 14 | 51 |
| 算式行後的等長窗口 | 14 | 48 |

378 條短窗口生成均用滿各題預設的原生步數，切換前的 W8 首選 token 全部吻合原始軌跡。算式行內相對兩側平均的配對正確率差，在救回組為 +0.75 個百分點，95% bootstrap 區間 [−9.70, +11.19]；在保留組為 +3.39 個百分點 [−6.78, +13.56]。[短窗口逐題最終答案與等長比較](results/writer-kv23/reasoning-pulse-scores.json)

| 算式窗口中沿用哪一條文字與哪一套記憶寫入 | 救回／67 | 保住／59 |
|---|---:|---:|
| W8 文字、W8 寫入 | 0 | 59 |
| W8 文字、原生寫入 | 7 | 52 |
| 原生窗口文字、W8 寫入 | 10 | 54 |
| 原生窗口文字、原生寫入 | 14 | 51 |

四組在窗口結束後都交給 W8 自由生成。把原生文字固定後再改用原生寫入，救回組為 5 得、1 失，保留組為 0 得、3 失。自然執行原生窗口也有 73 題逐 token 產生和 W8 完全相同的文字（救回組 40，保留組 33）；在這些題上，快取差異在窗口結束後救回 4 題、丟失 2 題。同一題、同一段原生窗口之後繼續使用原生至結束，相對恢復 W8，在救回組為 22 得、1 失，在保留組為 1 得、11 失。[逐題答案、相同文字對照與交互作用](results/writer-kv23/reasoning-memory-scores.json)

例如 GSM8K train 第 1986 題要求從 240 元的四分之三扣除原數的五分之一。保持 W8 寫出的第一個算式 `240 × 3/4`，原生窗口寫入使後續 W8 的答案從 402 變為正解 132。第 1140 題的方向相反：保留 W8 的第一個算式 `40 × 0.70 = 28`，只改窗口中的記憶寫入就使最終答案從正解 8 變為 20。兩例分別取記憶介入救回組與失分組中題幹最短的一題。[兩例的窗口與生成答案](results/writer-kv23/reasoning-memory-scores.json)

### 256 道新開發題上的線上 Writer 切換

| 配置 | 數學答對／256 | 相對 W8 得／失 | 觸及 2,048-token 上限 |
|---|---:|---:|---:|
| 原生 W0 | 210 | 19／19 | 5 |
| W8 | 210 | — | 8 |
| 遇到第一個等號，換原生 22 步 | 205 | 5／10 | 8 |
| 第 80 個 token 後，換原生 22 步 | 205 | 5／10 | 3 |

等號規則相對 W8 差 −1.95 個百分點，逐題配對 bootstrap 95% 區間 [−5.08, +0.78]。兩種切換規則互比為 8 得、8 失。在原生與 W8 都答對的 191 題中，兩種規則各保住 184 題；兩者都錯的 27 題中各救回 2 題。在 19 道原生獨有正解中各救回 3 題，在 19 道 W8 獨有正解中各保住 16 題。兩組淨少的 5 題來自兩個基線同對、同錯的題目。

兩種規則全部 256 題都觸發。實際首個等號位置的中位數為 80，依題介於第 40 與第 948 個輸出 token。等號組有 255 題用滿 22 個原生步驟，固定位置組 256 題均用滿；兩組的原生步數分別占全部生成步數的 5.43% 及 5.66%。這些數字描述 Writer 配置的使用量，各步都執行 24 層。可從完整 W8 輸出逐 token 還原的 249 題均獨立核對了兩種規則的觸發位置。[逐題數字、得失、截斷及觸發核驗](results/writer-kv23/online-pulse-scores.json)

### 相同算式文字下，分開替換 GDN 與 Attention 記憶

在首行算式之前複製 W8 的完整快取，讓兩份快取讀取完全相同的 W8 token，一份由 W8 寫入，另一份由原生寫入。在算式結束時，只移入指定類型的張量，之後統一以 W8 自由作答。126 題中，兩份快取在這個邊界上的差異均恰好出現在六個張量：第 21、22 層各自的卷積與遞迴狀態，以及第 23 層的 K 和 V。三款 GPU 各抽一題做全移入／全保留的額外實作對照，六條生成的完整文字、token 雜湊、長度與 EOS 均重現既有端點。[干預與端點對照](results/writer-kv23/window-banks-design.json)

| 窗口結束時移入的原生記憶 | 救回／67 | 保住／59 |
|---|---:|---:|
| W8 原狀 | 0 | 59 |
| 只移入第 23 層 Attention KV | 6 | 52 |
| 只移入第 21、22 層 GDN 狀態 | 8 | 55 |
| 兩類記憶一併移入 | 7 | 52 |

兩類一起移入救回的 7 題中，有 3 題只有單移 KV 能重現，2 題只有單移 GDN 能重現，2 題任一種都可救回。兩類一起移入所丟的 7 題中，有 3 題只由單移 KV 重現、1 題只由單移 GDN 重現、2 題任一種都會丟，另有 1 題僅在兩類一起移入時丟掉。單移 KV 對單移 GDN 的逐題比較，在救回組為 3 得、5 失，在保留組為 2 得、5 失。這是固定相同文字與特定時間窗的分庫診斷，兩個 GDN 層在這次實驗中合併干預。[分庫逐題答案、重疊與獨有題號](results/writer-kv23/window-banks-scores.json)

### 在同一條算式後，分開移入第 21、22、23 層記憶

保留相同的 W8 算式 token、切換位置、硬體、24 層續寫及作答上限，補齊三個記憶庫的八種組合。第 21、22 層各移入該層的卷積與遞迴狀態，第 23 層移入 K 和 V。四個新增組合共生成 504 條續寫，其餘四組沿用既有紀錄。兩欄分別以原生模型答對而 W8 答錯、以及 W8 答對而原生模型答錯的既有題目組成。[實驗設計](results/writer-kv23/window-layers-design.json)

| 算式結束時移入的原生記憶 | 救回／67 | 保住／59 |
|---|---:|---:|
| W8 原狀 | 0 | 59 |
| GDN21 | 4 | 53 |
| GDN22 | 4 | 52 |
| GDN21、GDN22 | 8 | 55 |
| KV23 | 6 | 52 |
| GDN21、KV23 | 7 | 50 |
| GDN22、KV23 | 3 | 56 |
| 三庫 | 7 | 52 |

單移 GDN21 對單移 GDN22 的配對比較，在救回組為 3 得、3 失，在保留組為 3 得、2 失。兩層一起移入所救回的 8 題中，有 4 題（78、5157、3874、6660）在任一層單移時仍然錯。例如第 5157 題從 5 元變成正解 2 元，再移入 KV23 又回到 5 元。保留組的 GDN22 × KV23 差中之差，在 GDN21 維持 W8 時為 +11/59，在 GDN21 也被移入時為 0/59。對 14 項分組 factorial 對比使用 Bonferroni 校正的逐題 bootstrap，三庫交互作用為 −18.64 個百分點，區間 [−40.68, −1.69]。這些數字描述已篩選的分歧題及特定算式窗口；一般題上的校正效果另行評估。[八組逐題數字、配對與交互作用](results/writer-kv23/window-layers-scores.json)

### 由入口 20 近似晚層 Writer，將校正折回原投影

固定 W8 的來源 16、17、18、19、20，執行完整 24 層。對第 21、22、23 層分別收集實際 W8 入口 20 經該 Writer 正規化後的矩陣 $X_j$，以及原生模型讀取相同 token 序列時該層的正規化輸入 $Y_j$。以權重矩陣 $D$ 作加權 ridge，向恆等映射收縮。資料依原 E8 的 768 段順序累積，校正強度預先固定。[訓練與評估設計](results/writer-kv23/ridge-design.json)

$$
G_j=X_j^\top D X_j,\qquad
A_j=(G_j+\lambda_j I)^{-1}X_j^\top D(Y_j-X_j),\qquad
\lambda_j=0.01\,\mathrm{tr}(G_j)/2048 .
$$

部署時把 $W_j(I+A_j)^\top$ 寫回原本的 BF16 投影。GDN 只改 K、V 與 a、b 的投影列，Attention 只改 K、V，兩者都沿用原有 Query 與 Reader。三個離線映射共 12,582,912 個係數，折入現有投影的 19,005,440 個權重元素。比較六組部署方式，分別以人工解答或 W8 自由生成軌跡擬合，再各自只用 GDN21＋22、只用 KV23，或三庫合用。[擬合與折回實作](writer_folded_ridge.py)

兩組皆使用原訓練的 384 道 GSM8K 題與 384 段 C4。人工解答共有 108,100 個訓練位置。W8 在同一批提示生成 128,989 個 token，有 9 條觸及 2,048-token 上限，全部納入。自生成組實際處理 205,348 個訓練位置。提示和 C4 的每個位置權重均為 1，每題自生成解題段的權重總和等於同題人工解題段，兩組有效權重總和同為 108,100。兩組擬合時原生教師都跟隨當前所選序列。數學評估重用 256 題開發集的 W8 與原生生成紀錄，每個新增組別都用同款 GPU 從題目自由生成至 EOS 或 2,048 token。263 題確認集繼續封存。

| 校正資料 | 折回的 Writer | 對原生文字 Top-1 一致率 | GSM8K 答對／256 | 相對 W8 新增／丟失 | 觸及上限 |
|---|---|---:|---:|---:|---:|
| W8 基線 | 原投影 | 82.78% | 210 | — | 8 |
| 人工解答 | GDN21、22 | 84.88% | 204 | 13／19 | 5 |
| W8 軌跡 | GDN21、22 | 84.99% | 210 | 16／16 | 10 |
| 人工解答 | KV23 | 92.07% | 208 | 15／17 | 7 |
| W8 軌跡 | KV23 | 92.04% | 208 | 17／19 | 6 |
| 人工解答 | 三庫 | 93.24% | 208 | 20／22 | 7 |
| W8 軌跡 | 三庫 | 93.48% | 207 | 20／23 | 3 |

文字測了 96 段 WikiText 的 12,288 個固定預測位置，本次 W8 每段的命中數都與原始紀錄相符。三庫合用相對 W8 的數學正確率差，在人工解答組為 −0.78 個百分點，自生成組為 −1.17。對預設三項主要比較一起校正的配對 bootstrap 95% 區間分別為 [−7.03, +5.08] 及 [−7.42, +5.08]。自生成三庫對人工三庫為 10 得、11 失。兩組擬合在單張共享中的 RTX 4090 分別耗時 201 秒與 223 秒，不含收集軌跡。[文字逐段結果](results/writer-kv23/folded-ridge/text.json) · [數學逐題答案與區間](results/writer-kv23/folded-ridge-scores.json)

自生成三庫在 19 道原生獨有正解中救回 17 題，在 19 道 W8 獨有正解中只保住 5 題。在 191 道兩者原本都答對的題目中保住 182 題，在兩者都錯的 27 題中新增 3 題。這解釋了為何它的最終數字與原生模型相符的題數由 204 增至 224，實際總分卻從 210 降到 207。解析不到明確數值的答案不計入數字一致。[逐題分組](results/writer-kv23/folded-ridge-scores.json)

人工與自生成的三庫 checkpoint 均在 RTX 4090、MI250、R9700 上走過 20、24、21、22、24 層的固定 token 序列。各步 48 個快取張量均與該 checkpoint 的完整路徑精確相等，兩次恢復 24 層的 logits 也精確相等。在長度 41 的單 token decode，兩組與 W8 的計數均為 3,762,552,832 個矩陣 FLOPs 和 10,825,728 bytes 快取。這次只核對相同的執行成本，未測延遲增益。[人工解答校正核驗](results/writer-kv23/folded-ridge/human-audit-local.json) · [自生成校正核驗](results/writer-kv23/folded-ridge/rollout-audit-local.json)

另外以最終數字清點原訓練的 384 題。W8 答對 322 題。原生 W0 在同款 GPU、同一提示、同樣 2,048-token 上限下，重做餘下 62 題，其中 21 題有可核對的正解，41 題兩者都錯。已整理下輪逐題訓練資料清單，包含 322 條 W8 正解軌跡、21 條已驗證最終答案的原生糾錯軌跡，以及 41 份原有人工參考解答，保留生成 token 的雜湊及 EOS。六個實驗組的權重在此次清點前都已固定。[W8 訓練題作答](results/writer-kv23/ridge-calibration-answers.json) · [原生糾錯題](results/writer-kv23/ridge-teacher-miss-answers.json) · [逐題軌跡清單](results/writer-kv23/ridge-task-trajectories.json)

### 依訓練題的最終答案選擇 Writer 蒸餾教師

三組從相同的 W8 原始權重開始，更新第 21、22 層 GDN 的 K/V 與 a、b，以及第 23 層 Attention 的 K/V，共 19,005,440 個權重元素。三組使用同一批 384 道數學題、384 段 C4，同一份 token 序列、目標位置、順序及學習率排程。數學序列依上輪清單，包含 322 份 W8 正解、21 份原生糾錯、41 份人工解答。每段均勻選 48 個預測位置，數學限定在解答內，包含首尾實際 token，截斷的生成保留原狀。每組共執行 768 次更新，走過 184,551 個輸入位置，36,864 個位置使用全詞表 KL，其中 18,432 個數學位置另加相同的逐 token 交叉熵。[凍結的實驗設計](results/writer-kv23/task-policy/design.json)

| 訓練策略 | 數學上的軟目標 | C4 上的軟目標 |
|---|---|---|
| 統一原生教師（uniform） | 全部使用凍結的原生 W0 | W0 |
| 依答題結果選教師（conditional） | W8 曾答對的 322 題用凍結 W8，餘下 62 題用 W0 | W0 |
| 打亂分配（shuffled） | 依序列長度排序，每 48 題內打亂相同數量的教師標記，共 322 題用 W8、62 題用 W0 | W0 |

每個模型在部署時都直接以固定的 Writer 權重走完整 24 層。打亂分配共改變 54 題的教師，27 題從 W8 換成 W0，另 27 題方向相反。兩個主要配對比較為依答題結果選教師對統一原生教師、以及對打亂分配。主要評估預先抽取 512 道新 GSM8K train 題，排除相關訓練、舊開發集與官方 test 的題目文字，固定逐題 GPU 型號和 2,048-token 上限。另在原 256 道開發題複測，兩個樣本分開報告。263 題封存集繼續保留。[訓練程式](writer_task_train.py) · [評分與配對定義](writer_task_scores.py)

三組各用一張 RTX 4090 完成訓練。統一原生、依題選教師、打亂三組的計時分別為 275.7、268.4、269.8 秒。96 段 WikiText 的 12,288 個位置上，對原生教師的 Top-1 一致率依序為 91.63%、91.55%、91.24%，原 W8 為 82.78%。在同卡固定 token 序列上，三個 checkpoint 依 20、24、21、22、24 層順序切換時，每步 48 個快取張量都與自己的全深度參照相同。兩次回到 24 層的 logits 均精確重現。三組與 W8 的全深度單步均執行 22 次後部 Writer 投影，記錄 3,762,552,832 個矩陣 FLOPs，長度 41 時快取佔 10,825,728 bytes。[統一教師](results/writer-kv23/task-policy/uniform-text.json) · [依題選教師](results/writer-kv23/task-policy/conditional-text.json) · [打亂教師](results/writer-kv23/task-policy/shuffled-text.json)

在 54 道教師分配不同的訓練題上，重播三組實際使用的 2,592 個位置。兩名凍結教師有 80 個位置給出不同的 Top-1 token，兩個分布的平均全變差距離為 0.0362。這個距離是逐位置 KL 對學生 logits 的梯度差之 L1 範數的一半，兩組共有的硬目標項在做差時抵消。依題選教師的模型對該組指定教師的平均 KL 為 0.0400，打亂組對同一目標為 0.0492。改用打亂的教師目標時，打亂組為 0.0473，依題選教師組為 0.0566。模型在這批訓練位置確實朝各自的監督分布移動。21 條原生糾錯軌跡的 1,008 個取樣位置中，兩個教師的 Top-1 只有 28 次不同。[逐題教師分歧與兩種目標的擬合](results/writer-kv23/task-policy/training-signal.json)

另外補齊 W8 答對的 322 道訓練題之原生自由生成。這 384 題中，兩模型同對 303 題、同錯 41 題、只有原生答對 21 題、只有 W8 答對 19 題。兩者都答對的 303 題中，只有 2 題輸出的 token 序列完全相同。對照兩模型在相同前綴後第一次選不同 token 的位置，21 道原生獨有正解的中位共同前綴長度為 24 個輸出 token，19 道 W8 獨有正解為 15 個。現有每題 48 個解答訓練位置分別命中 3/21 與 1/19 題的第一次分岔。這項計數只描述實際訓練覆蓋度，分岔對最終答案的效果另外以強制 token 實驗量測。[兩模型的最終數字、完整軌跡雜湊與分岔位置](results/writer-kv23/task-policy/training-divergence.json)

| 模型 | 新 512 題答對 | 新 512 題較 W8 新增／丟失 | 舊 256 題答對 | 舊 256 題較 W8 新增／丟失 |
|---|---:|---:|---:|---:|
| 原生 W0 | 420 | 54／29 | 210 | 19／19 |
| 原始 W8 | 395 | — | 210 | — |
| 統一原生教師 | 408 | 48／35 | 211 | 19／18 |
| 依訓練題結果選教師 | 403 | 44／36 | 205 | 14／19 |
| 同數量打亂分配 | 403 | 41／33 | 206 | 17／21 |

新 512 題上，依題選教師對統一原生為 23 得、28 失，差 −0.98 個百分點；對打亂分配為 19 得、19 失，差 0。兩項主要比較同時校正的配對 bootstrap 95% 區間依序為 [−4.10, +2.15] 及 [−2.73, +2.73]。統一原生教師相對 W8 的點估計為 +2.54 個百分點，單項配對 95% 區間 [−0.98, +6.05]。在新題 54 道原生獨有正解中，統一原生救回 38 題，依題選教師救回 31 題；在 29 道 W8 獨有正解中，分別保住 19 與 17 題。依題選教師在兩基線都錯的 63 題中答對 13 題，統一教師答對 10 題。舊題的主要比較分別為 11 得、17 失，以及 9 得、10 失。以上將無法判出明確最終數字的回答計錯，新題五組分別有 10、12、12、10、9 筆，與表列順序一致。[新題逐題結果](results/writer-kv23/task-policy/fresh-scores.json) · [舊題逐題結果](results/writer-kv23/task-policy/previous-scores.json)

40 道兩模型一對一錯的訓練題另做逐 token 介入。在原 GPU 型號上，以 W8 獨立核對分岔前每一個首選 token，以及分岔時 W8 原本的首選。在分岔處強制採用 1 個或 8 個原生模型 token，之後讓 W8 依自己的快取自由作答。只改 1 個 token 在 21 道原生獨有正解中救回 11 題，在 19 道 W8 獨有正解中只保住 7 題。強制 8 個 token 分別為 11／21 與 8／19。兩種介入在救回組有 13 題、保留組有 14 題得到完全相同的輸出 token 雜湊。這些是對已知分歧訓練題的干預數字。[80 條分岔續寫與逐題配對](results/writer-kv23/task-policy/fork-scores.json)

再以實際 prompt 與共享前綴的逐 token 快取，在原 GPU 型號對 40 題重播五個模型。原生 W0 與 W8 的首選均精確重現歸檔。固定共同前綴時，在 19 道 W8 獨有正解上，統一、依題與打亂三組仍把 W8 那個 token 排在全詞表第一的題數為 9、8、10。在 21 道原生獨有正解上，三組把原生 token 排第一的題數為 9、8、8。若還要求模型自己一路生成到該前綴，兩組題數分別降為 5、4、6 與 6、5、5。已整理 40 筆共同上下文、兩個實際候選 token、哪一條完整軌跡答對，以及單 token 干預有無改變 W8 最終正誤；其中 23 筆觀察到正誤改變。[五模型分岔 logits 與前綴核驗](results/writer-kv23/task-policy/fork-margin-scores.json) · [可重播的分岔訓練對](results/writer-kv23/task-policy/fork-pair-targets.json)

### Qwen3.5-2B 在首次分岔位置監督 Writer

沿用 W8 的來源入口 16、17、18、19、20 與完整 24 層。三組從同一份已蒸餾的 uniform checkpoint 出發，僅更新第 21、22 層 GDN Writer 的 K/V、a、b 及第 23 層 Attention 的 K/V，共 19,005,440 個參數。訓練使用原有 40 道原生 W0 與 W8 一對一錯的題目。每題選擇原本最終數值正確的生成軌跡，分別在下列三個位置之一監督下一個 token，使用相同的全詞表交叉熵。

| 監督位置 | 暖啟動模型對目標 token 的平均 NLL | 與分岔位置的距離中位數 |
| --- | ---: | ---: |
| W0 與 W8 首次產生不同 token 的位置 | 0.989 | 0 |
| 同一答案內均勻抽取一個其他位置 | 0.134 | 151.5 |
| 分岔前後 32 token 內，挑選目標 NLL 最接近的其他位置 | 0.944 | 9.5 |

三組共用資料順序、完整輸入、學習率與 480 次更新。每組有 157,997 個輸入 token、160 次單一 token 的答案監督，以及 15,360 個對暖啟動模型做 KL 蒸餾的位置。40 個不同的定點標籤各用四次。每個 epoch 另加入 40 段其他數學答案與 40 段 C4 文字作為 KL 訓練。主要評估是預先抽定的 384 道新 GSM8K 開發題，兩個事先指定的配對差異共用 95% 涵蓋目標。前輪用過的 512 題另列。每題的六個模型配置使用同型硬體、greedy 解碼和 2,048 token 上限。另在原訓練題及新題中 W0/W8 一對一錯的子集重播分岔，區分固定前綴首選、自由生成能否抵達該處，以及最終數值正誤。[鎖定的設計](results/writer-kv23/fork-position/design.json) · [逐題監督位置與訓練順序](results/writer-kv23/fork-position/train-plan.json)

| 模型或續訓位置 | 新開發題答對／384 | 前輪開發題答對／512 |
| --- | ---: | ---: |
| 原生 Qwen W0 | 297 | 420 |
| W8 初始權重 | 282 | 395 |
| W8 統一教師蒸餾，這次續訓的起點 | 282 | 408 |
| 首次分岔 | 280 | 405 |
| 同一答案的隨機位置 | 289 | 409 |
| 鄰近且難度匹配的位置 | 276 | 396 |

在 384 道新題上，分岔組對隨機位置組有 20 題獨對、29 題獨錯，差 −2.34 個百分點，兩項主要對照的同時 95% 區間為 [−6.51, +1.56]。對難度匹配組為 27 題獨對、23 題獨錯，差 +1.04 個百分點，區間 [−3.13, +5.21]。相對續訓起點，分岔組新增答對 27 題，丟掉 29 題。就原生與續訓起點都答對的 260 題看，分岔組丟掉 17 題，隨機位置組丟掉 5 題。新題的六個配置各有 3–8 筆未能提取單一最終數值，保留在分母並計錯。前輪 512 題的三個基線逐題核對與歷史存檔完全一致，兩批分開解讀。[384 題逐題比較](results/writer-kv23/fork-position/new-scores.json) · [512 題逐題比較](results/writer-kv23/fork-position/prior-scores.json)

| 位置重播與自由作答 | 訓練 40 題，續訓前 → 分岔組 | 新題中正誤相反的 63 題，續訓前 → 分岔組 |
| --- | ---: | ---: |
| 固定原前綴後，首選原本答對軌跡的 token | 18 → 40 | 30 → 28 |
| 自己生成到原前綴，並選中該 token | 11 → 23 | 20 → 18 |
| 自由作答，最終數值正確 | 25 → 28 | 36 → 34 |

原生與 W8 的新題分歧包含 39 題原生獨對和 24 題 W8 獨對，63 題都有可重播的非終止分岔。兩組題首次分岔的前綴長度中位數均為 16 token。訓練集有 33/40 對、新題有 53/63 對候選 token 在去空白後兩者都只含英文字母。將原前綴及其中一個候選 token 固定，再讓同一個續訓起點模型算到結束，訓練集中只有原正解分支答對 10 題、只有原錯解分支答對 8 題；新題為 13 題與 5 題。另外 45/63 道新題的兩個續寫同對或同錯。這些數字描述指定模型的 greedy 續寫。[逐題重播](results/writer-kv23/fork-position/mechanism.json) · [同一模型的兩條續寫](results/writer-kv23/fork-position/counterfactual-scores.json) · [完整核驗](results/writer-kv23/fork-position/report.json)

隨後補完同一個續訓起點在全部 384 道原始訓練題的自由作答，共答對 329 題。它與原生 Qwen 的正誤分歧有 31 題，與舊名單重疊 14 題，其中 4 題的前綴和兩個候選 token 完全相同。在實際部署起點自己的 31 個分岔逐題重播，僅強制一個原生 token、後續完全由該起點續寫，救回了 13 道原生獨對題中的 8 道，並使 18 道起點獨對題中的 7 道失分。已存下這 15 個在相同模型上能改變最終正誤的訓練前綴及正反 token，其中只有 2 個與舊名單的原始分岔完全相同。這一對照說明，訓練訊號可以在續訓起點本身直接取得，也量出了僅使用首次分岔可得到的訊號密度。263 題確認集維持封存。[實際起點的正誤分歧](results/writer-kv23/fork-position/warm-training-errors.json) · [31 次單 token 介入與 15 個已驗證訓練對](results/writer-kv23/fork-position/warm-intervention-scores.json)

### Qwen3.5-2B 依最終數值正誤挑選 Writer 訓練位置

從 W8 統一教師蒸餾後的 checkpoint 繼續，維持 24 層執行，在第 21、22、23 層更新 19,005,440 個 Writer 參數。從未用過的 GSM8K 訓練題抽出 1,024 題採集標籤，另抽 384 題作為新開發集，上一輪的 384 題作為回測。每題先讓原生模型與續訓起點各自答完；當一對一錯時，在學生自己的第一個分歧處強制使用一個原生 token，後續交由同一個學生自由作答。「修復」標籤來自原生獨對題，「保護」標籤來自學生獨對題。兩組均合併上輪 31 道分歧訓練題，排除任一候選為停止 token 的位置。

- **介入驗證組**只監督強制置換一個 token 能改變最終數值正誤的位置。
- **軌跡對照組**只根據哪一條自然生成的軌跡答對來決定目標 token。在新舊資料及修復、保護四個分組中，各自隨機抽取與驗證組一樣多的題，允許兩組抽中同一題。

兩組都以相同順序讀取全部分歧前綴，以及相同的數學和 C4 複習樣本，使用相同的暖啟動模型 KL 目標。每個 epoch 只有被選中的位置有額外的下一 token 交叉熵，權重 0.25。以固定的第 4 個 epoch 作最終比較。主要對照為驗證組對續訓起點、驗證組對軌跡對照組，按題配對計算最終數值，兩項合計控制 95% 區間涵蓋目標。[鎖定設計](results/writer-kv23/action-supervision/design.json)

另外在採集標籤的 1,024 題上，沿著學生實際產生的 token 逐步更新原生模型的快取，尋找首次分歧之後的數字或運算符分歧。為每個這類位置尋找時間上最近、兩個候選都只含英文字母的分歧作為對照。逐一改動一個 token，量出額外能改變正誤的題數。這項探索的標籤獨立保存，兩個主要訓練組都只用首次分岔。[後段位置規則](results/writer-kv23/action-supervision/later/design.json)

| 單 token 介入 | 採集標籤的 1,024 題 | 另外的 384 道新開發題 |
| --- | ---: | ---: |
| 原生獨對／學生獨對 | 99／68 | 40／24 |
| 首次分歧，能救回／會破壞 | 52／35 | 15／9 |
| 分別試首次、後段數字或運算符、最近英文詞，至少一處能救回／會破壞 | 67／39 | 25／12 |
| 同題可配對比較後段數字與詞彙的位置 | 123 題 | 49 題 |
| 改數字或運算符後正誤翻轉／改英文詞後正誤翻轉 | 40／28 | 18／5 |
| 只有數字位置能翻轉／只有詞彙位置能翻轉 | 22／10 | 14／1 |

採集組的 167 道與新開發組的 64 道分歧題全部完成首次介入。加入先前 15 對後，主要訓練每組各用 102 個標籤、兩組重疊 55 題。後段規則先在採集組鎖定，再原樣套在獨立的新開發組。每個位置用同一學生的原始前綴，單獨置換一個 token 後自由算完。「至少一處」表示逐題查看不同介入的結果後可達到的涵蓋數。新開發組有 49 道題同時找到兩類位置，數字或運算符的翻轉率比英文詞高 26.5 個百分點，逐題 bootstrap 95% 區間 [+12.2, +40.8]。在 31 道原生獨對的配對題中，改數字／運算符與改詞分別救回 12、4 題；在 18 道學生獨對題中，分別破壞 6、1 題。兩個候選位置在新開發組的距離中位數為 26 token，兩類位置也可能承擔不同的推理功能。採集組共存下 72 個額外的後段訓練位置。兩組主要模型都沒有使用這些位置，新開發組的資料僅供診斷。[首次介入與實際訓練名單](results/writer-kv23/action-supervision/train-plan.json) · [採集組後段介入](results/writer-kv23/action-supervision/later/scores.json) · [新開發組後段複核](results/writer-kv23/action-supervision/dev-later/scores.json)

另做一個事後檢查，限於學生原本自然結束、兩個介入點之後都仍有至少 32 個輸出 token 的題目，排除直接替換答案最後幾個數字的情形。新開發組有 36 題符合條件，數字或運算符使 13 題正誤翻轉，詞彙使 3 題翻轉，分別獨有 11 與 1 題。採集組 88 題的對應結果為 31 與 24，分別獨有 16 與 9 題。兩處介入均在同一條原始學生軌跡上單獨進行。

| 完整 24 層自由生成 | 新開發集答對／384 | 舊開發集複測答對／384 |
| --- | ---: | ---: |
| 原生 W0 | 312 | 297 |
| W8 續訓起點 | 296 | 282 |
| 等量軌跡標籤對照 | 301 | 281 |
| 用單 token 介入驗證過的標籤訓練 | 304 | 285 |

新開發集上，介入驗證組比起點 19 得、11 失，差 +2.08 個百分點，兩項主要對照校正後的逐題配對 95% 區間為 [−1.04, +5.21]。對等量軌跡標籤為 19 得、16 失，差 +0.78 個百分點，區間 [−2.60, +4.17]。舊開發集上兩項比較依序為 24 得、21 失及 24 得、20 失。同時有兩個明確數字且雙方都自然結束的配對中，新題相對起點仍有 17 得、9 失，舊題為 22 得、15 失。兩個開發集使用同一訓練種子。263 題確認集持續封存。[新題逐題作答](results/writer-kv23/action-supervision/dev-scores.json) · [舊題獨立列計](results/writer-kv23/action-supervision/prior-scores.json)

逐 token 重播可把三個讀數分開，依序為「給定原始前綴時標籤 token 排第一」、「自由生成時自然走到該前綴並選它」和「整題答對」。在 102 個已驗證訓練位置上，驗證組的三個計數為 101、80、79，等量對照為 70、56、66。在 24 個同樣經介入驗證的新題位置上，驗證組為 10、7、13，等量對照為 7、5、15。兩模型能用不同軌跡答對同一題。兩組共用 55 個標籤；各組獨有的 47 題中，給定前綴後兩組分別各學會自己標記的 46 個 token，這兩批題各自答對 34 題及 20 題。兩批題的組成不同，這項比較僅描述局部擬合與最終答案的落差。[訓練與新題的分岔重播](results/writer-kv23/action-supervision/probe-scores.json)

按題對齊已保存的自由生成後，72 個後段訓練位置中，介入驗證組能自然走回原前綴的數字或運算符位置為 6／44，詞彙位置為 1／28；這 7 處有 3 處自行選了原標籤。這裡比對的是完整前綴 token 完全相同；同一數學步驟也可能出現在其他措辭中。後續若要在這份 checkpoint 上介入，可先沿它目前實際走出的數學軌跡重新採點，並分開計算救回與丟失的題數。

每組更新 19,005,440 個既有 Writer 參數，在 1 張 RTX 4090 上分別花費 849 秒（驗證組）與 837 秒（對照組）。兩組各 2,376 步、473,935 個輸入 token、76,032 個 KL 位置及 408 個額外硬標籤位置。同卡在 20、24、21、22、24 層之間切換時，每步核對 48 個快取張量，兩次恢復 24 層均逐值重現自己全深度的 logits，單步計數成本與 W8 相同。兩組文字 Top-1 對原生模型為 91.37% 與 91.50%。本輪逐題主證據為數學自由作答，未測推理加速。[訓練、快取、得失題與後段位置重播核驗](results/writer-kv23/action-supervision/report.json)

### 更新後的 Qwen Writer 在自己的數學軌跡上何時需要介入

固定上一輪經介入驗證標籤訓練的 W8 checkpoint，保留完整 24 層。另抽取兩組各 384 道先前未用的 GSM8K train 題，第一組用於選擇採用教師 token 的門檻，第二組用於檢驗。上一輪 384 道開發題另行複測。三組的每一題都納入。原樣作答、數字或運算符介入、附近詞彙介入共用同款 GPU、greedy decode 與 2,048-token 上限。沿學生實際輸出逐步更新原生教師快取；對每個選定位置核對整段學生前綴、原本的首選及恰好一個 token 被更換。沒有合資格位置時直接採用該題原樣作答的結果。詞彙對照可往後搜尋最近的分岔，供離線機制比較。[鎖定題目與介入規則](results/writer-kv23/action-supervision/on-policy/design.json)

在數字位置，兩個候選分別是教師首選 $t$ 與學生首選 $s$。分別取兩邊在當前實際前綴的 logits，計算 $m=(z_T(t)-z_T(s))-(z_S(s)-z_S(t))$。只有 $m$ 達門檻時才改該 token。預先列出九個數值門檻，以及一律採用和一律沿用學生的兩個選項。按 384 道門檻選擇題的最終數學答對數選定一項，同分優先選介入較少者。這項診斷需要教師在當前前綴的預測。[軌跡與介入程式](writer_onpolicy.py) · [門檻選擇及配對評分](writer_onpolicy_score.py)

另做同一份 checkpoint 的四格權重拆解，直接以自由生成的最終答案計分。兩個因素為是否保留此次續訓的第 21–22 層 GDN Writer 更新，以及是否保留第 23 層 Attention K/V 更新。移除一組更新時逐元素裝回其續訓前權重。兩組分別涵蓋 16,908,288 與 2,097,152 個權重元素；模型參數總量、Writer 入口、Reader 與執行深度相同。四個條件在新 384 題及上一輪 384 題上按題配對，另報告答對率的兩因素交互對比與區間。[拆解定義與兩份權重指紋](results/writer-kv23/action-supervision/on-policy/banks/design.json) · [權重安裝及逐題評分](writer_onpolicy_banks.py)

| 答對／384 | 選門檻的題 | 鎖定後的新題 | 上一輪開發題 |
| --- | ---: | ---: | ---: |
| 原生 W0 | 305 | 308 | 312 |
| W8 續訓後，原樣作答 | 296 | 303 | 304 |
| 有數字或運算符分歧就採用教師 token | 305 | 302 | 308 |
| 在附近詞彙分歧採用教師 token | 300 | 301 | 307 |
| 依門檻採用數字或運算符位置 | 305 | 303 | 309 |

選出的門檻為 −2。選門檻時在 284 個數字位置介入 277 次，16 得、7 失；新題在 287 個位置介入 283 次，13 得、13 失，按題配對差 0.00 個百分點，95% 區間 [−2.60, +2.60]。上一輪開發題在 272 個位置介入 263 次，13 得、8 失，區間 [−1.04, +3.65] 個百分點。新題中，這條規則在 27 道原生獨對題救回 12 道，在 54 道兩方均錯題另救回 1 道，也在 22 道學生獨對題丟失 7 道，在 281 道兩方均對題丟失 6 道。新題有 366 道在介入前後均自然結束且可取到數字，這個子集內為 11 得、9 失。主要分析包含全部 384 題。[門檻與候選得分](results/writer-kv23/action-supervision/on-policy/gate.json) · [新題得失與正誤分組](results/writer-kv23/action-supervision/on-policy/fresh-scores.json) · [舊開發題](results/writer-kv23/action-supervision/on-policy/previous-scores.json)

只看在新題中同時有數字及詞彙分歧的 274 題，改數字使 27 題正誤翻轉，改詞使 20 題翻轉。限定於兩個基線原來一對一錯的 45 題，兩數為 19 與 9；其餘 229 題則為 8 與 11。這是正誤翻轉的頻率，實際淨答對數見上表。選門檻的 384 題產出 34 道題、41 個能改變最終正誤的訓練位置，其中數字／運算符位置 23 個、詞彙位置 18 個。22 個位置來自學生與原生模型原本同對或同錯的題。逐項記錄原始學生軌跡指紋、位置、應保留與應替換的 token；兩組開發題只用於評估。[可重播的採集題標籤](results/writer-kv23/action-supervision/on-policy/acquire-scores.json)

| W8 保留的本輪 Writer 更新 | 新 384 題 | 上一輪 384 題 |
| --- | ---: | ---: |
| 全部回填至續訓起點 | 298 | 296 |
| 只保留第 21–22 層 GDN | 308 | 295 |
| 只保留第 23 層 K/V | 299 | 294 |
| 兩組都保留 | 303 | 304 |

新題上，只保留 GDN 相對續訓起點 22 得、12 失，差 +2.60 個百分點，配對 95% 區間 [−0.26, +5.73]；上一輪則是 12 得、13 失。新題上 GDN 單組與原生 W0 同為 308 題，兩者各自獨對 24 題。兩因素交互對比在新題為 −1.56 個百分點，區間 [−5.21, +2.34]；在上一輪為 +2.86，區間 [−0.52, +6.51]。兩批排序不同，資料對單一 Writer 群組較優或穩定互補的支持均有限。這是拆解同一個合訓結果，兩個單組都繼承了聯合訓練時的權重。[新題四格逐題結果](results/writer-kv23/action-supervision/on-policy/banks/fresh-scores.json) · [上一輪四格逐題結果](results/writer-kv23/action-supervision/on-policy/banks/previous-scores.json)

本輪新增 5,095 條生成，包括兩組新題的 1,536 條基線作答、三個題集的 1,639 條單 token 介入續寫，以及四格權重拆解補做的 1,920 條作答。沿用可計算最終算式，另有 273 條需盲讀的回答完成逐筆證據驗證。4090、MI250、R9700 均以同一組 20、24、21、22、24 層切換核對各拆解權重的 48 個快取欄位及恢復自身全深度 logits。長度 41 的單步均有 22 次後段 Writer 投影、3,762,552,832 個矩陣 FLOPs、10,825,728 bytes 快取。[整體核驗](results/writer-kv23/action-supervision/on-policy/report.json)

只保留本輪 GDN 更新的組合另匯出為可直接用既有 Writer 載入器裝回 W8 的權重檔。第 23 層保留續訓前的 K/V。匯出檔用同一配置重載後，固定輸入的 prefill 末位置與三次 cached decode 的全詞表 logits 均逐值相等。[GDN 候選權重](results/writer-kv23/action-supervision/on-policy/banks/gdn-only.safetensors) · [載入核驗](results/writer-kv23/action-supervision/on-policy/banks/gdn-only-reload.json)

### 在同一份 Qwen W8 上訓練保留已經答對的解題選擇

採集組的 41 個已驗證位置分成 27 個修正位置與 14 個保護位置。修正位置上，把學生的首選換成教師 token 後，整題從錯變對；保護位置的同一個動作會讓整題從對變錯。再從其餘題目配出 14 個位置，條件為原作答及單 token 介入後均答對、相同 token 類別、相同機型、原生 W0 的最終正誤相同。配對最小化位置差除以 64 加上學生對兩候選的 logit 差距之差的絕對值。14 個配對位置的題目各不相同，均未出現在 41 個有效標籤所屬的題目中。兩組的位置差中位數為 5.5 個輸出 token。保護與配對位置數字／運算符、詞彙各 7 個。[凍結的訓練前綴與順序](results/writer-kv23/action-supervision/on-policy/protection/train-plan.json)

三組從同一份完整 24 層 W8 出發，都更新第 21、22 層 GDN 和第 23 層 Attention 的同一批 Writer 權重。所有模型依同一順序讀取全部 55 個位置及相同的數學、C4 複習序列，以續訓起點為 KL 教師。三組在 27 個修正位置都學習已驗證可救回答案的教師 token。保護組另監督 14 個需保留的學生 token，配對組則在 14 個介入後仍答對的位置監督學生 token。只學修正的參照組保有同樣的 KL 與讀入資料。四個 epoch 合計各 660 步、160,934 個輸入 token、21,120 個 KL 位置；保護、配對、只學修正三組分別使用 164、164、108 個交叉熵位置。每組一個固定排程，使用最後一步權重。[主要比較與 768 道新題](results/writer-kv23/action-supervision/on-policy/protection/design.json) · [訓練與自由生成](writer_protection.py)

主要比較為保護組對配對組，分別評估全體 768 題答對率及續訓起點原本答對題的保留率，以逐題配對區間同時涵蓋兩項估計。上一輪用過的 384 題另列。55 個訓練位置與舊開發集 47 個有效位置另按同機型逐 token 重播，同時核對給定前綴時的首選、自然生成是否到達前綴及整題正誤。[位置重播規格](results/writer-kv23/action-supervision/on-policy/protection/probe-design.json)

外部算術評估採用 Patel、Bhattamishra 與 Goyal 的 SVAMP。從作者發布的 1,000 題檢查算式與答案，有 1 題不相符，在組對前排除。對正文中的數字做遮罩、統一空白與大小寫後，找出正文模板相同、所問問題模板不同、最終數值答案也不同的原題。每個合資格模板用固定種子抽一對，共 198 對、396 題。模型接收原文及原數字，兩題的數字本身也可能不同。整對在同機型測六種模型，單題正確率的區間以整對為單位重抽，另計同對兩題均答對率。此數字適用於選出的成對子集。[原論文](https://aclanthology.org/2021.naacl-main.168/) · [固定版資料與授權](https://github.com/arkilpatel/SVAMP/tree/78e727689e1c1bebfc4be39c446898e8e10b0518) · [題對與複測規格](results/writer-kv23/action-supervision/on-policy/protection/svamp/design.json)

在新的 768 道 GSM8K 題上，保護組答對 614 題、等量配對組 587 題，逐題為 48 得、21 失，差 +3.52 個百分點，兩項主要比較校正後的同時 95% 區間為 [+1.17, +5.99]。在續訓起點已答對的 600 題中，保護組保住 568 題、配對組 561 題，兩組為 22 得、15 失，保留率差 +1.17 個百分點，區間 [−1.17, +3.50]。在其餘 168 題，兩組分別救回 46 與 26 題。限定雙方皆自然結束且可讀出數字的變化，保護組對配對組仍有 41 得、16 失。相對續訓起點本身則為 46 得、32 失，差 +1.82 個百分點，逐題配對 95% 區間 [−0.39, +4.17]。[768 題的配對得失、截斷與原始答案證據](results/writer-kv23/action-supervision/on-policy/protection/new-scores.json)

在上一輪已用的 384 題，保護組對配對組為 15 得、16 失，差 −0.26 個百分點，同時 95% 區間 [−3.65, +2.86]；保護組對續訓起點為 17 得、17 失。只保留上一輪 GDN 更新相對完整起點在這批題是 19 得、14 失，在 768 道新題則是 27 得、35 失。新題上原生與保護組的答對總數只差 4 題，兩邊分別獨對 54 與 50 題。[384 題的配對結果](results/writer-kv23/action-supervision/on-policy/protection/previous-scores.json)

| 完整 24 層自由作答 | 新 GSM8K／768 | 舊 GSM8K／384 | SVAMP 單題／396 | SVAMP 同對皆對／198 |
| --- | ---: | ---: | ---: | ---: |
| 原生 W0 | 618 | 308 | 340 | 146 |
| 本輪 W8 起點 | 600 | 303 | 336 | 146 |
| 起點只保留上一輪 GDN 更新 | 592 | 308 | 334 | 145 |
| 只學修正位置 | 598 | 302 | 337 | 146 |
| 修正＋配對位置 | 587 | 304 | 337 | 150 |
| 修正＋保護位置 | 614 | 303 | 337 | 146 |

在 SVAMP 子集，保護組與配對組各有 11 道獨對，按題對重抽的單題答對率差為 0.00 個百分點，95% 區間 [−2.27, +2.27]。按整對都答對計，保護組獨有 6 對、配對組獨有 10 對。三種訓練都只用一個種子，下一個值得複核的量是相同前綴與同等監督數下，保護組相對配對組的最終答對數差距能否跨訓練種子重現。完整 W8 繼續作為能力基線。[SVAMP 逐題及逐對評分](results/writer-kv23/action-supervision/on-policy/protection/svamp/scores.json)

在 27 個修正訓練位置，三組給定原始前綴都能選中 27 個目標；自由生成時，自然重現該前綴並選中目標的次數，保護、配對、只學修正分別為 8、7、8。14 個保護訓練位置的學生選擇本就都是首選。保護組對它們的平均負對數機率由 0.742 降至 0.083，但自由生成時只在 3 個位置重走原前綴且採用原選擇。對舊開發題上 22 個未參與訓練的修正位置，保護組有 6 處給定前綴可選對，只有 2 處自然走到並選對。48 道參與訓練的題目上，起點答對 28 題，只學修正、保護、配對分別為 40、36、34 題。[給定與自由生成前綴的交叉檢查](results/writer-kv23/action-supervision/on-policy/protection/probe-scores.json)

本輪新增 8,280 份作答，另有 408 個位置重播。需盲讀的 GSM8K 269 筆、SVAMP 137 筆均已核對原始作答證據。768 道新題中，保護組、配對組及起點分別有 612、601、606 題的最終數值與原生 W0 相同，分母包含所有題，只有雙方皆有值且數值相等才計入。三組訓練均維持完整 24 層；263 道確認題繼續封存。[訓練、快取及最終數值一致性核驗](results/writer-kv23/action-supervision/on-policy/protection/report.json) · [合併核驗與指紋](results/writer-kv23/action-supervision/on-policy/protection/combined-report.json) · [保護組 Writer 權重](results/writer-kv23/action-supervision/on-policy/protection/protected.safetensors)

### 固定訓練內容，重排 Qwen W8 的兩組保護標籤對照

沿用上一輪 27 個能救回錯題的位置、14 個會破壞原正解的位置及其 14 個配對位置。每一輪仍是原來相同的 55 個目標前綴、55 個 C4 和 55 個數學複習項目，只在該輪內重新排列。另用兩個預先設定的種子 A（27112911）、B（27112912）；同一種子下保護組和配對組讀取逐步相同的輸入，從同一份 W8 起點更新第 21–23 層的同一組 Writer 參數，取第 660 步權重。[兩次重排與 512 道新增題目的規格](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/design.json) · [實作](writer_protection_seeds.py)

兩個主要比較是新順序 A、B 的平均保護組減配對組答對率差，分別在之前的 768 道題與另鎖定的 512 道 GSM8K train 題上估計。每題的兩個種子一同重抽，對兩份題集的比較給出同時 95% 區間。此區間描述抽題的不確定性，條件為這兩個訓練順序。原始順序的結果另列。舊 384 題及 198 對 SVAMP 題也按原題與原機型重跑。另對三種順序的最終數值做診斷：至少兩個模型給同一數值時採多數值，其餘沿用原始順序的答案；這項比較需每題生成三次。[答案比較及數值投票規格](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/analysis.json) · [配對計分](writer_protection_seed_score.py)

在之前的 768 題，A、B 兩個新順序的保護組對配對組分別是 38 得、23 失，以及 36 得、24 失。平均差 +1.76 個百分點，同時 95% 區間 [−0.13, +3.65]。起點原本答錯的 168 題，保護組在三個順序都能救回 30 題，配對組為 18 題；起點原本答對的 600 題，三個順序都保住的分別為 552、547 題。這些數字來自同一批題與不同的訓練順序。[768 題逐題結果](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repeat768-scores.json)

| 最終數值答對數 | W8 起點 | 原始順序 保護／配對 | 順序 A 保護／配對 | 順序 B 保護／配對 | 原生 W0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 先前的 768 道 GSM8K | 600 | 614／587 | 615／600 | 603／591 | 618 |
| 新增的 512 道 GSM8K | 389 | 398／391 | 405／404 | 404／405 | 415 |
| 較早的 384 道 GSM8K | 303 | 303／304 | 302／300 | 307／302 | 308 |
| SVAMP 單題／396 | 336 | 337／337 | 339／339 | 337／339 | 340 |
| SVAMP 同對皆對／198 | 146 | 146／150 | 148／151 | 147／150 | 146 |

512 道新題上，兩個新順序的平均保護組減配對組答對率差為 0.00 個百分點，同時 95% 區間 [−2.44, +2.34]。順序 A 相對配對組是 22 得、21 失，順序 B 是 22 得、23 失。對 W8 起點，A、B 保護組分別為 32 得、16 失及 33 得、18 失，配對組則分別為 38 得、23 失及 35 得、19 失。兩個新順序在這份題集均比起點多答對 15 或 16 題。512 題中，保護組 A、B 分別有 407、403 題的最終數值與原生 W0 相同，配對組則為 406、410 題。[512 題的最終數值、逐題得失與答案證據](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/fresh512-scores.json)

舊 384 題與 SVAMP 單題的兩個新順序平均差各為 +0.91、−0.25 個百分點。在新 512 題上，三個保護組 checkpoint 作答後按數值投票共答對 404 題，配對組為 401 題。四份題庫共新增 10,288 份作答，406 筆需盲讀的原文均通過證據核驗。兩項主要比較的區間都跨零。[384 題結果](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/previous384-scores.json) · [SVAMP 結果](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/svamp396-scores.json) · [完整時間、權重指紋與核驗](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/report.json)

主要結果出分後補測只用 27 個修正標籤的模型。原始順序沿用現有 checkpoint，A、B 各從相同 W8 起點重新訓練。與本輪保護／配對組逐步讀入相同前綴、數學與 C4 複習資料，KL 的位置與權重相同。只學修正的每組有 108 個額外交叉熵位置，加 14 個保護或配對標籤的每組有 164 個。兩批 GSM8K 均按題與同一訓練順序比較，先前 768 題的原始修正組直接沿用已驗證的原文與答案。[事後補測規格](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repair-control/design.json) · [補測與逐題比較](writer_protection_repair_control.py)

補測第一次訓完後因輸出子目錄缺失而未能存權重，修正建立目錄的流程後依相同排程重跑。每個順序採用首次成功匯出的 checkpoint。兩次執行的前兩筆訓練紀錄逐值相同，第 40 步的 KL 與梯度範數已略有差異。因此順序是刻意改動的訓練變數，執行本身也有數值變異。這次意外重跑的首次權重未存下，無從量出它對最終答對數的影響。[重跑紀錄、權重與訓練日誌指紋](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repair-control/training-retry.json)

| 同一訓練順序的只學修正組 | 先前 768 題答對 | 對 W8 起點 新增／丟失 | 新 512 題答對 | 對 W8 起點 新增／丟失 |
| --- | ---: | ---: | ---: | ---: |
| 原始順序 | 598 | 38／40 | 402 | 35／22 |
| 順序 A | 605 | 37／32 | 394 | 30／25 |
| 順序 B | 599 | 37／38 | 399 | 29／19 |

先前 768 題的 W8 起點是 600 題，只學修正的三次表現介於 598–605 題。新 512 題的起點是 389 題，三次則各增加 13、5、10 題。在新的兩個順序中，加入保護位置或配對位置的兩種方法在這 512 題都平均多答對 8 題；原始順序則是只學修正分別多答對 4 題與 11 題。這次補測新增 3,072 份作答、97 筆盲讀，連同兩個新順序的主要比較，共 13,360 份作答。263 道確認題繼續封存。[修正組的 768 題對照](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repair-control/repeat768-scores.json) · [512 題對照](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repair-control/fresh512-scores.json) · [補測核驗與訓練成本](results/writer-kv23/action-supervision/on-policy/protection/order-seeds/repair-control/report.json)

## W8 重新採集修正與保護標籤

這輪固定 Qwen3.5-2B 的 W8 布局，全程執行 24 層。從 GSM8K 訓練分割另取 768 題採集標籤，再取獨立的 512 題評估；抽題時按題文排除先前用於訓練與開發的題目。263 道確認題繼續封存。先讓原生模型與 W8 各自答完 768 題，再沿 W8 的實際前綴尋找教師與學生選擇不同的數字、運算符或詞。只置換一個 token，接下來由 W8 自由答完，依最後數值答案標記救回、受損或維持答對。配對對照從沒有在任一介入中改變正誤的題目選取，匹配 token 類型、硬體、原生模型是否答對，並盡量接近介入位置與學生候選分差。[預先鎖定的規格](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/design.json) · [標籤選取與配對](writer_label_acquire.py)

在相同的 512 題比較新舊兩批標籤，每批各有只學修正、修正加保護、修正加等量配對三組，各保留三個訓練順序的結果。原生模型與 W8 起點也逐題作答，共 20 個配置。每一題固定使用同一種硬體，以 greedy 解碼自由生成，上限 2,048 個 token；數值與可明確求值的最終算式均接受。主要比較是新標籤保護組相對配對組的兩項差異：起點答對的題中，有多少在三個訓練順序都答對，以及 512 題在三個順序的平均正確率。區間按題配對重抽樣，兩項主要對照以 Bonferroni 校正，訓練順序視為固定。[評估與核驗程式](writer_label_score.py)

768 題上共產生 2,610 份作答，其中 557 次單獨改數字或運算符，救回 39 題、損傷 27 題；517 次單獨改詞，救回 24 題、損傷 12 題。兩類介入的可用題目不同。凍結的訓練名單有 49 道不同題目的 55 個位置，包含 27 個修正、14 個保護及 14 個配對位置，兩類 token 的所有配額均滿。匿名判讀將一道要求 24 小時制的採集題中相同的「07:30」分別編為 7.5 和 730。依題意統一為 730 後，原生模型由 603 題更正為 604 題，改詞救回數由 23 更正為 24。W8 起點答對 589 題。該題沒有進入任何訓練組，凍結的抽樣名單保留原樣。[實際選取名單](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/selection.json)

| 標籤批次 | 訓練內容 | 原始順序答對／512 | 順序 A | 順序 B | 起點答對且三個順序都保住／384 |
| --- | --- | ---: | ---: | ---: | ---: |
| 舊 | 只學修正 | 395 | 387 | 383 | 346 |
| 舊 | 修正＋保護 | 383 | 381 | 387 | 344 |
| 舊 | 修正＋配對 | 378 | 384 | 369 | 335 |
| 新 | 只學修正 | 390 | 391 | 380 | 348 |
| 新 | 修正＋保護 | 387 | 383 | 383 | 345 |
| 新 | 修正＋配對 | 378 | 388 | 394 | 344 |

原生模型答對 400／512，W8 起點答對 384／512。新標籤的保護組相對配對組，在起點答對的題中有 17 題只有保護組三個順序全對，16 題只有配對組全對。保留率差 +0.26 個百分點，校正區間 [−3.13, +3.65]。整批題的三順序平均正確率差 −0.46 個百分點，校正區間 [−2.73, +1.82]；逐順序的新增／丟失為 29／20、21／26、19／30。兩項主要比較均無法確認保護標籤的額外收益。舊標籤相應的差異為 +2.34 與 +1.30 個百分點；在相同評估題上，新批減舊批的差異分別為 −2.08 [−5.99, +2.08] 和 −1.76 [−4.75, +1.24] 個百分點。這些區間描述同一批題與指定訓練順序下的比較。新舊各只有一批採集資料。[逐題答案、配對得失與區間](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/eval-scores.json)

將起點與原生模型的正誤作補充拆分，兩者都答對 354 題、W8 獨對 30 題、原生獨對 46 題、兩者都錯 82 題。新標籤的只學修正／保護／配對三組，在 30 道 W8 獨對題中分別有 20／17／19 題三個順序都保住；在 46 道原生獨對題中分別有 15／14／12 題三個順序都救回。對這批原本只有學生能解的題，保護組也未取得較高的保留數。

9 個新 checkpoint 各訓練 660 步、166,138 個輸入 token、21,120 個 KL 位置，更新第 21–23 層共 19,005,440 個 Writer 參數。只學修正組有 108 個單 token 交叉熵位置，保護和配對組各有 164 個。9 次訓練合計 35.94 個 4090 GPU 分鐘，僅含訓練迴圈。評估涵蓋 10,240 份完整 24 層推理的作答，各配置有 5–17 份無明確數值可採、13–27 份達到長度上限。採集與評估共 650 筆匿名判讀，179 個輸入批次逐筆核驗。彙總時另發現一份同內容的重複輸出檔，已比對 SHA-256 並保留為副本，計分只使用有對應輸入的正式檔。[核驗報告、權重指紋與採集更正](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/report.json)

在 30 道 W8 獨對題中，新批次 9 個 checkpoint 全對 13 題，有對有錯 14 題，全錯 3 題。這 3 題（3426、3909、6043）在舊批次 9 組也全錯。以 #3909 的假髮題為例，採購花了 150 美元，轉售收回 40 美元。W8 起點採淨支出讀法，給出資料集答案 110。原生模型與新舊 18 組最終都選 150。新保護組原始順序的作答也明確算出轉售所得 40 美元，最後選擇回答購買支出。這題可以隔離「算出金額後選哪個量作答」的差異；題意本身容許討論，單題觀察限於這份資料集的判準。[W8 起點作答](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/raw/eval/verified/3909.json) · [原生模型作答](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/raw/eval/W0/3909.json) · [新保護組作答](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/raw/eval/new-protected-original/3909.json)

## 明確指定總支出與淨支出後的 W8 能力

針對開發題 #3909 衍生六種買入與轉售情境，每種各用四筆不同數字，合計 24 筆。每筆交易分別在獨立對話詢問原始買入金額、扣除轉售收入後的淨支出、轉售收入，以及含義較寬的「花了多少」。主要指標要求同一筆交易的總額與淨額兩問都答對。每種情境有兩種明確問法，款項、模型與硬體按交易配對。開放問法記錄模型選擇的金額。原題另交叉原文、每頂 4 美元、整批 4 美元三種售價敘述與四種問法。所有配置沿用相同的完整 24 層 greedy 解碼、2,048-token 上限與數值／算式判讀規則。這組人工交易用來定位已知錯誤，反覆使用六種故事骨架，適合按交易報告結果。[鎖定題目與主要指標](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/design.json) · [產生題目與執行程式](writer_target_quantity.py)

主比較涵蓋原生、W8 訓練起點與前輪的 18 個續訓 checkpoint。另一組在主比較出分前鎖定的對照補測兩段較早的權重：剛遷移 Writer 的 W8，以及從遷移後做統一教師蒸餾的 W8。兩者都重新生成這 108 個提示和先前 512 道開發題，讓相同問題可以沿著權重的實際訓練順序追蹤。這輪沒有新增訓練。[歷史權重對照規格](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/writer-history/design.json)

20 個配置重播假髮原題，20 份輸出的完整 token 序列都與上一輪相符。只把售價寫明為每頂 4 美元、仍問「花了多少」時，這 20 組全部答 150，包含原題答 110 的 W8 起點。在 24 筆新交易上，原生模型明問買入總額答對 12 筆、明問淨支出答對 4 筆，兩問皆對 1 筆。W8 起點分別為 13、3、2 筆。18 個續訓 checkpoint 的兩問皆對數落在 1–4 筆。轉售收入一問的正確數，原生為 0、W8 起點為 1。原生有 11 份最終收入恰等於「其餘所有組別的貨按轉售價售出」，W8 起點有 9 份。金額相符僅是錯誤線索。在花園題的實際作答中，原生模型先算出一個花園有 30 顆球根，接著把 210 − 30 當成售出數量。[完整對照結果](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/report.json) · [花園題原生模型作答](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/raw/contrast/W0/transfer-3-1-net.json)

主比較出分後追加同題介入。一種提示僅說明買入與轉售均已入帳，一種提供正確的買入／售出件數，一種提供實際支付／收到的金額。每筆交易保留原題文及原來的兩個明確問法，並在各情境與問法內對調兩項事實的先後位置。金額提示直接給出買入總額。淨支出仍須選對運算和金額。以中性記帳敘述為配對參照，同時保留原始無提示表現。[介入題目與設計](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/ledger/design.json)

同一批 512 題沿權重順序的答對數，原生為 400、剛遷移的 W8 為 388、統一教師蒸餾後為 380、再用介入驗證標籤訓練後的 W8 起點為 384。相鄰階段的新增／丟失依序為 28／40、39／47、33／29。共 311 題四段全對、64 題四段全錯。在已知的 3 道 W8 獨對且後續 18 組全失的題上，剛遷移和統一蒸餾後各答對 0 題。#3909 四段的最終值為 150、150、70、110。#3426 為 4、16、未收斂、17。#6043 為 100、未收斂、800、80。這 3 題在已測的歷史權重中都只於續訓起點答對。此 512 題已用於發現案例，屬於機制複核。[歷史權重的逐題配對與 4 階段答題路徑](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/writer-history/report.json)

| 淨支出答對／24 | 原題 | 中性記帳敘述 | 提供買入／售出件數 | 提供總付款／收入金額 |
| --- | ---: | ---: | ---: | ---: |
| 原生 | 4 | 2 | 21 | 7 |
| 剛遷移的 W8 | 3 | 4 | 16 | 13 |
| W8 統一蒸餾 | 6 | 4 | 16 | 15 |
| W8 續訓起點 | 3 | 5 | 17 | 12 |
| 新標籤續訓 9 組範圍 | 3–7 | 0–4 | 14–19 | 11–16 |

W8 起點收到正確件數後，相對中性記帳敘述救回 13 題、丟失 1 題。相對正確金額提示則是 7 得、2 失。原生模型的相應比較為 19 得、0 失與 14 得、0 失。正確件數提示在這 13 個相依 checkpoint 上的淨支出答對數都高於正確金額提示。以其中一筆面具交易為例，明示付 780、收 10 以後，原生模型仍只把被取消那場的 130 當成成本，回答 120。件數提示下，同一配置答對 770。這反映同一筆交易中選取哪些物品與哪筆支出的問題，兩種提示的字詞與資訊內容也不同。[介入評分與逐題得失](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/ledger/report.json) · [面具交易的金額提示作答](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/ledger/raw/ledger/W0/transfer-0-1-net-cash.json)

另用既有的兩個獨立作答作離線算式：取模型回答的買入金額，減去模型回答的轉售收入。原生與 W8 起點均為 0／24。接下來的自報件數測試為每筆交易實際生成三次：先分別詢問買入與售出多少件，再將同一模型的兩個數字填入件數提示，重新自由生成淨支出。路由只用確定性的數值抽取，任何一個件數無法抽成非負整數時，最後一問退回原題。三次呼叫的輸出 token 都計入成本，只有事後評估最終答案時可以盲讀。[自報件數測試協定](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/ledger/self-counts/design.json)

| 淨支出答對／24 | 原題直接答 | 自報買入與售出件數後再答 | 已核對的正確件數 |
| --- | ---: | ---: | ---: |
| 原生 | 4 | 4 | 21 |
| 剛遷移的 W8 | 3 | 2 | 16 |
| W8 統一蒸餾 | 6 | 4 | 16 |
| W8 續訓起點 | 3 | 2 | 17 |
| 新標籤續訓 9 組範圍 | 3–7 | 2–9 | 14–19 |

W8 起點的自報路徑相對直接作答 1 得、2 失。買入件數正確 14／24，售出件數正確 7／24，兩項同時正確 5／24。這 5 筆有 2 筆最後算對，其餘 19 筆均未算對。4 筆至少有一項無法抽成非負整數，因此按規格回到原問法。每筆都執行三次自由生成，24 筆共 38,206 個生成步（含停止 token），直接作答為 12,687 步，約 3.01 倍。13 個模型合計有 115 個最終提示與先前的正確件數或無提示路徑完全相同，重跑時 115 個輸出均逐 token 一致。這裡量到的是這 24 筆交易與固定的兩個提問方式。[自報件數的逐題得失、成本與重播核驗](results/writer-kv23/action-supervision/on-policy/protection/independent-labels/target-quantity/ledger/self-counts/report.json)

本節四組測量合計 6,208 份自由生成、460 筆需要匿名判讀的不同輸出，263 題確認集繼續封存。歷史權重與記帳介入有遠端程序起初因缺少僅評分時才需要的模組，在載入模型前停止。將依賴移至評分入口、驗證兩台遠端環境後重跑，最終核對各組原文數量、裝置、權重與設計指紋。

## W8 能否學會按出售對象計算淨支出？

同一筆進貨有多組數量相等的商品，改動一句話即可令售出量變成「指定的一組」或「其餘所有組」。兩種情況的買入成本完全相同，轉售收入與淨支出必定不同。主要指標以整筆交易為單位，要求模型在沒有提示件數的情況下，兩個版本的最終淨支出都答對。另用相同題幹單問售出件數。訓練使用 96 筆交易的 192 份解答；開發評估使用新數值、另外六個場景和四種不同的出貨說法，共 48 筆交易。同一交易的兩個版本由同一種硬體作答。[事前鎖定的題目與比較](results/writer-kv23/scope-training/design.json)

六個 checkpoint 均從 W8 的同一組已驗證標籤續訓權重開始，全程執行 24 層，只更新第 21–23 層的 19,005,440 個 Writer 參數。三組都學相同解答與算式，也都從教師強制輸入中看到正確的買入組數和售出組數。共同的交叉熵排除開頭宣告這兩個數字的位置。第一組僅用共同損失；第二組額外監督「買入幾組」的一個數字；第三組以相同權重改監督「售出幾組」。後續算式中重複出現的兩個組數都保留於共同損失。每組各做兩個預定打亂順序，資料量、初始權重、保留舊分布的 KL 目標和 optimizer 步數相同。訓練中另穿插 C4 與 GSM8K 舊樣本。[訓練程式](writer_scope_training.py) · [逐步訓練計畫](results/writer-kv23/scope-training/train-plan.json)

一般算術另從 SVAMP 排除先前用過的 198 個正規化題幹家族，從其餘可用的 453 個家族抽出 256 個、每個家族用一題，並逐題核對原始算式與答案。舊 GSM8K 開發集另抽 128 題檢查能力保留；早期 24 筆轉售交易則使用原來的無提示問法。原生模型、W8 續訓起點和六個續訓模型皆獨立自由生成。主要比較以交易為單位配對重抽樣，固定兩個訓練順序；SVAMP 的參照是 W8 起點，事前設定可接受下降幅度為 3 個百分點。[逐題評分與核驗程式](writer_scope_score.py)

| 配置 | 淨支出兩版本皆對／48 | 售出件數兩版本皆對／48 | 新 SVAMP／256 | 舊 GSM8K／128 | 舊交易淨支出／24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原生 Qwen | 25 | 14 | 230 | 99 | 4 |
| W8 續訓起點 | 21 | 13 | 222 | 90 | 3 |
| 共同解答，順序 A／B | 21／17 | 18／14 | 222／221 | 92／92 | 5／4 |
| 加權買入組數，A／B | 19／19 | 16／19 | 223／220 | 90／93 | 4／4 |
| 加權售出組數，A／B | 21／21 | 14／9 | 225／224 | 92／92 | 5／4 |

加權售出相對加權買入，在淨支出兩問皆對的主要指標上，兩個順序各多 2 筆，分別 6 得 4 失與 7 得 5 失；固定兩個順序、按交易配對的平均差為 +4.17 個百分點，95% 區間 [−5.21, +13.54]。相對 W8 起點則為 8 得 8 失與 6 得 6 失，平均差 0.00 個百分點，區間 [−13.54, +13.54]。改問售出件數，售出組相對買入組的次要指標反而低 12.50 個百分點，區間 [−23.96, −1.04]；各訓練只監督淨支出解答裡的組數，直接詢問件數還需要換算。[逐題分數](results/writer-kv23/scope-training/scores.json) · [配對區間、分組與重播](results/writer-kv23/scope-training/report.json)

SVAMP 上，售出組相對 W8 起點分別 8 得 5 失、7 得 5 失，平均差 +0.98 個百分點，95% 區間 [−1.56, +3.52]。三種訓練的描述性區間下限都高於事前訂的 −3 個百分點，限於這批 SVAMP 題與兩個固定訓練順序。原生與 W8 在其中共同答對 215 題，售出 A／B 分別保住 212／213 題。先前假髮開發題 #3909 的 W8 起點答 110，本輪六組均錯。買入 A 正確算出售 10 頂、收入 40，卻只從 50 元的單齣戲進價扣除而答 10；售出 A 直接答單齣進價 50，售出 B 答總進價 150。金幣原題 #6043 的 80 倍則由共同解答和買入組的兩個順序保住，售出組兩個順序都失去。這兩題都已反覆用於開發。[假髮題的買入組作答](results/writer-kv23/scope-training/raw/gsm-repeat/bought-a/3909.json) · [售出組 A](results/writer-kv23/scope-training/raw/gsm-repeat/sold-a/3909.json) · [售出組 B](results/writer-kv23/scope-training/raw/gsm-repeat/sold-b/3909.json)

六次訓練各用 165,817 個輸入 token、31,788 個共同解答監督位置與 24,576 個 W8 KL 位置，合計約 0.46 個 RTX 4090 GPU 小時。4,800 份自由生成中，394 個不同輸出本輪另外做了匿名答案判讀。原生與 W8 對 128 道舊 GSM8K 及 24 道舊交易的 304 份基線作答全部逐 token 重現。263 道確認題繼續封存。

### 買入件數和售出件數各能救回幾題？

在上述六組權重都遺失假髮題之後，回到先前的 24 筆交易，把原有的記帳提示拆成四格。固定原生或 W8 起點、同一題幹和問法、事實先後順序與硬體；將其中一項已核對件數改回既有的中性記帳子句。兩個單項提示一共新增 96 份生成，再接上先前兩個端點的 96 份作答。按原協定以最終淨支出正值計分。[提示設計](results/writer-kv23/scope-training/count-hints/design.json) · [四格的逐題配對與端點核驗](results/writer-kv23/scope-training/count-hints/report.json)

| 24 題淨支出答對數 | 僅記帳敘述 | 只給買入件數 | 只給售出件數 | 兩個件數都給 |
| --- | ---: | ---: | ---: | ---: |
| 原生 Qwen | 2 | 8 | 16 | 21 |
| W8 續訓起點 | 5 | 9 | 15 | 17 |

W8 只給售出件數，相對中性敘述 10 得、0 失；只給買入件數為 8 得、4 失。只給售出相對只給買入為 10 得、4 失。原生的同三項對照分別是 14 得、0 失，6 得、0 失，以及 10 得、2 失。由僅給售出件數改成兩項都給，W8 仍有 6 得、4 失；其中三筆交易在四個提示中只有兩項都給時才答對。提示使用已知正確的件數，這輪衡量小模型如何利用給定事實。未提示時模型能否自行取得同樣的事實，仍需用其自行生成的最終金額檢驗。[各題四種提示的答案](results/writer-kv23/scope-training/count-hints/scores.json)

另檢查回答帶負號的慣例。24 題中有 12 題問現金餘額「低了多少」。在兩項件數都給的條件下，W8 有 6 題給了與現金減少量完全相同、帶負號的數字。僅對這種問法同時接受正值減少量與負值現金變動後，W8 四格變為 5、9、16、23，原生為 2、9、18、21。這項事後核對保留原計分；主實驗 48 筆新交易中，類似的「現金減少多少」問法沒有任一配置因同樣判法而改分。兩輪合計新增 4,896 份生成及 404 筆匿名判讀。[面具題在只給售出件數時的作答](results/writer-kv23/scope-training/count-hints/raw/net/verified/transfer-0-1-net-sell.json)

## W8 能否分清買入成本、轉售收入與淨支出？

兩組從同一份完整 24 層的 W8 續訓起點出發，更新第 21–23 層的 19,005,440 個 Writer 參數。64 筆進貨各有兩種出售對象，每個版本各問三次。淨支出組使用三種問法都問淨支出，三問組分別問整筆進價、轉售收入與淨支出。兩組解答中的算式、事實、資料順序及每個樣本的監督位置**數量**相同；提示及最後應回答的數字依組別不同。解答先算清楚三個金額，再選出所問的金額。一共訓練兩輪，穿插相同的 C4 和 GSM8K 複習樣本，每組各跑兩個預定訓練順序。每個目標樣本監督 32 個 token，包含完整的最終數值及停止位置；每次更新另使用 32 個 W8 KL 位置。[鎖定設計](results/writer-kv23/scope-training/amount-targets/design.json) · [訓練程式](writer_amount_training.py)

評估時三問各自從原始題文開始，模型看不到另外兩問的答案。主要指標要求同一出售情境的三個金額都正確。48 筆新交易各改寫兩種出售對象，共 96 組三問；24 筆測指定一組貨，另外 24 筆指定兩組或三組，後者在訓練中從未出現。同一筆交易的六次作答在同一款硬體執行。按交易配對重抽樣，先在交易內平均兩個出售對象與兩個訓練順序。另記錄三個最終數值是否符合「買入成本 − 轉售收入 ＝ 淨支出」、直接回答淨支出與離線相減各自答對的題，以及兩種出售對象共六個答案是否全部正確。一般算術用 192 個此前未用過的 SVAMP 正規化題幹家族，各抽一題；舊 GSM8K 的 128 題及早期 24 筆交易均標為開發回測。[評分與核驗](writer_amount_score.py)

為檢查措辭轉移，另在續訓出分前鎖定兩組測試。第一組取 16 筆實際訓練交易，三問組見過完全相同的問題；第二組將開發集內 24 筆指定一組貨的交易換成訓練時的敘事和提問格式，人物、商品、數字、出售對象、答案與執行硬體全部逐題對齊。比較 W8 起點與四份續訓權重。這個改寫會同時改動題幹與問句，因此效應屬於整套措辭。[措辭複測規格](results/writer-kv23/scope-training/amount-targets/wording/design.json) · [複測程式](writer_amount_transfer.py)

| 配置 | 新情境買入／96 | 收入／96 | 淨支出／96 | 三問全對／96 | 新 SVAMP／192 | 舊 GSM8K／128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 Qwen | 79 | 4 | 10 | 2 | 170 | 99 |
| W8 起點 | 73 | 12 | 3 | 0 | 168 | 90 |
| 淨支出組，順序 A／B | 69／69 | 10／9 | 3／8 | 0／1 | 168／172 | 86／86 |
| 三問組，順序 A／B | 68／69 | 9／9 | 3／2 | 0／0 | 171／170 | 89／83 |

主要指標上，三問組減淨支出組的平均差為 −0.52 個百分點，按交易配對 95% 區間 [−1.56, 0.00]；順序 A 的正誤完全相同，順序 B 只有一個情境由對轉錯。計分靠近下限，這裡觀察到的零次改善只描述本批題目。W8 起點的三個獨立答案有 17 組符合收支算式，這 17 組的三個數值都未達全對。直接問起點的淨支出答對 3 題，離線用它自報的買入金額減自報收入則答對 11 題，兩組救回的題沒有重疊。在早期 24 筆交易，三問組的淨支出各答對 6、7 題，起點答對 3 題，各配置三問全對均為 0。[配對結果與各分項](results/writer-kv23/scope-training/amount-targets/report.json) · [逐題最終答案](results/writer-kv23/scope-training/amount-targets/scores.json)

三問組相對 W8 在新 SVAMP 平均 +1.30 個百分點，95% 區間 [−1.30, +4.17]。在 128 道舊 GSM8K 平均 −3.12 個百分點，區間 [−9.77, +3.52]。原生和 W8 起點同答對的 84 道 GSM8K，三問組保住 76／74 道。假髮原題 #3909 則在三問組兩個順序都保住 110；兩份實際解答均算出整筆 150、售出 10 頂、收入 40 及淨支出 110。淨支出組順序 A 把進價當售價，得到 150 − 50 ＝ 100；順序 B 算成 50 ＋ 4 ＝ 54。另一道既有金幣題 #6043，W8 起點答對 80，三問組兩個順序回答 800 和 200。[三問組假髮題作答](results/writer-kv23/scope-training/amount-targets/raw/gsm/three-a/3909.json) · [淨支出組順序 A](results/writer-kv23/scope-training/amount-targets/raw/gsm/net-a/3909.json)

四份 checkpoint 各 1,152 步，24,576 個解答 CE 位置、36,864 個 W8 KL 位置。淨支出組各用 253,597 個輸入 token，三問組各用 251,943 個；四次的訓練計時為 414.6–422.7 秒，合計 0.47 個 RTX 4090 GPU 小時。原生和 W8 對早期 72 個交易提示及 128 個 GSM8K 提示逐 token 重播，400 份輸出全部與前次一致。

看到三問組兩次答對原始假髮題後，追加重播先前鎖定的同一故事 12 個提示，涵蓋原句、每頂 4 美元、整批共 4 美元與四種提問目標。四個新 checkpoint 新增 48 份生成，原生與 W8 的 24 份歷史作答沿用原檔。六個配置的原題作答均與主評估逐 token 相符。明寫「每頂 4 美元」並明問淨支出時，W8 起點答 110，兩個三問組與兩個淨支出組全部答 30。明寫「整批共 4 美元」時正解為 146，三問組兩次都答 6。順序 A 的每頂版本明確將三齣戲的 30 頂假髮全視為售出，算成 150 − 120 ＝ 30。這是同一故事的事後對照；原句重現 110 和能隨計價單位正確改答，是兩項不同的結果。[12 個提示的全數答案](results/writer-kv23/scope-training/amount-targets/wig-replay/report.json) · [三問組的每頂售價作答](results/writer-kv23/scope-training/amount-targets/wig-replay/raw/source/three-a/source-each-net.json)

| 措辭複測，三個最終金額全對 | W8 起點 | 淨支出 A／B | 三問 A／B |
| --- | ---: | ---: | ---: |
| 16 筆實際訓練交易，兩種出售對象／32 | 0 | 0／1 | 1／1 |
| 24 筆新交易，原開發措辭／48 | 0 | 0／0 | 0／0 |
| 同 24 筆、同數字，改用訓練措辭／48 | 3 | 3／3 | 6／4 |

即使重播三問組實際學過的題目，兩個順序也各僅有 1／32 組能自由生成三個正確金額；售出收入這一問分別只對 3／32 和 4／32。對新交易，同一組數字改用訓練時的措辭後，三問組直接問淨支出的答對數由 0／48、1／48 升至 19／48、21／48，W8 起點則由 3／48 升至 15／48。在改寫後比較三問組和淨支出組的三問全對率，平均差 +4.17 個百分點，按交易配對區間 [−3.12, +11.46]。換句話造成的差距包含題幹與問句的共同作用。此複測涵蓋指定一組與其餘組出售，沒有把訓練措辭外推到一次指定多組的問題。[措辭、已見題與同事實比較](results/writer-kv23/scope-training/amount-targets/wording/report.json)

最後針對配額指涉做單句介入。獎牌題原答明確算出了 108 枚獎牌，隨後把交貨單上的一份配額解讀為一枚獎牌，答收入 9 美元。依這份 W8 起點作答設計事後診斷，在 48 筆交易及兩種出售對象上，分別只補「每份配額在交貨單上都有獨立紀錄」或「每份配額包含分給一個收貨單位的全部商品」，其餘題文、硬體與模型完全相同；兩句都沒有提供件數或金額。原始、中性提醒、明確定義三種版本的 W8 淨支出正確數依序為 **3、7、19／96**。定義相對提醒 17 得、5 失，差 +12.50 個百分點，按交易配對 95% 區間 [+3.12, +22.92]；相對原句則為 19 得、3 失。問轉售收入時三組為 12、3、14，定義相對原句僅 11 得、9 失；提醒本身也改變了答案。觸發此診斷的獎牌原例仍答錯：單獨補定義後從 9 改答 108，而正解為 162。這是固定措辭的個案與開發集診斷。[單句介入與逐題對照](results/writer-kv23/scope-training/amount-targets/allocation-definition/report.json) · [獎牌原作答](results/writer-kv23/scope-training/amount-targets/raw/transactions/verified/dev0-marked-proceeds.json)

本節四部分新增 5,712 份生成、362 個需要本輪匿名判讀的不同輸出。所有主表都以獨立生成的最終數值或模型給出的確定算式計分，263 道確認題繼續封存。

### 給 W8 正確的買入金額與轉售收入後，能救回幾題？

對 16 筆訓練交易和 24 筆沿用訓練措辭的新交易，各測「賣出指定的一組」與「賣出其餘組」兩種情境。保持完整 24 層、同題同型號 GPU 與原本的最後問句。在完整故事後加入中性帳務提醒，或明列正確的買入成本與轉售收入。兩筆金額的出場順序交錯，所有 80 個情境的淨支出均與任一給定金額不同。另一個條件讓模型獨立回答兩筆金額，再把能自動讀取的數值交回同一模型作答。各條件均以最後的數學答案計分。[固定的題目與主要比較](results/writer-kv23/scope-training/amount-targets/monetary-operands/design.json) · [逐題作答與成績](results/writer-kv23/scope-training/amount-targets/monetary-operands/scores.json)

| 淨支出答對 | 資料 | 直接作答 | 加中性提醒 | 提供兩筆正確金額 | 提供模型自報金額 |
| --- | --- | ---: | ---: | ---: | ---: |
| W8 適配起點 | 已見交易／32 | 9 | 4 | 12 | 2 |
| 淨支出訓練 A／B | 已見交易／32 | 10／10 | 6／6 | 10／8 | 1／3 |
| 三問訓練 A／B | 已見交易／32 | 10／13 | 4／5 | 9／12 | 1／3 |
| W8 適配起點 | 改寫交易／48 | 15 | 7 | 32 | 8 |
| 淨支出訓練 A／B | 改寫交易／48 | 18／18 | 13／11 | 24／23 | 5／4 |
| 三問訓練 A／B | 改寫交易／48 | 19／21 | 13／12 | 28／20 | 8／9 |

已見交易是預先指定的主要比較。提供兩筆正確金額相對中性提醒，三問訓練的兩個順序平均提高 18.75 個百分點，按 16 筆交易配對重抽的 95% 區間為 [+1.56, +35.94]。對照原來直接作答，兩個順序各少對一題。新交易上，相同的給金額與提醒對比為 +23.96 個百分點，區間 [+7.29, +40.63]；對照直接作答則一個順序多對九題，另一個少對一題。中性提醒本身已改變行為。三問全對會包含兩個可以直接讀取的已知金額，因此淨支出單獨計分。[五個 checkpoint 的配對得失與區間](results/writer-kv23/scope-training/amount-targets/monetary-operands/report.json)

模型自報金額的三次生成，在所有十個模型與題集組合都少於直接作答的正解數，合計生成 token 為同組直接作答的 3.29–4.43 倍。在改寫交易上，W8 適配起點可自動讀取的兩筆金額僅 5／48 組都對，以兩個回報值直接相減也僅 5／48 對。三問 A、B 兩筆都對 8、4 組，直接相減各對 8、5 組。其中售出收入本身僅對 14、13 題。79 個與既有無提示或正確金額條件輸入完全相同的重播，生成 token 全數一致。全實驗新增 2,800 份作答、229 個匿名判讀答案，另沿用 1,200 份既有無提示作答。[自報金額與來源檔指紋](results/writer-kv23/scope-training/amount-targets/monetary-operands/self-prompts.json)

給定正確金額仍有錯題，因此追加同題對照，從原提示刪去整段交易敘述，保留帳本原句、金額順序、最後問句、列式要求與 GPU 型號。五個既有 checkpoint 全數答對已見的 32 題及改寫的 48 題，共 400／400，沒有截斷。相同的 80 種出售情境跨模型重複使用。在 24 筆改寫交易中，三問訓練兩個順序合計由 48／96 升至 96／96；平均增幅 +50.00 個百分點，按交易重抽的 95% 區間為 [+40.63, +60.42]。這項對照同時改變了題文長度和可用於重算的交易資料。[刪題幹的對照結果](results/writer-kv23/scope-training/amount-targets/monetary-operands/ledger-only/report.json)

以獎牌交易為例，完整提示與短提示都明寫整筆成本 1,296 美元、收入 162 美元。W8 適配起點在完整故事中重新計算，把 108 枚獎牌全部按每枚 9 美元出售，答 (1296-972=324)。刪去交易敘述後，同一模型答 (1296-162=1134)。這個例子可以直接指出模型在完整故事中選用了哪個數量。[完整故事作答](results/writer-kv23/scope-training/amount-targets/monetary-operands/raw/rewritten/verified/dev0-marked-net-verified-amounts.json) · [保留帳本金額與問句的作答](results/writer-kv23/scope-training/amount-targets/monetary-operands/ledger-only/raw/rewritten/verified/dev0-marked-net-verified-amounts.json)

用相同金額與提示接著複測原生 W0 和兩個未適配布局，各配置下所有 80 個短提示都答對。在 48 個改寫情境中，保留完整故事時，W0、W2、W8 分別只對 20、26、25；在 32 個已見交易情境中則為 16、21、16。連同前述五個 checkpoint，短提示合計 640／640，涵蓋 80 個不同情境。改寫組中，刪題幹的答對率增幅在 W8 比 W0 小 10.42 個百分點，按交易配對區間 [−25.00, +4.17]。原生模型同樣容易受完整故事干擾，這些數據無法確認兩種布局受影響程度有差異。本對照新增 480 份作答、14 個匿名判讀答案。[原生與未適配布局的成對對照](results/writer-kv23/scope-training/amount-targets/monetary-operands/ledger-only/layout-control/report.json)

## 固定最深入口 20 時，Writer 布局能保住幾組四題全對？

從固定版本的 SVAMP 取出全部 93 個符合條件的題幹家族。每家族由兩道已發表題目提供兩組數字、兩種問法，交叉成四個不同的數值答案。兩道原題直接核對發表值，兩道交叉題依原始算式中的數字位置重新求值。186 道交叉提示均未逐字出現在該版 SVAMP 中；186 道原題中有 130 道與先前 396 題面板重複。生成前就把類別可能重疊、庫存數矛盾或措辭含糊等 30 個家族另行標記。所有配置固定 24 層、同家族同種 GPU、同提示與 greedy 2,048-token 上限，允許最終算式。此項是既用資料來源上的開發複測。[題目、標記與主要比較](results/writer-kv23/scenario-layouts/design.json) · [算式答案](results/writer-kv23/scenario-layouts/gold.json)

| Writer 配置 | 原題兩題皆對／93 | 交叉兩題皆對／93 | 四題全對／93 | 排除事先標記家族，四題全對／63 | 單題答對／372 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W0 原生 | 74 | 72 | 66 | 51 | 328 |
| W2，16、20 | 69 | 75 | 64 | 48 | 325 |
| W7，16、18、20 | 71 | 71 | 63 | 46 | 323 |
| W8，16、17、18、19、20 | 73 | 72 | 63 | 45 | 323 |
| W9，16、17、20 | 72 | 70 | 63 | 46 | 323 |
| W10，16、19、20 | 73 | 71 | 66 | 49 | 326 |
| W8，同布局、既有 Writer 適配 | 76 | 73 | 68 | 50 | 332 |

預定主要比較中，原始 W8 相對 W2 獨有 8 個四題全對的家族，同時丟失 9 個，差 −1.08 個百分點，按家族配對重抽的 95% 區間 [−9.68, +7.53]。排除事前標記後為 5 得、8 失，區間 [−15.87, +6.35]。W8 適配相對同布局原權重為 13 得、8 失，差 +5.38 個百分點，區間 [−4.30, +15.05]。原生答對的 328 題中，W2 保住 310、W8 保住 306、適配 W8 保住 316。七個配置在 4090 上相同的 40-token 前綴後解碼一步，均執行 22 次後部 Writer 投影、3,762,552,832 個計數矩陣 FLOPs，總快取為 10,825,728 bytes。本次新增 2,604 份自由生成、138 個不同答案的匿名判讀。成本核對限於這一步的運算計數，未量測吞吐。[逐家族與配對區間](results/writer-kv23/scenario-layouts/report.json) · [同一步成本](results/writer-kv23/scenario-layouts/costs.json)

得失可以落在相近的數量選擇題上。原有 12 棵樹、2 棵枯死，問存活比枯死多幾棵，W8 答 (12-2-2=8)，W2 把原數重新加上枯死的兩棵，答 10。另一題問原有幾顆熟蘋果，W2 將摘下的 3 顆與剩餘的 2 顆相加答 5；W8 又計入 27 顆未成熟蘋果而答 30。這兩個家族均通過事前的語意篩查。[颱風題 W8](results/writer-kv23/scenario-layouts/raw/grid/W8/f12-b0q1.json) · [颱風題 W2](results/writer-kv23/scenario-layouts/raw/grid/W2/f12-b0q1.json) · [蘋果題 W8](results/writer-kv23/scenario-layouts/raw/grid/W8/f70-b1q1.json) · [蘋果題 W2](results/writer-kv23/scenario-layouts/raw/grid/W2/f70-b1q1.json)

作答後再檢查能力保留。在 63 個未標記家族中，原生 W0 與 W2 都能四題全對的共有 45 個。原始 W8 漏掉其中 7 個，既有 W8 適配將這 7 個全部救回；同時在原先 W0、W2、W8 都能全對的 38 個家族中保住 35 個。逐題檢查丟失的三組，各有一道新錯題且都正常結束。蛋糕題已正確列出 (167-89)，借位時計算成 7，正解是 78。瓶蓋題只算 (48+54=102)，漏用最終庫存 52，正解是 (52+54-48=58)。蠟筆題把送出的 52 支放錯正負號，答 975，正解是 (492+52+535=1079)。這是依開發集結果抽取的機制個案，可分別檢查列式與求值的回退。[蛋糕作答](results/writer-kv23/scenario-layouts/raw/grid/verified/f17-b0q0.json) · [瓶蓋作答](results/writer-kv23/scenario-layouts/raw/grid/verified/f25-b0q1.json) · [蠟筆作答](results/writer-kv23/scenario-layouts/raw/grid/verified/f63-b0q1.json)
