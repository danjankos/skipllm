# 12.8 Mbit 閉卷報告複驗

每個種子使用一張包含 40,000 個實體的合成事實表，每個實體有 32 個 10-bit 屬性。標準報告包含六個閉卷欄位與兩個由提示提供的抄值欄位。報告微調保留 10% 的實體供評估，母權重預訓練涵蓋全表。整份全對要求欄位、格式與 EOS 全數正確。

## 種子 147

固定 26 層在撤鍵後把四分之一的報告樣本替換成純抄值報告，抄值由 256 提高到 510/512，整份報告全對由 13 提高到 70/256。動態 21↔36 層使用正向 CE 收益探針取得 122/256，逐題比較淨增 20.3 個百分點，95% 配對 bootstrap 區間為 12.5–28.5 個百分點。[逐題配對](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/directed-ce-vs-copy-mix26-paired-4090.json)

RTX 4090 的 48 題 eager batch 1 計時交錯跑兩遍，兩組每題都生成 33 tokens。動態路徑含線上探針的中位數為 356.0 ms，固定 26 層為 373.3 ms，加速 1.049×。動態跳率為 81.8%。[端到端計時](../results/native-reader/capacity/d192-n40000-s147/timing-keyed-graph/directed-ce-fixed26-copymix-4090.json)

在舊固定權重上，只把提示提供的正確值餵回自回歸生成，固定 26 層得到 55/256，固定 36 層得到 239/256。[提示值介入](../results/native-reader/capacity/d192-n40000-s147/report-diagnostics/copy-override-4090-heldout.json)

## 母權重格式稽核

三種閉卷格式各計 8,192 個值，純抄值計 2,048 個值並採自由生成。

| 種子與母權重 | 打包查詢 | 帶歷史值的查詢 | Statement | 純抄值 |
|---|---:|---:|---:|---:|
| 211，36 層 `split` e1040 | 7,805 | 7,800 | 7,330 | 2,046 |
| 283，26 層 `split` e1040 | 5,832 | 5,793 | 5,255 | 2,048 |
| 283，36 層 `split` e1040 | 7,911 | 7,836 | 10 | 2,048 |
| 283，36 層補訓後 e1052 | 8,051 | 8,023 | 10 | 2,048 |

283 的 36 層用峰值 `1e-4` 短續訓 12 輪曝光，把 statement 批次的占比從 20% 提高至 40%。e100 至 e1040 的 11 份原始 checkpoint 在 statement 都只有 3–13/8,192。[211 稽核](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/e1040-format-audit-4090.json) · [283 稽核](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/e1040-format-audit-4090.json) · [283 續訓稽核](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/e1052-format-audit-4090.json)

## 報告微調

211 使用原本每四步一次的事實重播，訓練初期先做純抄值暖身，之後持續混入四分之一純抄值報告。283 固定 26 層沿用 147 在撤鍵時開始混入的配方。以下命令在對應 e1040 母權重就緒後執行。

```bash
common=(--entities 40000 --fmt multicopy --start 1040 --steps 24000 --lr 3e-4
        --keyed --keyed-mix sample --keyed-ce-trigger 2.5 --keyed-decay-steps 4096
        --cuda-graphs)
python native_reader_capacity_dynamic.py fixed26 "${common[@]}" --seed 211 --copy-only-mix .25
python native_reader_capacity_dynamic.py dynamic "${common[@]}" --seed 211 --recipe36 split --copy-only-mix .25
python native_reader_capacity_dynamic.py fixed26 "${common[@]}" --seed 283 --copy-only-mix-on-key-decay .25
```

283 的短續訓可從原始 36 層 e1040 重跑。從 repo 根目錄執行 `PYTHONPATH=. python scripts/report_diagnostics/repair283.py`。格式評分與報告複評入口位於 `scripts/report_diagnostics/`。

## 24,000 步結果

單欄回憶與 statement 均使用 RTX 4090 複評。閉卷 CE 為訓練中的 keyed 欄位交叉熵，以 nats 計。

| 種子與配方 | 單欄回憶 / 8,192 | Statement / 8,192 | 終點閉卷 CE | 整份全對 / 256 |
|---|---:|---:|---:|---:|
| 211，固定 26 層 | 6,980 | 174 | 6.928 | 0 |
| 211，動態 21↔36 層，模板路由 | 7,888 | 81 | 6.928 | 0 |
| 283，固定 26 層 | 5,744 | 133 | 6.930 | 0 |

三組的母權重 statement 分別為 6,169、7,330 和 5,255/8,192，單欄回憶分別為 6,583、7,624 和 5,445/8,192。三組都停在撤鍵門檻 2.5 以上，因此 283 固定 26 層的純抄值混合尚未啟用。[211 固定 26 層](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/fixed26-long-copy-mix-4090.json) · [211 動態](../results/native-reader/capacity/d192-n40000-s211/report-diagnostics/dynamic-split-long-copy-mix-4090.json) · [283 固定 26 層](../results/native-reader/capacity/d192-n40000-s283/report-diagnostics/fixed26-copy-mix-4090.json)

283 的 36 層停在母權重稽核。準確率和 4090 端到端延遲同時優於固定 26 層的結果目前限於種子 147。
