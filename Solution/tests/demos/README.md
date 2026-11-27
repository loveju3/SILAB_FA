# 試跑小程式（demos）

每支程式對應面試準備文件「一、專案技術與設計重點」的一段，用 history 的一筆真實工單，印出能說明該段重點的 log。這些不是單元測試（檔名不是 `test_*.py`，`unittest discover` 不會執行它們）。

| 程式 | 對應段落 | 需要的資產 | 約略耗時 |
|---|---|---|---|
| `demo_01_division.py` | 1. 分工原則 | C-FT（沒有時改用方案 A） | 5 秒 |
| `demo_02_baseline.py` | 2. 拆解 baseline | 無 | 1 秒 |
| `demo_03_pipeline.py` | 3. 共用管線 | 無（`--method bge-finetuned` 需要 C-FT） | 1 秒 |
| `demo_04_classifiers.py` | 4. 模型選型 | TF-IDF 模型、C-FT；C-LR／C-SVC 需要固定 BGE encoder，沒有就略過 | 10 秒 |
| `demo_05_split.py` | 5. 資料紀律 | C-FT 的 `model.json`（用來核對切分） | 1 秒 |
| `demo_06_timing.py` | 6. 量測 | C-FT | 15 秒 |
| `demo_07_agent.py` | 7. Agent | 無；`--llm` 需要 `install.py --with-agent` | 1 秒／加 `--llm` 約 15 秒 |
| `demo_08_evals.py` | 8. 評測設計 | 無；`--llm` 同上 | 1 秒／加 `--llm` 約 15 秒 |

也可以在輔助工具 UI（`python3 helper_tool/ui_server.py`）的「設計試跑」分頁執行，結果依段落分區顯示。

```bash
.venv/bin/python Solution/tests/demos/demo_03_pipeline.py              # 自動挑一筆代表性工單
.venv/bin/python Solution/tests/demos/demo_03_pipeline.py --ticket T00040
```

- 只讀 `data/history.jsonl`；`--history` 指到檔名含 dev 的路徑會直接拒絕（[AGENTS.md](../../../AGENTS.md)）。
- 標準答案只拿來對照顯示，不會進入算法。
- log 會印出 history 原文。原文只能留在本機，貼進任何要提交或分享的文件前，請先拿掉。
- C-FT 是用 history 前 70% 訓練的；在訓練段工單上判對，不代表泛化能力（`demo_04` 會標明工單屬於哪一段）。
