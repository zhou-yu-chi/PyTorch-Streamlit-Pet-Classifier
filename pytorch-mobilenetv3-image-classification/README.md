# 使用 PyTorch 和 MobileNetV3-Small 進行圖片分類

這個專案展示如何使用 PyTorch 框架來訓練一個修改過的 MobileNetV3-Small 模型，並將其應用於圖片分類任務。整個流程包含資料預處理、模型訓練、儲存最佳模型，以及對新的圖片進行預測。

## 專案特色

-   **模型**：使用 PyTorch 內建的預訓練 MobileNetV3-Small 模型，並客製化最後一層分類器以符合特定任務。
-   **訓練流程**：包含完整的訓練 (training) 與驗證 (validation) 循環。訓練過程中會自動儲存驗證準確率最高的模型權重。
-   **資料增強**：對訓練集進行隨機裁切、翻轉等資料增強 (Data Augmentation) 操作，以提升模型泛化能力。
-   **優化器與排程器**：使用帶有動量 (Momentum) 的隨機梯度下降法 (SGD) 作為優化器，並搭配 `StepLR` 學習率排程器動態調整學習率。
-   **預測功能**：腳本在訓練完成後，會自動載入表現最好的模型，對指定資料夾中的圖片進行預測，並將附有預測標籤的圖片儲存下來。

## 專案結構

請確保你的資料夾結構如下，腳本才能正確讀取資料：

```
.
├── mobilenet_v3_small-SGD-10.py  # 主要的 Python 執行腳本
├── data/                         # 存放所有圖片資料的根目錄
│   ├── train/                    # 訓練圖片 (每個子資料夾代表一個類別)
│   │   ├── class_A/
│   │   └── class_B/
│   ├── test/                     # 驗證圖片 (結構同 train)
│   │   ├── class_A/
│   │   └── class_B/
│   └── predict/                  # 存放要進行預測的圖片
└── prediction_results/           # 腳本執行後會自動產生，用來存放預測結果圖
```

## 環境需求

-   Python 3.x
-   PyTorch
-   TorchVision
-   NumPy
-   Pillow (PIL)
-   Matplotlib

## 安裝指南

1.  **克隆 (Clone) 此儲存庫：**
    ```bash
    git clone [https://github.com/你的使用者名稱/你的儲存庫名稱.git](https://github.com/你的使用者名稱/你的儲存庫名稱.git)
    cd 你的儲存庫名稱
    ```

2.  **建立虛擬環境並安裝相依套件：**
    (建議使用虛擬環境以避免套件版本衝突)
    ```bash
    # 建立虛擬環境 (可選)
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate

    # 安裝必要套件
    pip install torch torchvision numpy Pillow matplotlib
    ```

## 如何使用

### 1. 準備資料

-   將你的**訓練圖片**放入 `data/train/` 路徑下，並為每個類別建立一個子資料夾。
-   將你的**驗證圖片**放入 `data/test/` 路徑下，結構與 `train` 資料夾相同。
-   將你想要**預測的圖片**直接放入 `data/predict/` 資料夾中。

### 2. 執行腳本

打開你的終端機 (Terminal) 或命令提示字元 (Command Prompt)，執行以下指令：

```bash
python mobilenet_v3_small-SGD-10.py
```

腳本將會自動執行以下步驟：
1.  載入 `train` 和 `test` 資料集。
2.  開始訓練模型 (預設為 10 個 Epochs)。
3.  每個 Epoch 結束後，印出訓練和驗證的 Loss 與 Accuracy。
4.  訓練結束後，將驗證準確率最高的模型權重儲存為 `model_ft.pt`。
5.  載入儲存的 `model_ft.pt` 模型，對 `data/predict` 資料夾中的圖片進行預測。
6.  將標註了預測結果的圖片儲存到 `prediction_results` 資料夾中。

### 客製化調整

你可以在 `mobilenet_v3_small-SGD-10.py` 腳本中輕鬆調整以下參數：

-   **訓練週期 (Epochs)**：修改 `train_model` 函數呼叫時的 `num_epochs` 參數。
-   **批次大小 (Batch Size)**：修改 `dataloaders` 中的 `batch_size` 參數，需注意顯示卡記憶體是否足夠。
-   **學習率 (Learning Rate)**：修改 `optim.SGD` 中的 `lr` 參數。
-   **預測圖片數量**：修改 `max_predict` 變數來決定要預測幾張圖片。