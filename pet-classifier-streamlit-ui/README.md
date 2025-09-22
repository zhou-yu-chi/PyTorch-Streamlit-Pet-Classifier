# 🐾 寵物分類器 Web UI (使用 Streamlit)

這是一個基於 Web 的互動式應用程式，使用者可以上傳寵物（貓、狗、兔子）的圖片，應用程式將使用預先訓練好的深度學習模型進行分類，並提供相對應的簡易護理建議。

## 功能展示

-   **互動式介面**：透過 Streamlit 打造，提供簡單直觀的操作體驗。
-   **即時圖片上傳與預測**：使用者可從本機上傳圖片，系統會立即顯示預測結果。
-   **信心度顯示**：除了預測類別，還會顯示模型的預測信心分數。
-   **客製化護理建議**：根據辨識出的寵物類別，提供貼心的護理小提示。

![應用程式截圖範例](https://i.imgur.com/your-screenshot-url.png)  ## 專案結構

為了讓應用程式正常運作，請確保你的檔案結構如下：

```
.
├── Pet classification UI.py  # Streamlit 應用程式腳本
└── model_ft.pt             # 預訓練的模型權重檔案
```

## 環境需求

-   Python 3.x
-   Streamlit
-   PyTorch
-   TorchVision
-   Pillow (PIL)

## 安裝指南

1.  **克隆 (Clone) 此儲存庫：**
    ```bash
    git clone [https://github.com/你的使用者名稱/你的儲存庫名稱.git](https://github.com/你的使用者名稱/你的儲存庫名稱.git)
    cd 你的儲存庫名稱
    ```

2.  **確認模型檔案**：
    請確保 `model_ft.pt` 模型權重檔案已經存在於專案的根目錄下。這個檔案是執行預測的核心，不可或缺。

3.  **建立虛擬環境並安裝相依套件：**
    (建議使用虛擬環境)
    ```bash
    # 建立虛擬環境 (可選)
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate

    # 安裝必要套件
    pip install streamlit torch torchvision Pillow
    ```

## 如何執行

1.  **開啟終端機**：
    在你的終端機 (Terminal) 或命令提示字元 (Command Prompt) 中，切換到專案所在的目錄。

2.  **執行 Streamlit 指令**：
    輸入以下指令來啟動應用程式：
    ```bash
    streamlit run "Pet classification UI.py"
    ```

3.  **打開瀏覽器**：
    執行指令後，終端機通常會顯示一個本地網址 (例如 `Local URL: http://localhost:8501`)。請將此網址複製到你的網頁瀏覽器中打開，即可開始使用。

## 客製化調整

-   **修改類別**：若要新增或修改分類的類別，請直接編輯 `Pet classification UI.py` 腳本中的 `class_names` 列表。
-   **修改護理建議**：你可以直接在 `care_recommendation` 字典中，針對每個類別的鍵 (key) 去修改其對應的值 (value)。
-   **更換模型**：如果你有新的模型權重檔，只需替換掉 `model_ft.pt` 檔案即可。**請注意**，如果模型的類別數量或結構有變動，你需要同時修改 `Pet classification UI.py` 腳本中的模型定義部分。