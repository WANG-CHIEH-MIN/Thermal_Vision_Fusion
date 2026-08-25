# Edge AI Dual-Sensor Thermal Vision Fusion System
> 基於 RK3576 邊緣運算平台的 RGB 與紅外線 (IR) 雙光感測器動態融合系統

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![RKNN](https://img.shields.io/badge/RKNN-Toolkit2-green.svg)
![Hardware](https://img.shields.io/badge/Hardware-RK3576-orange.svg)
![Status](https://img.shields.io/badge/Status-Completed-success.svg)

## 專案簡介 (Overview)
本專案為針對工業安全與火災預警場景開發的**邊緣運算多感測器融合系統**。透過結合 1080p RGB 超廣角鏡頭與 80x62 熱成像感測陣列，在低功耗的 RK3576 開發板上實現了即時的 AI 視覺辨識與溫度異常交叉驗證。

系統解決了異質鏡頭間的物理視差與形變問題，並透過模型量化技術大幅提升邊緣設備的推論幀率 (FPS)，實現真正的即時 (Real-time) 雙重警報。

---

## 核心技術亮點 (Key Features)

### 1. 動態交集碰撞融合演算法 (Dynamic Intersection Fusion)
捨棄傳統死板的矩陣扭曲，首創「視覺與熱感交集驗證」。先算出經過物理補償的純熱感框，再與 YOLO 視覺框進行重疊度 (Overlap) 計算。完美解決極端距離下，因火苗大小不同導致的硬體物理視差，大幅降低漏報率。

### 2. 物理光學補償與全域裁切 (Optical Calibration & Global ROI)
*   **全域裁切：** 透過 4 點標定找出熱像儀在 RGB 119.8 度廣角鏡頭中的絕對落點，第一時間進行畫面裁切，徹底消除邊緣非線性扭曲。
*   **熱力學與仰角補償：** 引入 `Y_SHIFT` 與 `PADDING` 機制，精準抵銷熱像儀安裝於下方的仰視落差，並提前預判火焰熱對流的向上擴散特性。

### 3. 多執行緒非同步感測 (Asynchronous Sensor Polling)
將 UART 序列埠的熱成像資料讀取獨立為背景 `Worker Thread`，確保主程式的影像推論與 I/O 不被感測器低更新率拖垮，保障整體系統 FPS。

---

## 模型轉換與量化工作流 (Model Workflow)

為了將模型高效部署至 RK3576 平台的 NPU，本專案建立了一套標準化的跨平台編譯流程：

1. **環境建置：** 由於 Rockchip 官方編譯鏈在 Linux 下支援度最完整，開發過程採用 Windows `WSL2 (Ubuntu)` 建立無縫的交叉編譯環境。
2. **前置修改：** 轉換前修改 Darknet 的 `.cfg` 檔，保留核心架構、激活函數與 Anchors，並將 Inference Batch Size 強制設為 1，以符合邊緣設備記憶體限制。
3. **格式中繼：** 利用官方的 [`rknn_model_zoo`](https://github.com/airockchip/rknn_model_zoo) 倉庫，將自定義訓練的 `.weights` 轉換為業界標準的 `.onnx` 運算圖，以進行圖優化。
4. **INT8 量化編譯：** 透過 `rknn-toolkit2` 將 `.onnx` 編譯為最終的 `.rknn` 格式，並執行 `FP16 -> INT8` 量化。
   * *成果：* 推論 FPS 提升高達 50%，且標註框一致率與重疊度 (IoU) 維持在 90% 以上，達成效能與精度的完美平衡。

---

## 關於模型檔案與企業 IP 聲明

> **Notice:** 本 Repository 僅開源系統整合架構、影像前處理、感測器融合演算法與環境監測模組。

專案中原始的 YOLOv4-tiny 訓練權重 (`.weights`)、設定檔 (`.cfg`) 以及編譯完成的 NPU 模型檔 (`.rknn`) 屬原公司 (VIA) 之智慧財產權 (Intellectual Property)，故**不包含**於此公開庫中。

### 外部開發者替代方案 (How to replicate)
若您希望在自己的 RK 開發板上運行此融合系統，可透過以下步驟建立替代模型：
1. 前往 Rockchip 官方 [rknn_model_zoo](https://github.com/airockchip/rknn_model_zoo) 下載開源的 YOLOv4-tiny COCO 預訓練權重。
2. 參考官方文件，使用 `rknn-toolkit2` 將開源權重轉出 `.rknn` 模型。
3. 將轉出的模型放置於專案根目錄，並修改 `main.py` 中的 `RKNN_MODEL` 變數路徑即可正常驅動視覺推論功能。

---

## 檔案結構 (Repository Structure)

*   `main.py` : 系統主程式 (負責影像推論、感測器融合、動態補償)。
*   `calibrate_fusion.py` : 雙光鏡頭物理視差與 FOV 校正工具。
*   `env_monitor.py` : 戶外純熱感環境觀測儀 (動態基準溫度計算)。
