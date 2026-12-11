# Final Deployment Model｜最終部署模型

本資料夾保存 WildGuard AI 最終選定之 YOLOv11n 八類別物件偵測模型，包含模型權重、訓練參數、效能評估結果及擴充後的資料集。

---

## 1. Model Overview｜模型概述

| Item | Configuration |
|---|---|
| Project | WildGuard AI |
| Model | YOLOv11n |
| Task | Object Detection |
| Classes | 8 Classes |
| Epochs | 100 |
| Dataset Split | 80/20 |
| Cross-Validation | No |
| Model Weight | best.pt |
| Deployment Device | NVIDIA Jetson Orin Nano 8GB |
| Application | Real-Time Wildlife Monitoring |

---

## 2. Dataset Configuration｜資料集配置

本研究將前期 2,200 張影像資料集擴充至 3,600 張，使八個正式偵測類別及背景負樣本皆具有 400 張影像。

| Item | Images |
|---|---:|
| Target Images | 3,200 |
| Background Images | 400 |
| Total Images | 3,600 |
| Training Images（80%，規劃值） | 2,880 |
| Validation Images（20%，驗證紀錄） | 720 |

本模型採用單次 80/20 資料切分方式進行訓練與驗證，不使用五折交叉驗證。

詳細資料集結構、類別分布及標註說明請參考 [Dataset Samples](./dataset_samples/README.md)。

---

## 3. Training Parameters｜模型訓練參數

| Parameter | Value |
|---|---|
| Pretrained Model | yolo11n.pt |
| Epochs | 100 |
| Batch Size | 8 |
| Image Size | 640 × 640 |
| Workers | 2 |
| Device | GPU 0 |
| Optimizer | Auto |
| Initial Learning Rate (lr0) | 0.01 |
| Final Learning Rate Factor (lrf) | 0.01 |
| Momentum | 0.937 |
| Weight Decay | 0.0005 |
| Warmup Epochs | 3 |
| Patience | 100 |
| AMP | True |
| Cosine Learning Rate | True |
| Close Mosaic | 10 |
| Box Loss Gain | 7.5 |
| Classification Loss Gain | 0.75 |
| DFL Loss Gain | 1.5 |
| Seed | 42 |
| Deterministic | True |
| Pretrained | True |

以上參數依據 `args.yaml` 整理。Optimizer 採用 Auto 設定，實際最佳化器及學習率由訓練框架決定。

---

## 4. Model Performance｜模型效能

### 4.1 Overall Performance｜整體模型效能

本模型於驗證集共使用 720 張影像，包含 773 個標註物件，模型效能如下：

| Evaluation Metrics | Result |
|---|---:|
| Precision | **94.6%** |
| Recall | **87.1%** |
| F1-score | **90.7%** |
| mAP50 | **94.3%** |
| mAP50–95 | **76.4%** |

F1-score 由整體 Precision 與 Recall 的調和平均計算取得。

### 4.2 Class-wise Performance｜各類別辨識效能

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Dog | 73 | 86 | 89.5% | 89.5% | 94.8% | 74.5% |
| Cat | 78 | 81 | 96.1% | 91.0% | 95.1% | 77.5% |
| Bear | 83 | 91 | 96.2% | 83.8% | 95.8% | 78.3% |
| Pig | 73 | 106 | 94.5% | 86.8% | 95.4% | 81.9% |
| Monkey | 80 | 108 | 89.6% | 75.0% | 87.3% | 68.4% |
| Person | 77 | 81 | 97.1% | 98.8% | 98.5% | 89.2% |
| Iguana | 81 | 87 | 97.4% | 85.2% | 94.2% | 66.9% |
| Deer | 95 | 133 | 96.6% | 86.5% | 93.5% | 74.1% |
| **All** | **720** | **773** | **94.6%** | **87.1%** | **94.3%** | **76.4%** |

其中，台灣黑熊、人員及綠鬣蜥的 mAP50 分別達到 95.8%、98.5% 及 94.2%，符合本研究主要監測目標的模型選擇需求。

台灣獼猴的 Recall 相對較低，綠鬣蜥的 mAP50–95 仍有改善空間，後續可針對不同場景、姿態及物件定位進行優化。

### 4.3 F1-Confidence Curve

| Metric | Value |
|---|---:|
| Maximum Mean F1-score | 0.91 |
| Optimal Confidence | 0.604 |

模型在 Confidence 為 0.604 時，平均 F1-score 達到 0.91，可作為實際部署時調整推論門檻的參考。

### 4.4 Training Results｜訓練成果

經過 100 Epochs 訓練後，Training Loss 與 Validation Loss 整體呈現下降趨勢，各項模型評估指標逐步提升並趨於穩定。

正規化混淆矩陣顯示，人員與綠鬣蜥具有較佳的類別辨識表現，部分動物類別仍存在混淆情況。

---

## 5. Deployment Selection｜最終部署模型選擇原因

本研究前期針對 YOLOv11n 與 YOLOv11s 進行不同訓練配置、五折交叉驗證及模型效能比較，最終選擇 YOLOv11n 八類別 80/20 模型作為實際部署版本，主要原因如下：

### 5.1 Lightweight Architecture｜輕量化模型

YOLOv11n 相較於 YOLOv11s 具有較少的模型參數及較低的運算需求，較符合 NVIDIA Jetson Orin Nano 8GB 的邊緣運算環境。

### 5.2 Balanced Dataset｜資料集平衡

將資料集由 2,200 張擴充至 3,600 張，使各類別及背景負樣本皆具有 400 張影像，降低類別樣本數量不均衡的情況。

### 5.3 Detection Performance｜辨識效能

最終模型整體 Precision 達到 94.6%、Recall 達到 87.1%、F1-score 達到 90.7%，mAP50 達到 94.3%，具備作為智慧監視器物件偵測模型的評估基礎。

其中，台灣黑熊、人員及綠鬣蜥的 mAP50 均超過 94%，符合本研究主要監測物種及人員辨識的應用方向。

### 5.4 Edge Deployment｜邊緣運算部署

考量智慧監視器需持續進行即時影像辨識，本研究選擇運算需求較低的 YOLOv11n，兼顧模型辨識效能與邊緣運算設備的資源限制。

### 5.5 Conclusion｜最終結論

本研究並非單純以最高模型評估指標作為部署依據，而是綜合考量資料集規模、辨識效能、模型大小、硬體資源及即時監測需求。

最終選擇 **YOLOv11n 8-Class、100 Epochs、Train/Validation 80/20** 作為 WildGuard AI 的部署模型，並應用於 NVIDIA Jetson Orin Nano 邊緣運算設備，提供後端系統進行生態監測、風險評估及即時告警所需的物件偵測結果。
