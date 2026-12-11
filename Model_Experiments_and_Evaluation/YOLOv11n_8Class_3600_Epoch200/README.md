# YOLOv11n 8-Class 3600 Epoch200｜模型比較實驗

本資料夾保存 WildGuard AI 使用 3,600 張影像進行 YOLOv11n 八類別、200 Epochs 訓練之模型實驗成果，包含模型權重、訓練參數及效能評估結果。

本實驗主要探討不同訓練輪次對模型辨識效能的影響，並與最終部署使用的 100 Epochs 模型進行比較。

---

## 1. Model Overview｜模型概述

| Item | Configuration |
|---|---|
| Project | WildGuard AI |
| Model | YOLOv11n |
| Task | Object Detection |
| Classes | 8 Classes |
| Epochs | 200 |
| Dataset Split | 80/20 |
| Cross-Validation | No |
| Model Weight | best.pt |
| Model Purpose | Model Comparison and Evaluation |
| Deployment Status | Not Selected |

---

## 2. Dataset Configuration｜資料集配置

本實驗與 100 Epochs 模型採用相同的 3,600 張資料集配置，八個正式偵測類別及背景負樣本各包含 400 張影像。

| Item | Images |
|---|---:|
| Target Images | 3,200 |
| Background Images | 400 |
| Total Images | 3,600 |
| Training Images（80%，規劃值） | 2,880 |
| Validation Images（20%，驗證紀錄） | 720 |

本模型採用單次 80/20 資料切分方式進行訓練與驗證，不使用五折交叉驗證。

詳細資料集結構、類別分布及標註說明請參考 [Dataset Samples](../../Final_Deployment_Model/dataset_samples/README.md)。

---

## 3. Training Parameters｜模型訓練參數

| Parameter | Value |
|---|---|
| Pretrained Model | yolo11n.pt |
| Epochs | 200 |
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

與 100 Epochs 模型相比，除訓練輪次及資料與輸出路徑之外，其餘參數設定皆一致，以觀察增加訓練輪次對模型效能的影響。

---

## 4. Model Performance｜模型效能

### 4.1 Overall Performance｜整體模型效能

本模型於驗證集共使用 720 張影像，包含 773 個標註物件，模型效能如下：

| Evaluation Metrics | Result |
|---|---:|
| Precision | **94.4%** |
| Recall | **87.6%** |
| F1-score | **90.9%** |
| mAP50 | **94.1%** |
| mAP50–95 | **76.0%** |

F1-score 由整體 Precision 與 Recall 的調和平均計算取得。

### 4.2 Class-wise Performance｜各類別辨識效能

| Class | Images | Instances | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Dog | 73 | 86 | 87.3% | 87.8% | 93.3% | 71.9% |
| Cat | 78 | 81 | 96.0% | 89.1% | 97.1% | 78.6% |
| Bear | 83 | 91 | 97.6% | 87.8% | 95.1% | 78.7% |
| Pig | 73 | 106 | 92.0% | 87.3% | 93.7% | 79.0% |
| Monkey | 80 | 108 | 90.9% | 77.8% | 87.5% | 68.9% |
| Person | 77 | 81 | 97.6% | 98.5% | 99.2% | 89.8% |
| Iguana | 81 | 87 | 100.0% | 87.2% | 93.4% | 66.5% |
| Deer | 95 | 133 | 94.2% | 85.0% | 93.6% | 74.8% |
| **All** | **720** | **773** | **94.4%** | **87.6%** | **94.1%** | **76.0%** |

其中，人員的 mAP50 達到 99.2%，台灣黑熊的 Precision 達到 97.6%，綠鬣蜥的 Precision 則達到 100.0%。

相較於 100 Epochs 模型，台灣黑熊的 Recall 由 83.8% 提升至 87.8%，台灣獼猴的 Recall 亦由 75.0% 提升至 77.8%。

然而，部分類別的 mAP50 與 mAP50–95 並未隨著訓練輪次增加而提升，顯示延長訓練時間不一定能全面改善模型效能。

### 4.3 F1-Confidence Curve

| Metric | Value |
|---|---:|
| Maximum Mean F1-score | 0.91 |
| Optimal Confidence | 0.577 |

模型在 Confidence 為 0.577 時，平均 F1-score 達到 0.91，與 100 Epochs 模型的最高平均 F1-score 相近。

### 4.4 Training Results｜訓練成果

經過 200 Epochs 訓練後，Training Loss 整體呈現下降趨勢，各項模型評估指標於訓練中後期逐漸趨於穩定。

依據 `results.csv`，第 139 Epoch 的 mAP50–95 達到本次訓練紀錄中的最高值。

| Evaluation Metrics | Epoch 139 | Epoch 200 |
|---|---:|---:|
| Precision | 93.98% | 94.12% |
| Recall | 88.02% | 86.85% |
| mAP50 | 94.09% | 92.38% |
| mAP50–95 | 76.08% | 74.22% |

訓練後期部分 Validation Loss 出現回升情況，且第 200 Epoch 的 mAP50 與 mAP50–95 低於第 139 Epoch，呈現可能過擬合的跡象。

正規化混淆矩陣顯示，Dog、Bear、Pig 及 Monkey 的對角線比例相較於 100 Epochs 模型有所提升，但 Person 與 Iguana 的對角線比例略有下降。

整體而言，增加訓練輪次對不同類別具有不同程度的影響，並未使所有評估指標同步提升。

---

## 5. Model Comparison and Conclusion｜模型比較與結論

### 5.1 Overall Model Comparison｜整體模型比較

| Evaluation Metrics | 100 Epochs | 200 Epochs |
|---|---:|---:|
| Model | YOLOv11n | YOLOv11n |
| Dataset Size | 3,600 | 3,600 |
| Dataset Split | 80/20 | 80/20 |
| Batch Size | 8 | 8 |
| Image Size | 640 | 640 |
| Precision | **94.6%** | 94.4% |
| Recall | 87.1% | **87.6%** |
| F1-score | 90.7% | **90.9%** |
| mAP50 | **94.3%** | 94.1% |
| mAP50–95 | **76.4%** | 76.0% |
| Maximum Mean F1-score | 0.91 | 0.91 |
| Optimal Confidence | 0.604 | 0.577 |
| Deployment Status | **Selected** | Not Selected |

### 5.2 Performance Analysis｜效能分析

200 Epochs 模型相較於 100 Epochs 模型：

- Precision 下降 0.2 個百分點。
- Recall 提升 0.5 個百分點。
- F1-score 提升約 0.2 個百分點。
- mAP50 下降 0.2 個百分點。
- mAP50–95 下降 0.4 個百分點。
- 最高平均 F1-score 皆約為 0.91。

由比較結果可知，增加訓練輪次雖然能改善部分類別的 Recall，但整體 Precision 與 mAP 並未同步提升，兩個模型的整體效能差距亦相對有限。

### 5.3 Final Model Selection｜最終模型選擇

本研究最終選擇 100 Epochs 模型作為 WildGuard AI 的實際部署版本，主要原因如下：

- 100 Epochs 模型具有略高的整體 Precision、mAP50 及 mAP50–95。
- 兩個模型的最高平均 F1-score 皆約為 0.91。
- 增加訓練輪次未帶來一致的模型效能提升。
- 200 Epochs 模型於訓練後期呈現可能過擬合的跡象。
- 100 Epochs 模型以較少的訓練輪次取得相近的整體辨識效能，具有較佳的訓練成本效益。

### 5.4 Conclusion｜實驗結論

本實驗結果顯示，增加模型訓練輪次不一定能有效提升整體辨識效能。

綜合考量模型驗證結果、訓練收斂情況及訓練成本，本研究最終選擇 **YOLOv11n 8-Class、100 Epochs、Train/Validation 80/20** 作為 WildGuard AI 的最終部署模型。

200 Epochs 模型則保留作為模型效能比較與訓練輪次分析之研究成果，不作為最終部署版本。

最終部署模型相關資訊請參考 [Final Deployment Model](../../Final_Deployment_Model/README.md)。
