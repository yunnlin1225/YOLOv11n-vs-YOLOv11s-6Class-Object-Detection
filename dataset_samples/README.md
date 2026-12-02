# Dataset Samples｜最終部署模型資料集與標註說明

本資料夾用於保存 WildGuard AI 最終部署模型所使用之 **8-Class（八類別）物件偵測資料集**，包含影像資料（Images）以及對應的 YOLO 格式標註檔（Labels）。

本研究由前期六類別逐步擴充至八類別，並由原先 2,200 張影像進一步擴充至 3,600 張影像，使八個正式偵測類別及背景負樣本皆具有一致的樣本數量。

本資料集專門用於 YOLOv11n 最終部署模型，採用 80% Training、20% Validation 的單次資料切分方式，不採用五折交叉驗證（5-Fold Cross-Validation）。

| Class ID | 類別 | 英文名稱 | 影像數量 | Label 數量 |
|---|---|---|---:|---:|
| 0 | 狗 | Dog | 400 | 400 |
| 1 | 貓 | Cat | 400 | 400 |
| 2 | 台灣黑熊 | Bear | 400 | 400 |
| 3 | 山豬 | Pig | 400 | 400 |
| 4 | 台灣獼猴 | Monkey | 400 | 400 |
| 5 | 人 | Person | 400 | 400 |
| 6 | 綠鬣蜥 | Iguana | 400 | 400 |
| 7 | 台灣水鹿 | Deer | 400 | 400 |
| — | 背景負樣本 | Background | 400 | 400（空白標註檔） |
| **總計** | **8 Classes + Background** | | **3,600** | **3,600** |

最終資料集規劃包含：

- **3,200 張目標影像**
- **400 張背景負樣本**
- **3,600 張影像**
- **3,200 個目標影像 YOLO `.txt` 標註檔**
- **400 個背景空白 `.txt` 標註檔**

> **注意：** Background 並非第九個偵測類別，不設定 Class ID。背景影像對應的 `.txt` 為空白檔案，不包含任何 Bounding Box 標註。

---

## 1. 資料夾結構

為區分前期模型實驗與最終部署模型，本資料集獨立存放於 `Final_Deployment_Model/` 之下，並依八個正式偵測類別及背景負樣本分別整理影像與標註檔。

```text
Final_Deployment_Model/
│
└── dataset_samples/
    │
    ├── images/
    │   ├── bear/
    │   ├── cat/
    │   ├── deer/
    │   ├── dog/
    │   ├── iguana/
    │   ├── monkey/
    │   ├── person/
    │   ├── pig/
    │   └── background/
    │
    ├── labels/
    │   ├── bear/
    │   ├── cat/
    │   ├── deer/
    │   ├── dog/
    │   ├── iguana/
    │   ├── monkey/
    │   ├── person/
    │   ├── pig/
    │   └── background/
    │
    └── README.md
```

其中：

- `images/`：存放八類別影像及背景負樣本。
- `labels/`：存放與影像對應的 YOLO 標註檔。
- `README.md`：說明資料集結構、樣本數量及整理流程。

影像與 Label 之間以相同檔名進行對應，例如：

```text
images/bear/bear_001.jpg
labels/bear/bear_001.txt
```

背景負樣本亦使用相同檔名進行對應，但 Label 內容為空白。

---

## 2. 資料集來源與擴充

本研究以前期 2,200 張影像資料集為基礎，進一步增加樣本數量及影像多樣性。

原始資料集中，台灣黑熊與綠鬣蜥各具有 400 張影像，其餘六個正式偵測類別及背景負樣本各具有 200 張影像。

本次資料集擴充規劃如下：

| Class | Original | Added | Final |
|---|---:|---:|---:|
| Bear | 400 | 0 | 400 |
| Cat | 200 | 200 | 400 |
| Deer | 200 | 200 | 400 |
| Dog | 200 | 200 | 400 |
| Iguana | 400 | 0 | 400 |
| Monkey | 200 | 200 | 400 |
| Person | 200 | 200 | 400 |
| Pig | 200 | 200 | 400 |
| Background | 200 | 200 | 400 |
| **Total** | **2,200** | **1,400** | **3,600** |

透過本次資料擴充，使各類別具有一致的影像數量，降低類別資料量不均衡的情況，並增加不同場景、光線、拍攝角度及背景環境的樣本多樣性。

---

## 3. 確認 Git Repository 狀態

在進行資料整理前，先進入本機已 Clone 的 GitHub Repository。

```bat
cd /d "%USERPROFILE%\Desktop\YOLOv11n-vs-YOLOv11s-6Class-Object-Detection"
```

確認目前 Git 狀態：

```bash
git status
```

同步 GitHub 遠端版本：

```bash
git pull --rebase origin main
```

若顯示：

```text
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

代表目前位於 `main` Branch，且本機工作區沒有尚未提交的變更。

---

## 4. 建立 Images 類別資料夾

於最終部署模型資料夾中建立八個正式偵測類別及背景負樣本的影像資料夾。

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @if not exist "Final_Deployment_Model\dataset_samples\images\%c" mkdir "Final_Deployment_Model\dataset_samples\images\%c"
```

透過類別分層管理，使影像資料具有一致的儲存結構。

---

## 5. 分類並整理影像

將擴充後的影像資料依照類別整理至：

```text
Final_Deployment_Model/dataset_samples/images/
```

若已完成根目錄 `dataset_samples/` 的資料整理，可將既有影像複製至最終部署模型資料夾。

```bat
robocopy "dataset_samples\images" "Final_Deployment_Model\dataset_samples\images" *.jpg *.jpeg *.png /E /XC /XN /XO
```

其中：

- `/E`：包含子資料夾。
- `/XC`：排除已變更的同名檔案。
- `/XN`：排除較新的同名來源檔案。
- `/XO`：排除較舊的同名來源檔案。

此方式可避免覆蓋既有同名影像，並保留原始資料集。

---

## 6. 個別檢查每個類別的影像數量

資料集中可能包含以下影像格式：

```text
.jpg
.jpeg
.png
```

因此檢查時需將不同影像格式納入。

以 Bear 為例：

```bat
dir /a-d /b "Final_Deployment_Model\dataset_samples\images\bear\*.jpg" "Final_Deployment_Model\dataset_samples\images\bear\*.jpeg" "Final_Deployment_Model\dataset_samples\images\bear\*.png" 2>nul | find /c /v ""
```

預期結果為：

```text
400
```

各類別預期影像數量如下：

| Class | Images |
|---|---:|
| Bear | 400 |
| Cat | 400 |
| Deer | 400 |
| Dog | 400 |
| Iguana | 400 |
| Monkey | 400 |
| Person | 400 |
| Pig | 400 |
| Background | 400 |
| **Total** | **3,600** |

---

## 7. 八類影像最終完整性確認

八個正式偵測類別及背景負樣本全部整理完成後，統一檢查所有類別的影像數量。

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @(echo ===== %c ===== & dir /a-d /b "Final_Deployment_Model\dataset_samples\images\%c\*.jpg" "Final_Deployment_Model\dataset_samples\images\%c\*.jpeg" "Final_Deployment_Model\dataset_samples\images\%c\*.png" 2>nul | find /c /v "")
```

預期結果：

```text
===== bear =====
400
===== cat =====
400
===== deer =====
400
===== dog =====
400
===== iguana =====
400
===== monkey =====
400
===== person =====
400
===== pig =====
400
===== background =====
400
```

最終影像資料集規模：

```text
8 Classes = 3,200 Images
Background = 400 Images

Total = 3,600 Images
```

---

## 8. 建立 Labels 類別資料夾

使用與 Images 相同的類別結構建立 Labels 資料夾。

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @if not exist "Final_Deployment_Model\dataset_samples\labels\%c" mkdir "Final_Deployment_Model\dataset_samples\labels\%c"
```

背景負樣本的 Label 檔案不包含任何物件標註，應保持空白。

---

## 9. 分類並整理 YOLO Labels

將擴充後的 YOLO 標註檔依照類別整理至：

```text
Final_Deployment_Model/dataset_samples/labels/
```

每個標註檔皆為 `.txt` 格式。

若已完成根目錄 `dataset_samples/` 的標註資料整理，可使用以下指令複製：

```bat
robocopy "dataset_samples\labels" "Final_Deployment_Model\dataset_samples\labels" *.txt /E /XC /XN /XO
```

影像與標註檔應使用相同的檔名，並分別存放於對應的類別資料夾中。

背景負樣本則使用對應的空白 `.txt` 檔案，不包含任何 Class ID 或 Bounding Box 資訊。

---

## 10. 個別檢查每個類別的 Label 數量

每完成一個類別的標註資料整理後，確認 `.txt` 檔案數量是否符合預期。

以 Bear 為例：

```bat
dir /a-d /b "Final_Deployment_Model\dataset_samples\labels\bear\*.txt" | find /c /v ""
```

預期結果為：

```text
400
```

各類別預期 Label 數量如下：

| Class | Labels |
|---|---:|
| Bear | 400 |
| Cat | 400 |
| Deer | 400 |
| Dog | 400 |
| Iguana | 400 |
| Monkey | 400 |
| Person | 400 |
| Pig | 400 |
| Background | 400 |
| **Total** | **3,600** |

---

## 11. 八類 Labels 最終完整性確認

八個正式偵測類別及背景負樣本全部完成後，統一檢查所有 `.txt` 標註檔。

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @(echo ===== %c ===== & dir /a-d /b "Final_Deployment_Model\dataset_samples\labels\%c\*.txt" 2>nul | find /c /v "")
```

預期結果：

```text
===== bear =====
400
===== cat =====
400
===== deer =====
400
===== dog =====
400
===== iguana =====
400
===== monkey =====
400
===== person =====
400
===== pig =====
400
===== background =====
400
```

最終標註資料集規模：

```text
8 Classes = 3,200 Target Labels
Background = 400 Empty Labels

Total = 3,600 Label Files
```

---

## 12. Git Commit 與 Push 流程

完成最終部署模型資料集整理後，先確認 Git 檔案變更狀態。

```bash
git status --short
```

將最終部署模型資料集加入 Git：

```bash
git add Final_Deployment_Model/dataset_samples/
```

確認暫存內容：

```bash
git diff --cached --stat
```

建立 Commit：

```bash
git commit -m "Add 3600 dataset samples for final YOLOv11n deployment model"
```

同步 GitHub 遠端版本：

```bash
git pull --rebase origin main
```

推送至 GitHub：

```bash
git push origin main
```

透過 Git 版本管理，可保留最終部署模型資料集的整理與更新紀錄，並與前期模型實驗資料進行區分。

---

## 13. Git 遠端版本衝突處理

若 GitHub Repository 在本機 Push 前已經存在新的 Commit，可能出現：

```text
! [rejected] main -> main (fetch first)
```

以及：

```text
Updates were rejected because the remote contains work that you do not have locally.
```

此情況代表 GitHub 遠端 Repository 有較新的內容，本機需先同步遠端版本。

使用：

```bash
git pull --rebase origin main
```

將遠端最新 Commit 整合至本機後，再次執行：

```bash
git push origin main
```

使用 `rebase` 可以在保留遠端最新內容的同時，將本機尚未推送的 Commit 接續於最新版本之後，使 Commit History 維持較清楚的線性結構。

若發生檔案衝突，需先解決衝突並完成 rebase，才能繼續 Push。

---

## 14. 最終資料完整性確認與資料集切分

最終部署模型資料集規劃如下：

| Class | Images | Labels |
|---|---:|---:|
| Bear | 400 | 400 |
| Cat | 400 | 400 |
| Deer | 400 | 400 |
| Dog | 400 | 400 |
| Iguana | 400 | 400 |
| Monkey | 400 | 400 |
| Person | 400 | 400 |
| Pig | 400 | 400 |
| Background | 400 | 400 |
| **Total** | **3,600** | **3,600** |

最終資料集規模：

```text
8 Classes
3,200 Target Images
400 Background Images

3,600 Total Images
3,600 YOLO Label Files
```

### 14.1 Dataset Split｜資料集切分

最終部署模型採用 80% Training、20% Validation 的單次資料切分方式，不使用五折交叉驗證。

若各類別均依照 80/20 比例進行切分，預計配置如下：

| Class | Total | Training (80%) | Validation (20%) |
|---|---:|---:|---:|
| Bear | 400 | 320 | 80 |
| Cat | 400 | 320 | 80 |
| Deer | 400 | 320 | 80 |
| Dog | 400 | 320 | 80 |
| Iguana | 400 | 320 | 80 |
| Monkey | 400 | 320 | 80 |
| Person | 400 | 320 | 80 |
| Pig | 400 | 320 | 80 |
| Background | 400 | 320 | 80 |
| **Total** | **3,600** | **2,880** | **720** |

```text
Dataset Split: 80/20
Training Images: 2,880
Validation Images: 720
Total Images: 3,600
Cross-Validation: No
```

以上為預計切分配置，實際數量以模型訓練時使用的資料集為準。

### 14.2 GitHub 遠端資料完整性確認

同步 GitHub 遠端資訊：

```bash
git fetch origin
```

檢查遠端 Images 數量：

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @(echo ===== %c ===== & git ls-tree -r --name-only origin/main -- "Final_Deployment_Model/dataset_samples/images/%c/" | findstr /i /r /c:"\.jpg$" /c:"\.jpeg$" /c:"\.png$" | find /c /v "")
```

檢查遠端 Labels 數量：

```bat
for %c in (bear cat deer dog iguana monkey person pig background) do @(echo ===== %c ===== & git ls-tree -r --name-only origin/main -- "Final_Deployment_Model/dataset_samples/labels/%c/" | findstr /i /r /c:"\.txt$" | find /c /v "")
```

各類別預期皆為 400 張影像及 400 個標註檔。

數量確認一致後，仍需檢查影像與 Label 的檔名配對、標註內容及背景空白標註檔，確保資料集完整性。

---

## 15. YOLO Label 格式說明

本研究使用 YOLO Object Detection 標註格式，每一張目標影像皆具有對應的 `.txt` 檔案。

基本格式如下：

```text
class_id x_center y_center width height
```

其中：

| 欄位 | 說明 |
|---|---|
| `class_id` | 目標類別編號 |
| `x_center` | Bounding Box 中心點 X 座標 |
| `y_center` | Bounding Box 中心點 Y 座標 |
| `width` | Bounding Box 寬度 |
| `height` | Bounding Box 高度 |

座標值皆經過正規化處理，數值範圍介於 `0` 至 `1`。

本研究最終八類別編號為：

| Class ID | Class |
|---:|---|
| 0 | Dog |
| 1 | Cat |
| 2 | Bear |
| 3 | Pig |
| 4 | Monkey |
| 5 | Person |
| 6 | Iguana |
| 7 | Deer |

背景負樣本不設定 Class ID，對應的 YOLO `.txt` 檔案為空白，不包含任何物件標註資訊。

---

## 16. 資料整理目的與最終部署應用

本資料夾除了保存 WildGuard AI 最終部署模型所使用的影像與 YOLO Labels，也透過明確的資料夾結構與 Git Commit 紀錄，呈現完整的資料管理流程。

透過八類別及背景負樣本的分層管理，可以：

- 維持各類別影像數量的一致性。
- 增加訓練資料的多樣性。
- 降低類別資料量不均衡的情況。
- 快速比對影像與 Label。
- 降低資料遺漏或分類錯誤的可能性。
- 保留資料集擴充與更新歷程。
- 區分前期模型實驗與最終部署模型。
- 提升研究專案的可讀性與可重現性。
- 提供後續模型訓練、驗證及邊緣運算部署的資料基礎。

本研究由前期六類別資料集逐步擴充至八類別，並由原先 2,200 張影像進一步擴充至 **3,200 張目標影像及 400 張背景負樣本，共計 3,600 張影像**。

最終部署模型配置如下：

| Item | Configuration |
|---|---|
| Project | WildGuard AI |
| Model | YOLOv11n |
| Task | Object Detection |
| Detection Classes | 8 Classes |
| Dataset Size | 3,600 Images |
| Target Images | 3,200 |
| Background Images | 400 |
| Dataset Split | 80/20 |
| Training Ratio | 80% |
| Validation Ratio | 20% |
| Cross-Validation | No |
| Deployment Device | NVIDIA Jetson Orin Nano |
| Model Purpose | Final Deployment |

本資料集作為 **YOLOv11n 八類別最終部署模型**的訓練與驗證資料基礎，採用非五折交叉驗證之 80/20 資料切分方式，並以 NVIDIA Jetson Orin Nano 作為 WildGuard AI 的邊緣運算部署設備。

前期 YOLOv11n 與 YOLOv11s 的模型實驗、五折交叉驗證及效能比較成果，則與本最終部署模型分開管理。

透過獨立的最終部署模型資料夾，可明確區分研究實驗成果與實際系統部署成果，並作為後續智慧監視器即時物件偵測、生態監測及風險決策分析的基礎。
