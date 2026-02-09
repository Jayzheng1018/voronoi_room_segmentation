# Voronoi Room Segmentation 比對筆記

> 目的：針對目前 `voronoi_segmentation.py` 的實作，整理出已涵蓋的論文/參考實作步驟，以及仍需對照確認的點。
> 
> 注意：此環境目前無法連線下載論文 PDF 與 GitHub 參考實作（外部連線 403），因此「是否符合」只能先依你提供的程式碼內容整理出**對照清單**，後續仍需你在本機以論文與 `ipa_room_segmentation` 原始碼逐項核對。

## 外部連線嘗試（失敗）

以下為嘗試取得外部來源的指令（皆回報 403 連線拒絕），供你確認環境限制：

- `curl -L -o /tmp/voronoi_paper.pdf https://publica-rest.fraunhofer.de/server/api/core/bitstreams/64c0cb3e-af64-469e-b52c-484cd0e8b38f/content`
- `git clone --branch noetic_dev --depth 1 https://github.com/ipa320/ipa_coverage_planning.git /tmp/ipa_coverage_planning`


## 已涵蓋的主要流程（依程式碼顯示）

- **建立廣義 Voronoi 圖**：使用 OpenCV `Subdiv2D` 對輪廓點建立 Voronoi facets，再將有效 Voronoi 線段畫在自由空間中。對應到流程的「建立 GVD」與「僅保留可行區域內的 Voronoi 邊」。【F:voronoi_segmentation.py†L156-L218】
- **剪枝（移除短枝）**：以 8-connected 鄰接數進行 leaf removal，保留分岔節點，反覆刪除鄰居 <=1 的骨架點。對應到流程的「Voronoi pruning」。【F:voronoi_segmentation.py†L237-L288】
- **關鍵點偵測**：在 Voronoi 骨架上，以距離圖做動態鄰域搜尋，找區域內距離障礙物最小的點作為 critical point。對應到「critical point = 距離圖的局部極小」。【F:voronoi_segmentation.py†L290-L350】
- **Critical line 繪製與角度過濾**：對每個 critical point 找到兩個最近輪廓點、計算向量角度，角度太小（牆角）則不畫；另外加入 critical points 之間距離過近的過濾。對應到「doorway vs corner 的角度過濾」。【F:voronoi_segmentation.py†L352-L445】
- **區域填色/成長**：先以輪廓填色，再用 wavefront（shift/roll）向外擴散到未分配像素。對應到「region growing / flood fill」。【F:voronoi_segmentation.py†L447-L518】
- **房間合併規則**：實作多個條件（死胡同、雜訊、內部碎片、共享邊界、家具破碎等），並在最後做小區域清理。對應到「merge rooms」多條件合併策略。 【F:voronoi_segmentation.py†L520-L646】

## 需要你對照原論文/參考實作的關鍵細節

以下項目在程式中有實作，但**數值或判準是否與論文/ipa_room_segmentation 一致，需要你核對**：

1. **Voronoi 建立方式**：程式採用 `Subdiv2D`+輪廓點插入，而論文/原始碼可能使用障礙物距離轉換與 skeletonization（或其他 GVD 生成方式）。需確認是否允許此替代方案。 【F:voronoi_segmentation.py†L156-L218】
2. **剪枝策略**：目前為固定 50 次 leaf removal，未見「以距離/分支長度」判斷是否短枝；若原實作有長度閾值或 graph-based pruning，需補上。 【F:voronoi_segmentation.py†L237-L288】
3. **critical point 鄰域與極小判準**：目前以 `neighborhood_index // distance` 形成動態範圍，並以距離圖最小值作 critical point；需核對原論文是否使用特定半徑或圖論定義。 【F:voronoi_segmentation.py†L290-L350】
4. **critical line 過濾門檻**：目前用最小角度 `min_angle_for_critical_line=100°`，並以 critical point 之間距離做去重；若論文有門寬（door width）或障礙距離門檻，需要補齊。 【F:voronoi_segmentation.py†L352-L445】
5. **合併門檻與比例**：程式內含多條合併規則（% border, wall ratio, area thresholds），但這些數值需對照論文/原始碼的最終版本。 【F:voronoi_segmentation.py†L520-L646】
6. **輸入/輸出假設**：此程式假設輸入為 0/255 的 binary map，且以 `map_resolution` 做面積換算；若論文/原始碼有 occupancy grid 的不同值域、未知區域處理或前處理步驟，需確認是否一致。 【F:voronoi_segmentation.py†L118-L152】【F:voronoi_segmentation.py†L705-L753】

## 小結（目前可下的結論）

- **流程層級**：你的程式流程與論文/原始碼常見的「GVD → 剪枝 → critical points/lines → region growing → merge」結構一致。 【F:voronoi_segmentation.py†L1-L118】【F:voronoi_segmentation.py†L118-L152】
- **是否完全符合**：由於無法存取論文/原始碼，目前**無法直接確認「數值門檻」與「GVD/剪枝細節」是否完全一致**；建議你在本機開啟論文與 `ipa_room_segmentation` 原始碼逐項比對上面的清單。
