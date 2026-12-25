# 使用 GPU 加速之 Stable Fluids 與 Vorticity Confinement 實現即時互動式 2D 煙霧模擬

**組員：** 315554051 邱顯成、315551187 洪翊豪

## 1. 目標與動機

上升的煙霧、旋轉的渦流等流體現象，是電腦動畫與視覺特效中不可或缺的視覺元素。然而，以數值方法求解 incompressible Navier-Stokes equations 的運算成本極高，往往迫使傳統 CPU 原型只能在離線狀態下執行，或受限於極低的網格解析度。

本專題的主要目標，是在 Python 中實作高解析度、即時互動式的 2D Eulerian 煙霧模擬器，採用 **Taichi Lang** 進行 GPU 平行物理運算，並以 **Taichi UI** 負責互動顯示與使用者輸入。從基礎 CPU 原型出發，我們目標在高密度網格（$256 \times 256$ 至 $512 \times 512$）上達成流暢的 60 FPS 模擬，同時結合 **Vorticity Confinement** 與 thermal buoyancy 以保留細微尺度的旋轉細節。使用者將可注入煙霧密度、透過滑鼠拖曳施加具方向性的動量，並動態調整物理參數。

## 2. 相關研究與背景

本專題建立於 **Stam (1999)** 提出的經典論文  **Stable Fluids** 之上，該論文結合了 Semi-Lagrangian advection、implicit diffusion 與 Helmholtz-Hodge velocity projection，在大時間步長下仍能達成 unconditional stability。雖然具備穩定性，但一階 Semi-Lagrangian interpolation 會引入顯著的 numerical dissipation，導致小尺度渦旋隨時間逐漸衰減。

為抵銷煙霧動畫中的人為平滑效應，**Fedkiw et al. (2001)** 將 **Vorticity Confinement** 引入電腦圖學領域，在 curl magnitude 較高的區域重新注入局部旋轉力。在運算架構方面，**Hu et al. (2019)** 開發了嵌入於 Python 中的 domain-specific language——**Taichi**，可將 data-oriented kernels 直接編譯至 GPU 後端（CUDA/Vulkan），無需撰寫底層 C++ shader 管線即可消除 Python 迴圈的效能開銷。

## 3. 提案方法、展示腳本與工具

### 3.1 數學模型與模擬管線

我們在均勻的 2D collocated grid 上，使用 incompressible Navier-Stokes equations 對速度 $\mathbf{u} = (u, v)$、壓力 $p$ 以及純量煙霧密度 $\rho$ 進行煙霧演化建模：

$$\frac{\partial \mathbf{u}}{\partial t} = -(\mathbf{u} \cdot \nabla)\mathbf{u} - \frac{1}{\rho_0}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}_{\text{ext}}, \quad \text{subject to} \quad \nabla \cdot \mathbf{u} = 0$$

在每個時間步長 $\Delta t$ 中，Taichi GPU 管線會依序執行五個階段：

1. **外力與來源注入：** 滑鼠拖曳位移 $(\Delta x, \Delta y)$ 會在互動筆刷半徑內注入局部動量與染料密度，同時 thermal buoyancy 會施加與煙霧密度成正比的向上加速度。


2. **Vorticity Confinement：** 計算 scalar curl $\omega = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$，求得 curl magnitude $\vert{}\boldsymbol{\omega}\vert{}$ （代表局部旋轉強度）的 normalized gradient $\Psi = \frac{\nabla \vert{}\omega\vert{}}{\vert{}\nabla \vert{}\omega\vert{}\vert{} + \epsilon}$，並加入 confinement force $\mathbf{f}_{\text{vort}} = \epsilon_{\text{vort}} \cdot h \cdot (\Psi \times \omega)$ 以恢復旋轉細節。


3. **Implicit Diffusion：** 使用 20–30 次 Red-Black Gauss-Seidel 求解 $(\mathbf{I} - \nu \Delta t \nabla^2)\mathbf{u}^* = \mathbf{u}$，確保在各種 viscosity 設定下皆具備 unconditional stability。


4. **Semi-Lagrangian Advection：** 逆向追蹤粒子軌跡（$\mathbf{x}_{\text{prev}} = \mathbf{x} - \Delta t \cdot \mathbf{u}$），並對速度場與煙霧密度場進行 bilinear interpolation。


5. **Divergence-Free Projection：** 透過 Jacobi iteration 求解 pressure Poisson equation $\nabla^2 p = \frac{\rho_0}{\Delta t}(\nabla \cdot \mathbf{u}^*)$，並扣除壓力梯度 $\mathbf{u}_{\text{new}} = \mathbf{u}^* - \frac{\Delta t}{\rho_0}\nabla p$，同時套用固體 no-slip wall boundaries 條件。



### 3.2 互動與使用者體驗

在現場展示期間，互動流程將依序呈現四個明確的視覺階段：

| 階段 | 互動操作 | 視覺與物理表現 |
| --- | --- | --- |
| **1. 基準煙柱** | 啟動模擬器並開啟底部持續發射源。| 溫熱煙霧受浮力作用平順上升，形成 laminar 氣柱並過渡為自然的對流煙團。|
| **2. 滑鼠攪動** | 快速拖曳游標劃過上升中的煙柱。| 動量注入切穿煙柱，即時產生類似 Kelvin-Helmholtz 的捲曲渦流。|
| **3. Vorticity 調整** | 透過UI 滑桿調整 Vorticity Confinement 參數（$\epsilon_{\text{vort}}$）。| 並列呈現過度擴散的 laminar flow（$\epsilon_{\text{vort}} = 0$）與清晰銳利的紊流捲曲（$\epsilon_{\text{vort}} > 0$）之視覺對比。|
| **4. Color Mapping 切換** | 透過 UI 介面即時切換不同的 color maps（如 smoke shading 與 inferno）。| 在相同物理流場下轉換視覺風格，從灰階煙霧切換為高對比熱感色階（或延伸的 vorticity false-color 模式），清晰呈現流體密度與渦旋分布。|

### 3.3 軟體工具與架構

* **Taichi Lang (Python)：** 以平行 GPU 運算核心（`@ti.kernel`）管理 2D 速度場、壓力場、vorticity 場與煙霧密度場，並結合 Taichi UI 建構即時視覺化與互動控制介面



## 4. 預期成果與學習成效

### 4.1 範疇評估

| 確保可完成項目 | 延伸與嘗試功能 |
| --- | --- |
| • 在 $256 \times 256$ 網格上以 $\ge 60$ FPS 執行的 GPU 加速 2D Stable Fluids solver。|• 實作 Eulerian-Lagrangian two-way coupling，在同一網格空間內整合煙霧流體與 Boids 魚群粒子（魚群動量透過 P2G 轉為流體外力、流體速度透過 G2P 轉為魚群的 drag force），魚群游動產生的尾流亦能結合 Vorticity Confinement 呈現清晰的捲曲細節，呈現具生態互動感的即時視覺效果。|
| • 透過 Taichi UI 實現即時滑鼠拖曳施力與煙霧密度注入。| • 實作 MacCormack / BFECC 高階 advection 格式，進一步降低 numerical dissipation。|
|• Vorticity Confinement 開關，呈現明顯的渦旋強化效果，互動式 UI 控制面板，提供 vorticity 強度與 time step 的 slider 拖曳調整、color mapping 切換與模擬重置按鈕。| • 多通道 RGB 染料混合，以及速度場／vorticity 場的 false-color 視覺化模式。 |


### 4.2 預期學習收穫

透過本專題，我們將獲得將 partial differential equations 轉化為穩定數值求解器的實務經驗，學習在 Eulerian grids 中評估 numerical dissipation 與視覺擬真度之間的取捨，並在 Python 環境中針對 GPU 平行運算最佳化記憶體存取模式。

## 5. 組員分工

| 組員 | 負責項目與交付成果 |
| --- | --- |
| **邱顯成** | • 將建置基礎 CPU fluid solver 原型，並實作完整 Taichi GPU kernels（包含 advection、implicit diffusion、Poisson pressure projection 與 boundary conditions）。 <br>• 實作 Vorticity Confinement 與 thermal buoyancy 力項，並提供外部施力與參數調整介面。<br>• 進行效能基準測試（比較不同網格解析度下的 CPU 與 GPU FPS），以及實作 MacCormack / BFECC 高階 advection（延伸項目）。|
| **洪翊豪** | • 開發 Taichi UI 視窗繪製管線、color mapping（smoke shading、inferno）與即時參數 HUD 顯示。 <br>• 實作互動式滑鼠拖曳施力／染料注入邏輯，以及 UI 控制面板（vorticity 強度與 time step 的 sliders、color mapping 切換與重置按鈕）。<br>• 實作 Boids 魚群粒子系統與 Eulerian-Lagrangian two-way coupling，以及多通道 RGB 染料／false-color 視覺化（延伸項目）。<br>• 製作口頭報告簡報投影片，並錄製／編排現場展示情境。|

## 參考文獻

1. Stam, J. (1999). Stable Fluids. *Proceedings of the 26th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '99)*, 121–128.
2. Fedkiw, R., Stam, J., & Jensen, H. W. (2001). Visual Simulation of Smoke. *Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '01)*, 15–22.
3. Hu, Y., Li, T.-M., Anderson, L., Ragan-Kelley, J., & Durand, F. (2019). Taichi: A Language for High-Performance Computation on Spatially Sparse Data Structures. *ACM Transactions on Graphics (TOG)*, 38(6), 201:1–201:16.
4. Reynolds, C. W. (1987). Flocks, Herds, and Schools: A Distributed Behavioral Model. *Proceedings of the 14th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '87)*, 25–34.