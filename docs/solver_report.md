# FluidSolver 實作報告

## 概要

`solver.py` 使用 `taichi.data_oriented` 實作 `FluidSolver` 類別。它管理速度場、煙霧密度、壓力、渦度與外力場。座標規則固定為：`field[i, j]` 中的 `i` 代表水平 $x$ 軸，`j` 代表垂直 $y$ 軸；速度分量為 `(u, v)`，原點在左下角。

## 場變數與介面

主要場變數包括：

| 名稱 | 型別 | 用途 |
| --- | --- | --- |
| `velocity` / `velocity_new` | 二維向量場 | 速度場的雙緩衝 |
| `density` / `density_new` | 二維純量場 | 煙霧密度的雙緩衝 |
| `pressure` / `pressure_new` | 二維純量場 | 壓力 Poisson 方程式的 Jacobi 緩衝 |
| `divergence` | 二維純量場 | 速度場散度 |
| `vorticity` | 二維純量場 | 提供 false-color 顯示的渦度資料 |
| `ext_force` | 二維向量場 | 累積互動、浮力與發射器產生的外力 |

共用介面為：

- `__init__(res=256)`：建立指定解析度的各個場。
- `set_params(...)`：設定時間步、渦度強度、黏滯係數、浮力及發射器開關。
- `add_interaction(...)`：將滑鼠位置、拖曳速度與煙霧加入筆刷範圍。
- `step()`：執行一個完整的物理時間步。
- `reset()`：清空速度、密度、壓力與外力場。

互動座標與筆刷半徑都使用正規化座標；速度參數的單位是網格格數／秒。

## 數值實作

### 外力與來源

滑鼠筆刷以平滑的權重 $w = (1 - d^2 / R^2)^2$（對距離平方為 quadratic、對距離 $d$ 為 quartic）逐格累加動量與密度。`step()` 還會：

1. 在網格底部持續注入密度與向上動量。
2. 根據局部密度施加熱浮力。
3. 將累積外力加到速度場。
4. 在步結束時清除 `ext_force`，避免外力跨步累積。

### Vorticity Confinement

核函式以中央差分計算：

$$
\omega=\frac{\partial v}{\partial x}-\frac{\partial u}{\partial y}
$$

接著計算 $|\omega|$ 的梯度並正規化，再以渦度產生局部旋轉力。這個方法能補回 Semi-Lagrangian advection 造成的小尺度旋轉耗散。

### Diffuse

速度擴散以 double buffering 連續執行 20 次 explicit diffusion smoothing（鄰格加權平均）：

$$
\mathbf{u}^{(k+1)}_{i,j}=\frac{\mathbf{u}^{(k)}_{i,j}+\alpha\left(\mathbf{u}^{(k)}_{i-1,j}+\mathbf{u}^{(k)}_{i+1,j}+\mathbf{u}^{(k)}_{i,j-1}+\mathbf{u}^{(k)}_{i,j+1}\right)}{1+4\alpha}
$$

等價於以有效係數 $\frac{\alpha}{1+4\alpha}$ 連做 20 次 discrete Laplacian 更新：

$$
\mathbf{u}^{(k+1)}_{i,j}=\mathbf{u}^{(k)}_{i,j}+\frac{\alpha}{1+4\alpha}\left(\mathbf{u}^{(k)}_{i-1,j}+\mathbf{u}^{(k)}_{i+1,j}+\mathbf{u}^{(k)}_{i,j-1}+\mathbf{u}^{(k)}_{i,j+1}-4\mathbf{u}^{(k)}_{i,j}\right)
$$

係數採用 `alpha = dt * viscosity`（未乘上解析度平方），避免解析度提升後過度擴散。

### Semi-Lagrangian Advection

速度與密度都依目前速度場進行逆向追蹤：

$$
\mathbf{x}_{prev}=\mathbf{x}-\Delta t\,\mathbf{u}(\mathbf{x})
$$

追蹤點($\mathbf{x}_{prev}$)使用雙線性插值取得數值；取樣點會被限制在可用範圍內，避免越界。

### Project

投影階段會先計算速度散度，再使用雙緩衝執行 40 次 pressure Jacobi iteration，最後扣除壓力梯度：

$$
\mathbf{u}_{new}=\mathbf{u}^{*}-\Delta t\nabla p
$$

邊界採 no-slip 條件：所有牆面上的速度與壓力都設為零，讓流體留在模擬區域內。

## 運作流程圖

```mermaid
flowchart TD
    A["FluidSolver 初始化或 reset"] --> B["main.py 呼叫 add_interaction（若有輸入）：寫入 ext_force 與 density"]
    B --> C

    subgraph step["step()"]
        C["step 開始"] --> E["加入 emitter 與 thermal buoyancy"]
        E --> G["套用 external force 到 velocity"]
        G --> H["計算 vorticity"]
        H --> I["套用 Vorticity Confinement"]
        I --> J["20 次 explicit velocity diffusion smoothing"]
        J --> K["Semi-Lagrangian advect velocity 至 velocity_new"]
        K --> K2["將 velocity_new 複製回 velocity"]
        K2 --> K3["套用 density updraft（依密度抬升向上速度）"]
        K3 --> L["計算 divergence"]
        L --> L2["清空 pressure 與 pressure_new"]
        L2 --> M["40 次 Jacobi pressure solve"]
        M --> N["扣除 pressure gradient"]
        N --> P["Semi-Lagrangian advect density 至 density_new"]
        P --> Q["將 density_new 複製回 density"]
        Q --> R["清除 ext_force"]
    end

    R --> S["UI 讀取 density 與 velocity"]
    S -->|"下一影格"| B
```
