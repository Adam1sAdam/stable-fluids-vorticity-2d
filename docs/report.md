# Introduction

## Overview of Stable Fluids

**Stable Fluids** is Jos Stam's 1999 Eulerian fluid simulation method for solving the **incompressible Navier-Stokes equations** on a fixed grid:

$$
\frac{\partial \mathbf{u}}{\partial t} = -(\mathbf{u} \cdot \nabla)\mathbf{u} - \frac{1}{\rho_0}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}_{\text{ext}}, \quad \nabla \cdot \mathbf{u} = 0
$$

Here, $\mathbf{u} = (u, v)$ is the velocity field, $p$ is pressure, $\rho_0$ is reference fluid density, $\nu$ is kinematic viscosity, and $\mathbf{f}_{\text{ext}}$ is external force. Throughout the discrete solver, we assume unit grid spacing ($h = 1$) and unit reference density ($\rho_0 = 1$). The classic method uses **operator splitting** to divide each time step $\Delta t$ into four conceptual stages:

1. **External forces:** Add buoyancy, emitter momentum, and user interaction to the velocity field.
2. **Diffusion:** Spread momentum through the fluid to model viscosity.
3. **Advection:** Move velocity and smoke density along the current velocity field.
4. **Projection:** Solve the pressure Poisson equation and subtract the pressure gradient so the velocity field is divergence-free ($\nabla \cdot \mathbf{u} = 0$, i.e., incompressible).

Explicit advection can diverge when a large time step violates the Courant-Friedrichs-Lewy (CFL) condition. Stable Fluids combines **semi-Lagrangian advection**, viscosity diffusion, and divergence-free projection to maintain stability with larger time steps. Semi-Lagrangian advection backtracks particle paths and interpolates the sampled values, although bilinear interpolation introduces **numerical dissipation** that rapidly smooths small vortices. This project uses **vorticity confinement** (Fedkiw et al., 2001) [2] to add rotational force back in high-vorticity regions and preserve swirling details.

## Project Overview

This project builds a high-resolution, interactive **2D Eulerian smoke simulator** in Python. A pure Python/CPU implementation would spend too much time in loop overhead at useful grid resolutions, so we use **Taichi** [3] to compile the physics kernels (`@ti.kernel`) for parallel execution on GPU backends selected automatically by `ti.gpu` (e.g., CUDA, Vulkan, or Metal). The target is at least 60 FPS on grids from $256 \times 256$ to $512 \times 512$.

Our actual pipeline extends the four-stage split with **vorticity confinement** and a **density updraft** step: external forces $\rightarrow$ vorticity confinement $\rightarrow$ velocity diffusion $\rightarrow$ velocity advection $\rightarrow$ density updraft $\rightarrow$ pressure projection $\rightarrow$ density advection. Heated smoke from the bottom emitter rises and forms curls. **Taichi UI** displays the simulation and controls it with mouse dragging, parameter adjustments, color mappings, and reset commands. Users can add smoke density and directional force, adjust `dt`, `vorticity_eps`, `viscosity`, `buoyancy`, and `emitter_on`, switch among **Inferno**, **Grayscale**, and **Vorticity** false-color views, and reset the simulation.

---

# Implementation

The code is split between `solver.py` and `main.py`. `FluidSolver` in `solver.py` runs the GPU-accelerated physics. `main.py` handles Taichi UI rendering, color mapping, and mouse events.

## 1. Field Layout and Coordinate Convention

`solver.py` decorates `FluidSolver` with `@ti.data_oriented` and allocates the fields on a uniform 2D grid with `res=256` by default. In `field[i, j]`, `i` follows the horizontal $x$-axis and `j` follows the vertical $y$-axis. The origin is at the bottom-left corner. Velocity, density, and pressure use **double buffering** to avoid data races during parallel GPU execution:

```python
@ti.data_oriented
class FluidSolver:
    def __init__(self, res=256):
        self.res = res
        self.velocity = ti.Vector.field(2, dtype=ti.f32, shape=(res, res))
        self.velocity_new = ti.Vector.field(2, dtype=ti.f32, shape=(res, res))
        self.density = ti.field(dtype=ti.f32, shape=(res, res))
        self.density_new = ti.field(dtype=ti.f32, shape=(res, res))
        self.pressure = ti.field(dtype=ti.f32, shape=(res, res))
        self.pressure_new = ti.field(dtype=ti.f32, shape=(res, res))
        self.divergence = ti.field(dtype=ti.f32, shape=(res, res))
        self.vorticity = ti.field(dtype=ti.f32, shape=(res, res))
        self.ext_force = ti.Vector.field(2, dtype=ti.f32, shape=(res, res))

        self.dt = 0.016
        self.vorticity_eps = 2.0
        self.viscosity = 0.0001
        self.buoyancy = 1.0
        self.emitter_on = True
        self.reset()
```

`FluidSolver` exposes `set_params(...)`, `add_interaction(...)`, `step()`, and `reset()` so `main.py` can update parameters and run the interactive simulation. Note that while `FluidSolver` initializes `self.buoyancy = 1.0`, `main.py` overrides it every frame with its own UI default `DEFAULT_BUOYANCY = 0.2`.

## 2. External Forces, Emitter, and Thermal Buoyancy

External momentum and smoke density come from brush interaction, thermal buoyancy, and the built-in emitter:

* **Interactive brush (`add_interaction_kernel`):** Converts normalized mouse coordinates and the brush `radius` into grid coordinates. It adds directional force to `ext_force` and increases `density`, capped at `1.0`, inside the circular brush. The falloff weight is $w = (1 - d^2 / R^2)^2$.

```python
@ti.kernel
def add_interaction_kernel(self, pos_x: ti.f32, pos_y: ti.f32,
                            vel_x: ti.f32, vel_y: ti.f32,
                            dye_amount: ti.f32, radius: ti.f32):
    cx = pos_x * (self.res - 1)
    cy = pos_y * (self.res - 1)
    brush_radius = radius * (self.res - 1)

    for i, j in self.velocity:
        dx = i - cx
        dy = j - cy
        distance_sq = dx * dx + dy * dy
        if distance_sq < brush_radius * brush_radius:
            weight = (1.0 - distance_sq / (brush_radius * brush_radius))
            weight = weight * weight
            self.ext_force[i, j] += ti.Vector([vel_x * weight, vel_y * weight])
            self.density[i, j] = ti.min(
                1.0, self.density[i, j] + dye_amount * weight
            )
```

* **Thermal buoyancy and bottom emitter (`apply_sources_kernel`):** Adds an upward force `buoyancy * self.density[i, j] * 4.0` proportional to the local smoke density. When `emitter_on` is enabled, the kernel adds smoke density and a constant upward force `40.0 * weight` around `(res * 0.5, res * 0.08)` within a radius of `res * 0.035`.

```python
@ti.kernel
def apply_sources_kernel(self, buoyancy: ti.f32, emitter_on: ti.i32,
                         dt: ti.f32):
    for i, j in self.velocity:
        if buoyancy != 0.0:
            self.ext_force[i, j].y += buoyancy * self.density[i, j] * 4.0

        if emitter_on:
            cx = self.res * 0.5
            emitter_y = self.res * 0.08
            dx = i - cx
            dy = j - emitter_y
            if dx * dx + dy * dy < (self.res * 0.035) ** 2:
                weight = 1.0 - ti.sqrt(dx * dx + dy * dy) / (self.res * 0.035)
                self.density[i, j] = ti.min(1.0, self.density[i, j] + dt * weight)
                self.ext_force[i, j].y += 40.0 * weight
```

* **Force integration (`apply_external_forces_kernel`):** Adds `ext_force * dt` to velocity and clamps each velocity component to `[-100.0, 100.0]` to prevent extreme inputs from causing numerical blow-up.

```python
@ti.kernel
def apply_external_forces_kernel(self, dt: ti.f32):
    for i, j in self.velocity:
        self.velocity[i, j] += self.ext_force[i, j] * dt
        self.velocity[i, j].x = ti.min(
            100.0, ti.max(-100.0, self.velocity[i, j].x)
        )
        self.velocity[i, j].y = ti.min(
            100.0, ti.max(-100.0, self.velocity[i, j].y)
        )
```

## 3. Vorticity Confinement

To counter numerical dissipation from semi-Lagrangian advection, `compute_vorticity_kernel` computes scalar vorticity $\omega = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$ at interior cells with central differences (assuming $h = 1$). `apply_vorticity_kernel` then computes $\boldsymbol{\eta} = \nabla |\omega|$, normalizes it to $\mathbf{N} = \boldsymbol{\eta} / (|\boldsymbol{\eta}| + 10^{-6})$ to avoid division by zero, and applies a local rotational force $\mathbf{f}_{\text{conf}} = \varepsilon (\mathbf{N} \times \boldsymbol{\omega})$, where $\boldsymbol{\omega} = (0, 0, \omega)$:

```python
@ti.kernel
def compute_vorticity_kernel(self):
    for i, j in self.velocity:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            du_dy = (self.velocity[i, j + 1].x - self.velocity[i, j - 1].x) * 0.5
            dv_dx = (self.velocity[i + 1, j].y - self.velocity[i - 1, j].y) * 0.5
            self.vorticity[i, j] = dv_dx - du_dy
        else:
            self.vorticity[i, j] = 0.0

@ti.kernel
def apply_vorticity_kernel(self, epsilon: ti.f32, dt: ti.f32):
    for i, j in self.velocity:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            eta_x = (
                ti.abs(self.vorticity[i + 1, j])
                - ti.abs(self.vorticity[i - 1, j])
            ) * 0.5
            eta_y = (
                ti.abs(self.vorticity[i, j + 1])
                - ti.abs(self.vorticity[i, j - 1])
            ) * 0.5
            eta_length = ti.sqrt(eta_x * eta_x + eta_y * eta_y) + 1e-6
            eta_x /= eta_length
            eta_y /= eta_length

            force_x = epsilon * eta_y * self.vorticity[i, j]
            force_y = -epsilon * eta_x * self.vorticity[i, j]
            self.velocity[i, j] += ti.Vector([force_x, force_y]) * dt
```

Because `compute_vorticity_kernel()` is only invoked once right after `apply_external_forces_kernel()`, the `self.vorticity` field displayed in Vorticity mode reflects the velocity state before vorticity confinement, diffusion, advection, updraft, and projection rather than the final frame velocity.

## 4. Velocity Diffusion

`diffuse_velocity_kernel` diffuses velocity with **20** double-buffered iterations. An even iteration count leaves the result in `self.velocity`. With `alpha = self.dt * self.viscosity` (assuming $h = 1$), each iteration updates every interior cell from a weighted average of `source[i, j]` and its four neighbors. Boundary cells enforce no-slip conditions by setting velocity to zero:

```python
@ti.kernel
def diffuse_velocity_kernel(self, source: ti.template(),
                            target: ti.template(), alpha: ti.f32):
    for i, j in source:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            target[i, j] = (
                source[i, j]
                + alpha * (
                    source[i - 1, j]
                    + source[i + 1, j]
                    + source[i, j - 1]
                    + source[i, j + 1]
                )
            ) / (1.0 + 4.0 * alpha)
        else:
            target[i, j] = ti.Vector([0.0, 0.0])
```

*Implementation note:* Because the numerator reads the current iterate `source[i, j]` ($\mathbf{u}^{(k)}$) instead of preserving the pre-diffusion field $\mathbf{u}^{(0)}$, the loop performs 20 repeated smoothing passes rather than an exact Jacobi solve of the implicit backward Euler equation $(I - \alpha \nabla^2)\mathbf{u}^{n+1} = \mathbf{u}^n$. This acts as a stronger explicit smoothing filter while remaining unconditionally stable.

## 5. Semi-Lagrangian Advection and Bilinear Interpolation

For advection, `advect_velocity_kernel` and `advect_density_kernel` trace backward to $\mathbf{x}_{\text{prev}} = \mathbf{x} - \Delta t \cdot \mathbf{u}(\mathbf{x})$. The `@ti.func` helpers `sample_velocity` and `sample_density` interpolate the sampled values bilinearly and clamp coordinates to `[0.5, res - 1.5]` to prevent out-of-bounds access. `advect_density_kernel` additionally clamps the advected density value to `[0.0, 1.0]`. Both kernels write to the secondary buffers, and `copy_velocity_kernel` and `copy_density_kernel` copy the results back:

```python
@ti.func
def sample_velocity(self, pos_x, pos_y):
    res = self.res
    x = ti.max(0.5, ti.min(res - 1.5, pos_x))
    y = ti.max(0.5, ti.min(res - 1.5, pos_y))
    x0 = ti.floor(x)
    y0 = ti.floor(y)
    tx = x - x0
    ty = y - y0
    i0 = ti.cast(x0, ti.i32)
    j0 = ti.cast(y0, ti.i32)
    i1 = ti.min(i0 + 1, res - 1)
    j1 = ti.min(j0 + 1, res - 1)

    low = self.velocity[i0, j0] * (1.0 - tx) + self.velocity[i1, j0] * tx
    high = self.velocity[i0, j1] * (1.0 - tx) + self.velocity[i1, j1] * tx
    return low * (1.0 - ty) + high * ty

@ti.kernel
def advect_velocity_kernel(self, dt: ti.f32):
    for i, j in self.velocity:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            pos_x = i - self.velocity[i, j].x * dt
            pos_y = j - self.velocity[i, j].y * dt
            self.velocity_new[i, j] = self.sample_velocity(pos_x, pos_y)
        else:
            self.velocity_new[i, j] = ti.Vector([0.0, 0.0])

@ti.kernel
def advect_density_kernel(self, dt: ti.f32):
    for i, j in self.density:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            pos_x = i - self.velocity[i, j].x * dt
            pos_y = j - self.velocity[i, j].y * dt
            value = self.sample_density(pos_x, pos_y)
            self.density_new[i, j] = ti.min(1.0, ti.max(0.0, value))
        else:
            self.density_new[i, j] = 0.0
```

## 6. Density Updraft and Divergence-Free Projection

After velocity advection (and before density advection), `apply_density_updraft_kernel(120.0 * self.buoyancy)` gives interior cells containing smoke ($\rho > 0$) an upward velocity floor of $\min(45.0, \text{strength} \cdot \sqrt{\rho})$ via `ti.max(self.velocity[i, j].y, updraft)`. This strengthens the rising plume before the projection step:

1. `compute_divergence_kernel` computes the velocity divergence $\nabla \cdot \mathbf{u}$ using central differences ($h = 1$).
2. `clear_pressure_kernel` zeroes the pressure double buffers, followed by **40** double-buffered iterations of `jacobi_pressure_kernel` to solve the pressure Poisson equation (with boundary pressure fixed at `0.0`, i.e., a homogeneous Dirichlet condition).
3. `subtract_pressure_gradient_kernel` subtracts $\nabla p \cdot \Delta t$ from the velocity field to enforce incompressibility while preserving no-slip wall boundaries.

```python
@ti.kernel
def jacobi_pressure_kernel(self, source: ti.template(),
                           target: ti.template(), dt: ti.f32):
    for i, j in source:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            target[i, j] = (
                source[i - 1, j]
                + source[i + 1, j]
                + source[i, j - 1]
                + source[i, j + 1]
                - self.divergence[i, j] / dt
            ) * 0.25
        else:
            target[i, j] = 0.0

@ti.kernel
def subtract_pressure_gradient_kernel(self, dt: ti.f32):
    for i, j in self.velocity:
        if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
            dp_dx = (self.pressure[i + 1, j] - self.pressure[i - 1, j]) * 0.5
            dp_dy = (self.pressure[i, j + 1] - self.pressure[i, j - 1]) * 0.5
            self.velocity[i, j] -= ti.Vector([dp_dx, dp_dy]) * dt
        else:
            self.velocity[i, j] = ti.Vector([0.0, 0.0])
```

*Note:* Setting boundary pressure to `0.0` (Dirichlet) differs from the standard homogeneous Neumann condition ($\partial p / \partial n = 0$) typically paired with no-slip walls, which can slightly alter incompressibility right next to the domain boundaries.

## 7. Single-Step Simulation Pipeline (`step()`)

`step()` runs the kernels in the order below. `clear_force_kernel()` then clears `ext_force` so forces do not carry over between frames:

```python
def step(self):
    self.apply_sources_kernel(
        self.buoyancy, 1 if self.emitter_on else 0, self.dt
    )
    self.apply_external_forces_kernel(self.dt)
    self.compute_vorticity_kernel()
    self.apply_vorticity_kernel(self.vorticity_eps, self.dt)

    alpha = self.dt * self.viscosity
    v_src, v_dst = self.velocity, self.velocity_new
    for _ in range(20):  # 需維持偶數次，確保結果留在 self.velocity
        self.diffuse_velocity_kernel(v_src, v_dst, alpha)
        v_src, v_dst = v_dst, v_src

    self.advect_velocity_kernel(self.dt)
    self.copy_velocity_kernel()

    self.apply_density_updraft_kernel(120.0 * self.buoyancy)
    self.compute_divergence_kernel()
    self.clear_pressure_kernel()
    p_src, p_dst = self.pressure, self.pressure_new
    for _ in range(40):  # 需維持偶數次，確保結果留在 self.pressure
        self.jacobi_pressure_kernel(p_src, p_dst, self.dt)
        p_src, p_dst = p_dst, p_src
    self.subtract_pressure_gradient_kernel(self.dt)

    self.advect_density_kernel(self.dt)
    self.copy_density_kernel()
    self.clear_force_kernel()
```

## 8. Application Entry Point and Taichi UI (`main.py`)

`main.py` is the interactive frontend of the project. It initializes the Taichi runtime with `ti.init(arch=ti.gpu)` so Taichi automatically selects an available GPU backend, creates a `FluidSolver`, and launches a `768 x 768` window with `vsync=True`. The simulation resolution is fixed at `256 x 256`, so each grid cell is expanded into a `3 x 3` pixel area:

```python
import taichi as ti
from solver import FluidSolver

ti.init(arch=ti.gpu)

RES = 256
WIN_SIZE = 768

solver = FluidSolver(res=RES)
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES, RES))
```

The `pixels` field stores one normalized RGB color for every grid cell. Both `solver.density` and `solver.vorticity` can therefore be mapped to the displayed image without transferring the simulation fields to Python for per-pixel processing.

## 9. Rendering and Color Mapping

`render_field()` is an `@ti.kernel` that writes into `pixels` in parallel. It provides three display modes controlled by `mode`:

* **Inferno (`mode = 0`)** visualizes smoke density with a black-purple, red-orange, and yellow-white color ramp.
* **Grayscale (`mode = 1`)** maps the density value directly to RGB intensity.
* **Vorticity (`mode = 2`)** scales `solver.vorticity[i, j]` by `vort_scale = 0.05`, clamps it to $[-1, 1]$, and maps positive vorticity to red and negative vorticity to blue, with a small green component (`0.15 * abs(v)`) for contrast.

The three-mode mapping is implemented as follows:

```python
@ti.kernel
def render_field(mode: ti.i32, vort_scale: ti.f32):
    for i, j in pixels:
        if mode == 0:
            d = solver.density[i, j]
            pixels[i, j] = inferno_color(d)
        elif mode == 1:
            d = ti.min(1.0, ti.max(0.0, solver.density[i, j]))
            pixels[i, j] = ti.Vector([d, d, d])
        else:
            v = ti.min(1.0, ti.max(-1.0, solver.vorticity[i, j] * vort_scale))
            r = ti.max(0.0, v)
            b = ti.max(0.0, -v)
            g = 0.15 * ti.abs(v)
            pixels[i, j] = ti.Vector([r, g, b])
```

The Inferno palette is constructed from **6** fixed anchor colors (`c0` through `c5`), dividing $[0, 1]$ into **5** equal linear interpolation segments. `inferno_color()` clamps density to $[0, 1]$ and calls `lerp_color()` between adjacent anchors. In the main loop, `canvas.set_image(pixels)` uploads the GPU buffer to the Taichi canvas, and `window.show()` presents the result.

## 10. Mouse Interaction and Smoke Injection

Within `main()`, left-mouse-drag interaction is handled each frame while guarding against accidental input on the UI panel:

1. `window.get_cursor_pos()` returns normalized cursor coordinates in $[0, 1]$ with the origin at the **bottom-left**, whereas `gui.sub_window` places its origin at the **top-left**. Therefore, `ui_y = 1.0 - curr_pos[1]` is used to check whether the pointer is inside `PANEL_X, PANEL_Y, PANEL_W, PANEL_H`.
2. `lmb_was_down` ensures that `dragging_canvas` is decided only on the first frame the button is pressed. Drags starting inside the **Controls** panel do not inject smoke or force.
3. While `dragging_canvas` is true, the difference between the current and previous cursor positions (`dx`, `dy`) is scaled by `force_scale = 20000.0` and passed to `solver.add_interaction()`.
4. `dye_amount = 0.08` and `brush_radius = 0.04` control the amount and spatial size of the injected smoke.

```python
lmb_down = window.is_pressed(ti.ui.LMB)
if lmb_down:
    curr_pos = window.get_cursor_pos()
    ui_x = curr_pos[0]
    ui_y = 1.0 - curr_pos[1]
    in_panel = (
        PANEL_X <= ui_x <= PANEL_X + PANEL_W
        and PANEL_Y <= ui_y <= PANEL_Y + PANEL_H
    )

    if not lmb_was_down:
        dragging_canvas = not in_panel

    if dragging_canvas:
        if prev_pos is not None:
            dx = curr_pos[0] - prev_pos[0]
            dy = curr_pos[1] - prev_pos[1]
            vel_x = dx * force_scale
            vel_y = dy * force_scale
        else:
            vel_x = 0.0
            vel_y = 0.0
        solver.add_interaction(
            curr_pos[0], curr_pos[1], vel_x, vel_y, dye_amount, brush_radius
        )
        prev_pos = curr_pos
    else:
        prev_pos = None
else:
    prev_pos = None
    dragging_canvas = False

lmb_was_down = lmb_down
```

Recording `prev_pos` only while dragging on the canvas prevents unrelated mouse movement or UI interaction from becoming a force. On the first frame of a drag, no directional force is added because the previous position is not yet available.

## 11. Parameter Control and Main Simulation Loop

`main()` defines default values (`DEFAULT_DT = 0.016`, `DEFAULT_VORTICITY = 2.0`, `DEFAULT_VISCOSITY = 0.0001`, `DEFAULT_BUOYANCY = 0.2`, `DEFAULT_EMITTER_ON = True`, `DEFAULT_MODE = 0`) and keeps the current UI values in Python variables. Before each physics step, `solver.set_params(...)` copies these values into `FluidSolver`, followed by `solver.step()`:

```python
solver.set_params(
    dt=dt,
    vorticity_eps=vorticity_eps,
    viscosity=viscosity,
    buoyancy=buoyancy,
    emitter_on=emitter_on,
)
solver.step()
```

The GUI panel exposes:

* `dt` in the range $[0.004, 0.032]$.
* `vorticity_eps` in the range $[0, 10]$.
* `viscosity` in the range $[0, 0.01]$.
* `buoyancy` in the range $[0, 3]$.
* `emitter_on` as a checkbox.
* `Inferno`, `Grayscale`, and `Vorticity` as display-mode buttons.

These controls let the user switch between a low-viscosity, strongly buoyant plume and a calmer smoke field without restarting (note that when `emitter_on` is enabled, the emitter still injects a constant upward force `40.0 * weight` even if `buoyancy` is set to `0`). Although the window is created with `vsync=True`—which caps the display rate to the monitor's refresh rate—`dt` is a fixed physics step size controlled by the slider rather than a measured wall-clock elapsed time.

## 12. Reset and Frame-by-Frame Execution

The `Reset` button clears the GPU-side fields via `solver.reset()` and restores all Python-side defaults:

```python
if gui.button("Reset"):
    solver.reset()
    dt = DEFAULT_DT
    vorticity_eps = DEFAULT_VORTICITY
    viscosity = DEFAULT_VISCOSITY
    buoyancy = DEFAULT_BUOYANCY
    emitter_on = DEFAULT_EMITTER_ON
    display_mode = DEFAULT_MODE
```

`solver.reset()` clears the velocity, density, pressure, divergence, vorticity, and external-force fields, returning the simulation buffers to zero. Resetting `dt`, `vorticity_eps`, `viscosity`, `buoyancy`, `emitter_on`, and `display_mode` in `main()` ensures that the UI and solver remain synchronized on the next frame (since `solver.reset()` itself does not reset the solver's scalar parameter attributes).

The complete frame sequence is:

1. Read mouse input (filtering out UI panel drags) and add interaction forces and density.
2. Synchronize GUI parameters with `FluidSolver`.
3. Execute one complete Stable Fluids simulation step.
4. Render density or vorticity into `pixels`.
5. Draw the control panel and present the frame.

This separation keeps `solver.py` responsible for numerical computation and `main.py` responsible for presentation and user input. It also allows GPU kernels to perform both the physics and image generation in parallel, while Python only orchestrates parameter updates and window events.

---

# Result


# What We Learned

Through this project, we gained practical experience in translating partial differential equations into GPU-accelerated numerical solvers, handling double buffering to avoid data races in parallel kernels, building interactive Taichi UI controls with panel-aware mouse picking, and evaluating the trade-off between numerical dissipation and visual fidelity on Eulerian grids.

# References

1. Stam, J. (1999). Stable Fluids. *Proceedings of the 26th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '99)*, 121–128.
2. Fedkiw, R., Stam, J., & Jensen, H. W. (2001). Visual Simulation of Smoke. *Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '01)*, 15–22.
3. Hu, Y., Li, T.-M., Anderson, L., Ragan-Kelley, J., & Durand, F. (2019). Taichi: A Language for High-Performance Computation on Spatially Sparse Data Structures. *ACM Transactions on Graphics (TOG)*, 38(6), 201:1–201:16.