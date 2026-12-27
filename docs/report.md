# Introduction

## Overview of Stable Fluids

**Stable Fluids** is Jos Stam's 1999 Eulerian fluid simulation method for solving the **incompressible Navier-Stokes equations** on a fixed grid:

$$\frac{\partial \mathbf{u}}{\partial t} = -(\mathbf{u} \cdot \nabla)\mathbf{u} - \frac{1}{\rho_0}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}_{\text{ext}}, \quad \nabla \cdot \mathbf{u} = 0$$

Here, $\mathbf{u} = (u, v)$ is the velocity field, $p$ is pressure, $\rho_0$ is reference fluid density, $\nu$ is kinematic viscosity, and $\mathbf{f}_{\text{ext}}$ is external force. The method uses **operator splitting** to divide each time step $\Delta t$ into four stages:

1. **External forces:** Add gravity, buoyancy, and user interaction to the velocity field.
2. **Diffusion:** Spread momentum through the fluid by solving the viscosity term implicitly.
3. **Advection:** Move velocity and smoke density along the current velocity field.
4. **Projection:** Solve the pressure Poisson equation and subtract the pressure gradient so the velocity field is divergence-free ($\nabla \cdot \mathbf{u} = 0$, i.e., incompressible).

Explicit advection can diverge when a large time step violates the Courant-Friedrichs-Lewy (CFL) condition. Stable Fluids combines **semi-Lagrangian advection**, implicit diffusion, and divergence-free projection. Semi-Lagrangian advection backtracks particle paths and interpolates the sampled values. Implicit diffusion and projection keep the method stable with larger time steps, although bilinear interpolation introduces **numerical dissipation** that rapidly smooths small vortices. This project uses **vorticity confinement** (Fedkiw et al., 2001) to add rotational force back in high-vorticity regions and preserve swirling details.

## Project Overview

This project builds a high-resolution, interactive **2D Eulerian smoke simulator** in Python. A pure Python/CPU implementation would spend too much time in loop overhead at useful grid resolutions, so we uses **Taichi** to compile the physics kernels (`@ti.kernel`) for parallel execution on CUDA or Vulkan. The target is at least 60 FPS on grids from $256 \times 256$ to $512 \times 512$.

Our Stable Fluids pipeline includes **vorticity confinement** and **thermal buoyancy**. Heated smoke from the bottom emitter rises and forms curls. **Taichi UI** displays the simulation and controls it with mouse dragging, parameter adjustments, color mappings, and reset commands. Users can add smoke density and directional momentum, adjust `vorticity` and `time step` ($\Delta t$), switch among grayscale, inferno, and vorticity false-color views, and reset the simulation.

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

`FluidSolver` exposes `set_params(...)`, `add_interaction(...)`, `step()`, and `reset()` so `main.py` can update parameters and run the interactive simulation.

## 2. External Forces, Emitter, and Thermal Buoyancy

External momentum and smoke density come from brush interaction, thermal buoyancy, and the built-in emitter:

- **Interactive brush (`add_interaction_kernel`):** Converts normalized mouse coordinates and the brush `radius` into grid coordinates. It adds momentum to `ext_force` and increases `density`, capped at `1.0`, inside the circular brush. The falloff weight is $w = (1 - d^2 / R^2)^2$.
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
            self.density[i, j] = ti.min(1.0, self.density[i, j] + dye_amount * weight)
```
- **Thermal buoyancy and bottom emitter (`apply_sources_kernel`):** Adds an upward force `buoyancy * self.density[i, j] * 4.0` proportional to the local smoke density. When `emitter_on` is enabled, the kernel adds smoke density and an upward force `40.0 * weight` around `(res * 0.5, res * 0.08)` within a radius of `res * 0.035`.
```python
@ti.kernel
def apply_sources_kernel(self, buoyancy: ti.f32, emitter_on: ti.i32, dt: ti.f32):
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
- **Force integration (`apply_external_forces_kernel`):** Adds `ext_force * dt` to velocity and clamps each velocity component to `[-100.0, 100.0]` to prevent extreme inputs from causing numerical blow-up.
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

To counter numerical dissipation from semi-Lagrangian advection, `compute_vorticity_kernel` computes scalar vorticity $\omega = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$ at interior cells with central differences. `apply_vorticity_kernel` then computes $\boldsymbol{\eta} = \nabla |\omega|$, the gradient of vorticity magnitude. It normalizes $\boldsymbol{\eta}$, adds `1e-6` to the denominator to avoid division by zero, and applies a local rotational force along $\boldsymbol{\eta} \times \omega$:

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

## 4. Velocity Diffusion

`diffuse_velocity_kernel` diffuses velocity with **20** double-buffered iterations. An even iteration count leaves the result in `self.velocity`. With `alpha = self.dt * self.viscosity`, the kernel updates each interior cell from a weighted average of itself and its four neighbors. Boundary cells enforce no-slip conditions by setting velocity to zero:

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

## 5. Semi-Lagrangian Advection and Bilinear Interpolation

For advection, `advect_velocity_kernel` and `advect_density_kernel` trace backward to $\mathbf{x}_{\text{prev}} = \mathbf{x} - \Delta t \cdot \mathbf{u}(\mathbf{x})$. The `@ti.func` helpers `sample_velocity` and `sample_density` interpolate the sampled values bilinearly. They clamp coordinates to `[0.5, res - 1.5]` to prevent out-of-bounds access. The kernels write to the secondary buffers, and `copy_velocity_kernel` and `copy_density_kernel` copy the results back:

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
```

## 6. Density Updraft and Divergence-Free Projection

After advection, `apply_density_updraft_kernel(120.0 * self.buoyancy)` gives cells containing smoke an upward velocity of at least $\min(45.0, \text{strength} \cdot \sqrt{\rho})$. This strengthens the rising plume before the projection step:

1. `compute_divergence_kernel` computes the velocity divergence $\nabla \cdot \mathbf{u}$ using central differences.
2. `clear_pressure_kernel` zeroes the pressure double buffers, followed by **40** double-buffered iterations of `jacobi_pressure_kernel` to solve the pressure Poisson equation.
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

---

# Result
# What we learn

# References

1. Stam, J. (1999). Stable Fluids. *Proceedings of the 26th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '99)*, 121–128.
2. Fedkiw, R., Stam, J., & Jensen, H. W. (2001). Visual Simulation of Smoke. *Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH '01)*, 15–22.
3. Hu, Y., Li, T.-M., Anderson, L., Ragan-Kelley, J., & Durand, F. (2019). Taichi: A Language for High-Performance Computation on Spatially Sparse Data Structures. *ACM Transactions on Graphics (TOG)*, 38(6), 201:1–201:16.