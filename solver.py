import taichi as ti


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

    @ti.func
    def sample_density(self, pos_x, pos_y):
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

        low = self.density[i0, j0] * (1.0 - tx) + self.density[i1, j0] * tx
        high = self.density[i0, j1] * (1.0 - tx) + self.density[i1, j1] * tx
        return low * (1.0 - ty) + high * ty

    @ti.kernel
    def clear_fields_kernel(self):
        for i, j in self.velocity:
            self.velocity[i, j] = ti.Vector([0.0, 0.0])
            self.velocity_new[i, j] = ti.Vector([0.0, 0.0])
            self.density[i, j] = 0.0
            self.density_new[i, j] = 0.0
            self.pressure[i, j] = 0.0
            self.pressure_new[i, j] = 0.0
            self.divergence[i, j] = 0.0
            self.vorticity[i, j] = 0.0
            self.ext_force[i, j] = ti.Vector([0.0, 0.0])

    def reset(self):
        self.clear_fields_kernel()

    def set_params(self, dt=0.016, vorticity_eps=2.0, viscosity=0.0001,
                   buoyancy=1.0, emitter_on=True):
        self.dt = dt
        self.vorticity_eps = vorticity_eps
        self.viscosity = viscosity
        self.buoyancy = buoyancy
        self.emitter_on = emitter_on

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

    def add_interaction(self, pos_x, pos_y, vel_x, vel_y, dye_amount, radius=0.04):
        self.add_interaction_kernel(
            pos_x, pos_y, vel_x, vel_y, dye_amount, radius
        )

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
    def compute_divergence_kernel(self):
        for i, j in self.velocity:
            if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
                du_dx = (self.velocity[i + 1, j].x - self.velocity[i - 1, j].x) * 0.5
                dv_dy = (self.velocity[i, j + 1].y - self.velocity[i, j - 1].y) * 0.5
                self.divergence[i, j] = du_dx + dv_dy
            else:
                self.divergence[i, j] = 0.0

    @ti.kernel
    def clear_pressure_kernel(self):
        for i, j in self.pressure:
            self.pressure[i, j] = 0.0
            self.pressure_new[i, j] = 0.0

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

    @ti.kernel
    def apply_density_updraft_kernel(self, strength: ti.f32):
        for i, j in self.density:
            if i > 0 and i < self.res - 1 and j > 0 and j < self.res - 1:
                density = self.density[i, j]
                if density > 0.0:
                    updraft = ti.min(45.0, strength * ti.sqrt(density))
                    self.velocity[i, j].y = ti.max(
                        self.velocity[i, j].y, updraft
                    )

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

    @ti.kernel
    def copy_velocity_kernel(self):
        for i, j in self.velocity:
            self.velocity[i, j] = self.velocity_new[i, j]

    @ti.kernel
    def copy_density_kernel(self):
        for i, j in self.density:
            self.density[i, j] = self.density_new[i, j]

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


    @ti.kernel
    def clear_force_kernel(self):
        for i, j in self.ext_force:
            self.ext_force[i, j] = ti.Vector([0.0, 0.0])
