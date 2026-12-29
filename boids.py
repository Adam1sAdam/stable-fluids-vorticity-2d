import taichi as ti


@ti.data_oriented
class Boids:
    def __init__(self, count=120):
        self.count = count
        # 座標統一使用正規化 [0.0, 1.0]，原點在左下角
        self.pos = ti.Vector.field(2, dtype=ti.f32, shape=count)
        self.vel = ti.Vector.field(2, dtype=ti.f32, shape=count)
        self.phase = 0.0
        self.reset()

    @ti.kernel
    def _reset_kernel(self):
        for i in range(self.count):
            # 在畫面中央偏左處聚成一團出發
            self.pos[i] = ti.Vector([
                0.25 + 0.14 * ti.random(),
                0.38 + 0.14 * ti.random(),
            ])
            angle = (ti.random() - 0.5) * 1.2
            speed = 0.18 + 0.06 * ti.random()
            self.vel[i] = ti.Vector([ti.cos(angle), ti.sin(angle)]) * speed

    def reset(self):
        self.phase = 0.0
        self._reset_kernel()

    @ti.kernel
    def update_kernel(
        self,
        fluid_vel: ti.template(),
        fluid_force: ti.template(),
        res: ti.i32,
        dt: ti.f32,
        target_x: ti.f32,
        target_y: ti.f32,
        fluid_to_boid: ti.f32,
        max_fluid_acc: ti.f32,
        boid_to_fluid: ti.f32,
    ):
        sep_r = 0.042
        ali_r = 0.085
        coh_r = 0.120
        max_speed = 0.42
        min_speed = 0.10

        target = ti.Vector([target_x, target_y])

        for i in range(self.count):
            p = self.pos[i]
            v = self.vel[i]

            sep = ti.Vector([0.0, 0.0])
            ali = ti.Vector([0.0, 0.0])
            coh = ti.Vector([0.0, 0.0])
            sep_cnt = 0
            ali_cnt = 0
            coh_cnt = 0

            # 1. Boids 三大規則：分離、對齊、凝聚
            for j in range(self.count):
                if i == j:
                    continue
                diff = self.pos[j] - p
                dist = diff.norm()
                if dist < sep_r and dist > 1e-6:
                    sep -= diff / (dist * dist + 1e-4)
                    sep_cnt += 1
                if dist < ali_r:
                    ali += self.vel[j]
                    ali_cnt += 1
                if dist < coh_r:
                    coh += self.pos[j]
                    coh_cnt += 1

            acc = ti.Vector([0.0, 0.0])
            if sep_cnt > 0:
                acc += (sep / sep_cnt) * 0.007
            if ali_cnt > 0:
                acc += (ali / ali_cnt - v) * 1.6
            if coh_cnt > 0:
                acc += (coh / coh_cnt - p) * 1.1

            # 2. 巡航目標點
            to_target = target - p
            target_dist = to_target.norm()
            if target_dist > 1e-4:
                desired_dir = to_target / target_dist
                # 距離目標越遠拉回力量越強，避免被水流吹散後回不來
                pull_strength = ti.min(2.1, 0.6 + target_dist * 2.8)
                acc += (desired_dir * 0.30 - v) * pull_strength

            # 3. 流體對魚群：弱阻力 + 加速度上限鉗制
            gx = ti.cast(ti.min(res - 2, ti.max(1, p.x * (res - 1))), ti.i32)
            gy = ti.cast(ti.min(res - 2, ti.max(1, p.y * (res - 1))), ti.i32)
            fv_norm = fluid_vel[gx, gy] / res
            fluid_acc = (fv_norm - v) * fluid_to_boid
            fluid_acc_len = fluid_acc.norm()
            if fluid_acc_len > max_fluid_acc:
                fluid_acc = fluid_acc / fluid_acc_len * max_fluid_acc
            acc += fluid_acc

            # 邊界軟轉向（防止極端情況貼牆）
            margin = 0.06
            turn = 2.0
            if p.x < margin:
                acc.x += turn * (margin - p.x) / margin
            elif p.x > 1.0 - margin:
                acc.x -= turn * (p.x - (1.0 - margin)) / margin
            if p.y < margin:
                acc.y += turn * (margin - p.y) / margin
            elif p.y > 1.0 - margin:
                acc.y -= turn * (p.y - (1.0 - margin)) / margin

            # 更新速度與位置
            v += acc * dt
            spd = v.norm()
            if spd > max_speed:
                v = v / spd * max_speed
            elif spd < min_speed:
                if spd > 1e-6:
                    v = v / spd * min_speed
                else:
                    v = ti.Vector([min_speed, 0.0])

            p += v * dt
            p.x = ti.min(0.98, ti.max(0.02, p.x))
            p.y = ti.min(0.98, ti.max(0.02, p.y))

            self.vel[i] = v
            self.pos[i] = p

            # 4. 魚群對流體：不補染料，以 3x3 範圍寫入強推力來切開煙柱
            fx = v.x * res * boid_to_fluid
            fy = v.y * res * boid_to_fluid
            for ox in ti.static(range(-1, 2)):
                for oy in ti.static(range(-1, 2)):
                    nx = ti.min(res - 2, ti.max(1, gx + ox))
                    ny = ti.min(res - 2, ti.max(1, gy + oy))
                    w = 1.0 if (ox == 0 and oy == 0) else 0.5
                    fluid_force[nx, ny] += ti.Vector([fx * w, fy * w])

    def update(
        self,
        solver,
        dt=0.016,
        fluid_to_boid=0.6,
        max_fluid_acc=0.35,
        boid_to_fluid=50.0,
    ):
        # 字形軌跡，讓魚群在 y=0.33~0.63 之間橫穿煙柱
        self.phase += dt * 0.4
        target_x = 0.50 + 0.34 * ti.cos(self.phase)
        target_y = 0.48 + 0.15 * ti.sin(2.0 * self.phase)

        self.update_kernel(
            solver.velocity,
            solver.ext_force,
            solver.res,
            dt,
            float(target_x),
            float(target_y),
            fluid_to_boid,
            max_fluid_acc,
            boid_to_fluid,
        )