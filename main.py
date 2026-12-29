from boids import Boids
import taichi as ti
from solver import FluidSolver

ti.init(arch=ti.gpu)

RES = 256
WIN_SIZE = 768

solver = FluidSolver(res=RES)
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(RES, RES))


@ti.func
def lerp_color(c0, c1, t):
    return c0 * (1.0 - t) + c1 * t


@ti.func
def inferno_color(t: ti.f32):
    x = ti.min(1.0, ti.max(0.0, t))
    c0 = ti.Vector([0.001, 0.000, 0.014])  # 黑紫
    c1 = ti.Vector([0.258, 0.039, 0.406])  # 深紫
    c2 = ti.Vector([0.578, 0.148, 0.404])  # 紫紅
    c3 = ti.Vector([0.865, 0.317, 0.226])  # 橘紅
    c4 = ti.Vector([0.988, 0.645, 0.040])  # 金黃
    c5 = ti.Vector([0.988, 0.998, 0.645])  # 淺黃白

    color = c0
    if x < 0.2:
        color = lerp_color(c0, c1, x / 0.2)
    elif x < 0.4:
        color = lerp_color(c1, c2, (x - 0.2) / 0.2)
    elif x < 0.6:
        color = lerp_color(c2, c3, (x - 0.4) / 0.2)
    elif x < 0.8:
        color = lerp_color(c3, c4, (x - 0.6) / 0.2)
    else:
        color = lerp_color(c4, c5, (x - 0.8) / 0.2)
    return color


@ti.kernel
def render_field(mode: ti.i32, vort_scale: ti.f32):
    for i, j in pixels:
        if mode == 0:
            # Inferno 煙霧色盤
            d = solver.density[i, j]
            pixels[i, j] = inferno_color(d)
        elif mode == 1:
            # 灰階密度
            d = ti.min(1.0, ti.max(0.0, solver.density[i, j]))
            pixels[i, j] = ti.Vector([d, d, d])
        else:
            # Vorticity false-color（正渦度偏紅、負渦度偏藍）
            v = ti.min(1.0, ti.max(-1.0, solver.vorticity[i, j] * vort_scale))
            r = ti.max(0.0, v)
            b = ti.max(0.0, -v)
            g = 0.15 * ti.abs(v)
            pixels[i, j] = ti.Vector([r, g, b])


def main():
    window = ti.ui.Window("2D Smoke Simulation", (WIN_SIZE, WIN_SIZE), vsync=True)
    canvas = window.get_canvas()
    gui = window.get_gui()

    # 初始化 Boids 系統
    boids = Boids(count=60)
    DEFAULT_BOIDS_ON = False
    boids_on = DEFAULT_BOIDS_ON

    # 初始參數常數（方便 Reset 時一鍵還原）
    DEFAULT_DT = 0.016
    DEFAULT_VORTICITY = 2.0
    DEFAULT_VISCOSITY = 0.0001
    DEFAULT_BUOYANCY = 0.2
    DEFAULT_EMITTER_ON = True
    DEFAULT_MODE = 0  # 0: Inferno, 1: Grayscale, 2: Vorticity

    # 模擬參數（對應 solver.set_params 預設值）
    dt = DEFAULT_DT
    vorticity_eps = DEFAULT_VORTICITY
    viscosity = DEFAULT_VISCOSITY
    buoyancy = DEFAULT_BUOYANCY
    emitter_on = DEFAULT_EMITTER_ON
    display_mode = DEFAULT_MODE

    # 筆刷參數
    dye_amount = 0.08
    brush_radius = 0.04
    force_scale = 20000.0
    vort_scale = 0.05

    prev_pos = None

    PANEL_X, PANEL_Y, PANEL_W, PANEL_H = 0.02, 0.58, 0.30, 0.40

    prev_pos = None
    lmb_was_down = False
    dragging_canvas = False
    while window.running:
        # 1. 滑鼠左鍵拖曳注入煙霧與外力（排除 Controls 面板上的點擊與拖曳）
        lmb_down = window.is_pressed(ti.ui.LMB)
        if lmb_down:
            curr_pos = window.get_cursor_pos()
            ui_x = curr_pos[0]
            # window.get_cursor_pos() 原點在左下角；gui.sub_window 原點在左上角
            ui_y = 1.0 - curr_pos[1]
            in_panel = (
                PANEL_X <= ui_x <= PANEL_X + PANEL_W
                and PANEL_Y <= ui_y <= PANEL_Y + PANEL_H
            )

            # 只在按下的第一幀決定這次拖曳屬於畫布還是 UI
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

        # 2. 更新參數並推進物理步
        solver.set_params(
            dt=dt,
            vorticity_eps=vorticity_eps,
            viscosity=viscosity,
            buoyancy=buoyancy,
            emitter_on=emitter_on,
        )
        if boids_on:
            boids.update(solver, dt=dt)
        solver.step()

        # 3. 繪製畫面
        render_field(display_mode, vort_scale)
        canvas.set_image(pixels)

        if boids_on:
            canvas.circles(boids.pos, radius=0.005, color=(0.0, 0.95, 1.0))

        # 4. UI 控制面板
        with gui.sub_window("Controls", PANEL_X, PANEL_Y, PANEL_W, PANEL_H):
            dt = gui.slider_float("dt", dt, 0.004, 0.032)
            vorticity_eps = gui.slider_float("vorticity_eps", vorticity_eps, 0.0, 10.0)
            viscosity = gui.slider_float("viscosity", viscosity, 0.0, 0.01)
            buoyancy = gui.slider_float("buoyancy", buoyancy, 0.0, 3.0)
            emitter_on = gui.checkbox("emitter_on", emitter_on)
            boids_on = gui.checkbox("boids_on", boids_on)

            gui.text("Display Mode")
            if gui.button("Inferno"):
                display_mode = 0
            if gui.button("Grayscale"):
                display_mode = 1
            if gui.button("Vorticity"):
                display_mode = 2

            if gui.button("Reset"):
                solver.reset()
                dt = DEFAULT_DT
                vorticity_eps = DEFAULT_VORTICITY
                viscosity = DEFAULT_VISCOSITY
                buoyancy = DEFAULT_BUOYANCY
                emitter_on = DEFAULT_EMITTER_ON
                display_mode = DEFAULT_MODE
                boids.reset()
                boids_on = DEFAULT_BOIDS_ON

        window.show()


if __name__ == "__main__":
    main()