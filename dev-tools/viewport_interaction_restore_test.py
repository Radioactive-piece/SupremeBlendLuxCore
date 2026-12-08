"""Plain-Python unit tests for viewport interaction restore and pause gating."""

import importlib.util
import os
import sys
import types
from time import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeProperty:
    def __init__(self, name, value=None):
        self.name = name
        self.value = value


class FakeProperties:
    def __init__(self):
        self._data = {}

    def Set(self, prop):
        self._data[prop.name] = prop

    def Get(self, name):
        return self._data.get(name, FakeProperty(name))

    def IsDefined(self, name):
        return name in self._data

    def GetAllNames(self):
        return list(self._data.keys())


class FakeFrameBuffer:
    HOLD_LAST_FRAME_CAMERA_S = 1.5

    def __init__(self, width=1280, height=720):
        self._width = width
        self._height = height
        self._pending_reset = False
        self._pending_reset_deadline = 0.0
        self._dlss_owner = None
        self._dlss_last_source_size = None
        self.denoised = False
        self.calls = []

    def needs_replacement(self, context, scene, engine):
        return False

    def begin_reset(self, hold_s=None, engine=None):
        self.calls.append(("begin_reset", hold_s))
        self._pending_reset = True

    def reset_denoiser(self):
        self.calls.append(("reset_denoiser",))
        self.denoised = False

    def consume_dlss_result(self, engine, worker, session):
        return False

    def interactive_denoise_tick(self, engine, min_samples):
        return False

    def update_async(self, session, engine):
        self.calls.append(("update_async",))

    def draw(self, context, scene):
        self.calls.append(("draw",))

    def is_denoiser_active(self):
        return False


class FakeStats:
    def __init__(self, eye_samples=0):
        self._eye_samples = eye_samples

    def Get(self, name):
        if name == "stats.renderengine.pass.eye":
            return types.SimpleNamespace(GetInt=lambda: self._eye_samples)
        return types.SimpleNamespace(GetInt=lambda: 0)


class FakeSession:
    def __init__(self, paused=False, eye_samples=0):
        self.paused = paused
        self.eye_samples = eye_samples
        self.calls = []

    def IsInPause(self):
        return self.paused

    def Pause(self):
        self.calls.append("Pause")
        self.paused = True

    def GetRenderConfig(self):
        return object()

    def GetStats(self):
        return FakeStats(self.eye_samples)


class FakeWorker:
    def __init__(self):
        self.is_starting = False
        self.phase = ""
        self.error = None
        self.session_lock = __import__("threading").RLock()
        self.mutation_seq = 1
        self._dlss_signature = (None, "")
        self.dlss_status = ""
        self.parsed = []
        self.res_reductions = []

    def configure_dlss(self, options, reason=""):
        self._dlss_signature = (options, reason)

    def pop_error(self):
        return self.error

    def submit_parse(self, props):
        self.parsed.append({k: props.Get(k).value for k in props.GetAllNames()})

    def submit_resolution_reduction(self, value):
        self.res_reductions.append(value)


class FakeEngine:
    def __init__(self, worker, session, framebuffer):
        self.session_worker = worker
        self.session = session
        self.framebuffer = framebuffer
        self.viewport_fatal_error = None
        self.exporter = types.SimpleNamespace(
            get_viewport_changes=lambda depsgraph, context: 0,
            stats=None,
        )
        self.last_viewport_size = (1280, 720)
        self.viewport_start_time = time()
        self._dyn_res_active = False
        self._dyn_res_until = 0.0
        self._film_scale = 1
        self._deferred_edit_jobs = None
        self._engine_type = "RTPATHCPU"
        self.redraw_tags = 0

    def tag_redraw(self):
        self.redraw_tags += 1

    def tag_update(self):
        pass

    def update_stats(self, text, sub):
        pass


def load_viewport_module():
    pkg = types.ModuleType("sbl_test_pkg")
    pkg.__path__ = [ROOT]
    sys.modules["sbl_test_pkg"] = pkg

    bpy_mod = types.ModuleType("bpy")
    bpy_mod.app = types.SimpleNamespace(timers=types.SimpleNamespace(register=lambda fn, **kw: None))
    bpy_mod.path = types.SimpleNamespace(abspath=lambda p: p)
    sys.modules["bpy"] = bpy_mod

    psy_mod = types.ModuleType("pysuperluxcore")
    psy_mod.Properties = FakeProperties
    psy_mod.Property = FakeProperty
    sys.modules["pysuperluxcore"] = psy_mod

    export_mod = types.ModuleType("sbl_test_pkg.export")
    export_mod.Change = types.SimpleNamespace(CONFIG=1, CAMERA=2, MATERIAL=4)
    export_config = types.ModuleType("sbl_test_pkg.export.config")
    export_config.convert_viewport_engine = lambda *a, **k: ("RTPATHCPU", None)
    sys.modules["sbl_test_pkg.export"] = export_mod
    sys.modules["sbl_test_pkg.export.config"] = export_config

    draw_mod = types.ModuleType("sbl_test_pkg.draw")
    draw_vp = types.ModuleType("sbl_test_pkg.draw.viewport")
    draw_vp.FrameBuffer = FakeFrameBuffer
    sys.modules["sbl_test_pkg.draw"] = draw_mod
    sys.modules["sbl_test_pkg.draw.viewport"] = draw_vp

    utils_mod = types.ModuleType("sbl_test_pkg.utils")
    utils_mod.get_addon_preferences = lambda context: types.SimpleNamespace(
        gpu_backend="OPENCL", dlss_library="", dlss_runtime=""
    )
    utils_mod.in_material_shading_mode = lambda context: getattr(context, "material_preview", False)
    utils_render = types.ModuleType("sbl_test_pkg.utils.render")
    utils_render.get_pretty_stats = lambda *a: "stats"
    utils_log = types.ModuleType("sbl_test_pkg.utils.log")
    utils_log.SuperLuxCoreLog = types.SimpleNamespace(add=lambda *a: None)
    utils_err = types.ModuleType("sbl_test_pkg.utils.errorlog")
    utils_err.SuperLuxCoreErrorLog = types.SimpleNamespace(add_warning=lambda *a: None, add_error=lambda *a: None)
    sys.modules["sbl_test_pkg.utils"] = utils_mod
    sys.modules["sbl_test_pkg.utils.render"] = utils_render
    sys.modules["sbl_test_pkg.utils.log"] = utils_log
    sys.modules["sbl_test_pkg.utils.errorlog"] = utils_err

    eng_pkg = types.ModuleType("sbl_test_pkg.engine")
    eng_pkg.__path__ = [os.path.join(ROOT, "engine")]
    sys.modules["sbl_test_pkg.engine"] = eng_pkg
    sw_mod = types.ModuleType("sbl_test_pkg.engine.session_worker")
    dlss_mod = types.ModuleType("sbl_test_pkg.engine.dlss_viewport")
    sys.modules["sbl_test_pkg.engine.session_worker"] = sw_mod
    sys.modules["sbl_test_pkg.engine.dlss_viewport"] = dlss_mod

    spec = importlib.util.spec_from_file_location(
        "sbl_test_pkg.engine.viewport",
        os.path.join(ROOT, "engine", "viewport.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sbl_test_pkg.engine.viewport"] = mod
    spec.loader.exec_module(mod)
    return mod


vp_mod = load_viewport_module()
results = []


def check(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    results.append((name, bool(cond)))


def make_context(halt_time=5.0, material_preview=False):
    viewport_cfg = types.SimpleNamespace(
        halt_time=halt_time,
        use_denoiser=False,
        denoiser="OIDN",
        get_denoiser=lambda ctx: "NONE",
        denoise_interactive=False,
        min_samples=1,
    )
    scene = types.SimpleNamespace(
        superluxcore=types.SimpleNamespace(viewport=viewport_cfg),
    )
    depsgraph = types.SimpleNamespace(scene_eval=scene)
    context = types.SimpleNamespace(scene=scene, material_preview=material_preview)
    return context, depsgraph


def test_restore_interaction_resets_film_timer_and_framebuffer():
    worker = FakeWorker()
    fb = FakeFrameBuffer()
    fb.denoised = True
    session = FakeSession()
    engine = FakeEngine(worker, session, fb)
    engine._dyn_res_active = True
    engine._dyn_res_until = time() - 1.0
    engine._film_scale = 2
    engine.viewport_start_time = 10.0

    changed = vp_mod._restore_interaction(engine, worker, fb)
    check("restore returns True when scaling back to 1", changed)
    check("dyn_res_active cleared after restore", not engine._dyn_res_active)
    check("film scale restored to 1", engine._film_scale == 1)
    check("full-res film.width/height submitted", worker.parsed == [{"film.width": 1280, "film.height": 720}])
    check("resolution reduction reset to 0", worker.res_reductions == [0])
    check("framebuffer begin_reset called on film resize", ("begin_reset", None) in fb.calls)
    check("framebuffer reset_denoiser called on film resize", ("reset_denoiser",) in fb.calls)
    check("viewport_start_time re-anchored on film resize", engine.viewport_start_time > 10.0)


def test_restore_without_film_resize_preserves_film():
    worker = FakeWorker()
    fb = FakeFrameBuffer()
    fb.denoised = True
    session = FakeSession()
    engine = FakeEngine(worker, session, fb)
    engine._dyn_res_active = True
    engine._dyn_res_until = time() - 1.0
    engine._film_scale = 1
    engine.viewport_start_time = 10.0

    changed = vp_mod._restore_interaction(engine, worker, fb)
    check("restore returns True when disabling sparse reduction", changed)
    check("no film Parse queued when scale already 1", worker.parsed == [])
    check("resolution reduction reset to 0", worker.res_reductions == [0])
    check("begin_reset not called when scale already 1", ("begin_reset", None) not in fb.calls)
    check("viewport_start_time unchanged when scale already 1", engine.viewport_start_time == 10.0)


def test_view_draw_force_restores_before_halt_pause():
    context, depsgraph = make_context(halt_time=1.0)

    # Case 1: Downscaled film (_film_scale=2) must restore full res instead of pausing downscaled.
    worker = FakeWorker()
    fb = FakeFrameBuffer()
    session = FakeSession()
    engine = FakeEngine(worker, session, fb)
    engine._dyn_res_active = True
    engine._dyn_res_until = time() + 5.0
    engine._film_scale = 2
    engine.viewport_start_time = time() - 5.0

    vp_mod.view_draw(engine, context, depsgraph)
    check("halt gate does not pause while restoring downscaled film", not session.paused)
    check("halt gate forces film resize parse", worker.parsed == [{"film.width": 1280, "film.height": 720}])
    check("halt gate resets resolution reduction", worker.res_reductions == [0])
    check("halt gate resets framebuffer hold on resize", ("begin_reset", None) in fb.calls)
    check("halt gate tags redraw to continue full-res render", engine.redraw_tags >= 1)

    # Case 2: Sparse sampling (_film_scale=1, rr>0) clears rr before pausing on next draw.
    worker2 = FakeWorker()
    fb2 = FakeFrameBuffer()
    session2 = FakeSession()
    engine2 = FakeEngine(worker2, session2, fb2)
    engine2._dyn_res_active = True
    engine2._dyn_res_until = time() + 5.0
    engine2._film_scale = 1
    engine2.viewport_start_time = time() - 5.0

    vp_mod.view_draw(engine2, context, depsgraph)
    check("sparse restore skips pause on transition draw", not session2.paused)
    check("sparse restore submits reduction 0", worker2.res_reductions == [0])
    check("sparse restore tags redraw before pausing", engine2.redraw_tags >= 1)

    vp_mod.view_draw(engine2, context, depsgraph)
    check("subsequent draw pauses cleanly after dense restore", session2.paused)


def test_material_shading_force_restores_before_pause():
    context, depsgraph = make_context(halt_time=5.0, material_preview=True)
    worker = FakeWorker()
    fb = FakeFrameBuffer()
    session = FakeSession(eye_samples=5)
    engine = FakeEngine(worker, session, fb)
    engine._dyn_res_active = True
    engine._dyn_res_until = time() + 5.0
    engine._film_scale = 2

    vp_mod.view_draw(engine, context, depsgraph)
    check("material shading restores instead of pausing downscaled", not session.paused)
    check("material shading clears dyn_res_active", not engine._dyn_res_active)
    check("material shading queues full-res resize", worker.parsed == [{"film.width": 1280, "film.height": 720}])
    check("material shading tags redraw", engine.redraw_tags >= 1)

    vp_mod.view_draw(engine, context, depsgraph)
    check("material shading pauses after full-res settles", session.paused)


def main():
    test_restore_interaction_resets_film_timer_and_framebuffer()
    test_restore_without_film_resize_preserves_film()
    test_view_draw_force_restores_before_halt_pause()
    test_material_shading_force_restores_before_pause()

    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results)} checks, {len(failed)} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
