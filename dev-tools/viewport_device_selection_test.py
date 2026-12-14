"""Exercise production viewport export with synthetic native device descriptions.

Run with python3 dev-tools/viewport_device_selection_test.py. No Blender or GPU
is needed. This checks device routing and configuration, not hardware rendering.
"""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_functions(filename, names, env, owner=None):
    path = ROOT / filename
    body = ast.parse(path.read_text()).body
    if owner:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == owner)
    functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {f.name for f in functions} == set(names)
    exec(compile(ast.Module(functions, []), str(path), "exec"), env)
    return {name: env[name] for name in names}


class DeviceProps:
    def __init__(self, types):
        self.types = types

    def GetAllUniqueSubNames(self, prefix):
        return sorted(f"{prefix}.{i}" for i in range(len(self.types)))

    def Get(self, key):
        return NS(GetString=lambda: self.types[int(key.split(".")[2])])


class DeviceSelectionTest(unittest.TestCase):
    def setUp(self):
        self.backend = "VULKAN"
        self.built = {"VULKAN"}
        self.warnings = []
        self.types = ["OPENCL_CPU", "CUDA_GPU", "VULKAN_GPU", "METAL_GPU", "OPENCL_GPU"]
        self.native = DeviceProps(self.types)
        self.debug = NS(enabled=False, use_opencl_cpu=False)
        env = dict(
            get_addon_preferences=lambda _: NS(gpu_backend=self.backend),
            pysuperluxcore=NS(GetPlatformDesc=lambda: NS(
                Get=lambda key, default: NS(GetBool=lambda: key.split("_")[-1] in self.built))),
            bpy=NS(context=None),
        )
        methods = load_functions("properties/devices.py", (
            "_selection_for_type", "devices_to_selection_string", "viewport_gpu_selection"),
            env, owner="SuperLuxCoreDeviceSettings")
        self.devices = type("Devices", (), methods)()
        self.devices.devices = []
        self.devices.use_native_cpu = False
        self.devices.get_device_props = lambda: self.native
        viewport = NS(device="OCL", bidir_gpu_connections=False,
                      reduce_resolution_on_edit=True, resolution_reduction=4,
                      use_adaptive=False, use_fovea=False, get_denoiser=lambda _: None)
        self.scene = NS(superluxcore=NS(viewport=viewport, devices=self.devices, debug=self.debug))
        self.material = False
        self.bidir = False
        self.config = NS(engine="PATH", bidir_light_maxdepth=4, bidir_path_maxdepth=4, sampler="SOBOL")
        exports = dict(utils=NS(in_material_shading_mode=lambda _: self.material,
                                using_hybridbackforward_in_viewport=lambda _: False,
                                using_bidir_in_viewport=lambda _: self.bidir,
                                calc_filmsize=lambda *args: (640, 360)),
                       SuperLuxCoreErrorLog=NS(add_warning=self.warnings.append),
                       _convert_path=lambda *args: None, _convert_metropolis_settings=lambda *args: None)
        self.export = load_functions("export/config.py", (
            "convert_viewport_engine", "_convert_opencl_settings", "_steady_pass_rr"),
            exports)["convert_viewport_engine"]

    def render_config(self):
        props = {}
        engine, sampler = self.export(NS(scene=self.scene), self.scene, props, self.config)
        return engine, props

    def test_all_backends_on_single_and_mixed_builds(self):
        for i, kind in enumerate(self.types[1:], start=1):
            self.backend = kind.removesuffix("_GPU")
            for compiled in ({self.backend}, {"VULKAN", "OPENCL", "METAL", "CUDA"}):
                with self.subTest(backend=self.backend, compiled=compiled):
                    self.built = compiled
                    engine, props = self.render_config()
                    self.assertEqual(engine, "RTPATHOCL")
                    self.assertEqual(props["opencl.devices.select"], "0" * i + "1" + "0" * (4 - i))
                    self.assertEqual(self.warnings, [])

    def test_checked_devices_and_disabled_selected_backend(self):
        self.types += ["VULKAN_GPU"]
        devices = [NS(type=kind, enabled=i != 2) for i, kind in enumerate(self.types)]
        self.devices.devices = devices
        self.assertEqual(self.render_config()[1]["opencl.devices.select"], "000001")
        devices[-1].enabled = False
        engine, props = self.render_config()
        self.assertEqual(engine, "RTPATHCPU")
        self.assertNotIn("opencl.devices.select", props)
        self.assertIn("No enabled VULKAN", self.warnings[-1])

    def test_fresh_scene_uses_native_numeric_indices(self):
        self.native = DeviceProps(["OPENCL_CPU"] * 10 + ["VULKAN_GPU", "CUDA_GPU"])
        self.assertEqual(self.render_config()[1]["opencl.devices.select"], "000000000010")
        self.assertEqual(self.devices.devices, [])
        self.assertEqual(self.devices.devices_to_selection_string(), "")

    def test_unavailable_backend_and_unavailable_driver(self):
        self.built = {"CUDA"}
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.assertIn("VULKAN is unavailable", self.warnings[-1])
        self.built = {"VULKAN"}
        self.native = DeviceProps(["CUDA_GPU"])
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.assertIn("No enabled VULKAN", self.warnings[-1])

        def broken_driver():
            raise RuntimeError("driver failed")
        self.devices.get_device_props = broken_driver
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.assertIn("driver failed", self.warnings[-1])

    def test_explicit_cpu_material_and_bidir_do_not_probe_gpu(self):
        self.built = set()
        self.scene.superluxcore.viewport.device = "CPU"
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.scene.superluxcore.viewport.device = "OCL"
        self.material = True
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.material, self.bidir = False, True
        self.assertEqual(self.render_config()[0], "BIDIRCPU")
        self.assertEqual(self.warnings, [])

    def test_bidir_scene_can_preview_with_camera_and_light_vertices(self):
        self.config.engine = "BIDIR"
        self.scene.superluxcore.viewport.bidir_gpu_connections = True

        engine, props = self.render_config()
        self.assertEqual(engine, "RTPATHOCL")
        self.assertTrue(props["path.vertexconnection.enable"])
        self.assertTrue(props["path.lighttracing.enable"])
        self.assertFalse(props["path.lighttracing.only"])
        self.assertEqual(props["path.lighttracing.taskfraction"], 0.25)
        self.assertEqual(props["path.hybridbackforward.partition"], 0.75)
        self.assertEqual(props["opencl.devices.select"], "00100")
        self.assertEqual(self.config.engine, "BIDIR")

        for eye, light in ((3, 7), (9, 2), (4, 4)):
            self.config.bidir_path_maxdepth, self.config.bidir_light_maxdepth = eye, light
            _, props = self.render_config()
            for component in ("total", "diffuse", "glossy", "specular"):
                self.assertEqual(props["path.pathdepth." + component], min(eye, light))
            self.assertEqual(props["path.pathdepth.volume"], 0)

    def test_gpu_connections_are_opt_in_and_require_a_real_gpu(self):
        vp = self.scene.superluxcore.viewport
        self.config.engine = "BIDIR"
        for selected, reference, device, built, expected in (
            (False, False, "OCL", {"VULKAN"}, "RTPATHOCL"),
            (True, True, "OCL", {"VULKAN"}, "BIDIRCPU"),
            (True, False, "CPU", {"VULKAN"}, "RTPATHCPU"),
            (True, False, "OCL", set(), "RTPATHCPU"),
        ):
            with self.subTest(selected=selected, reference=reference, device=device, built=built):
                vp.bidir_gpu_connections, self.bidir, vp.device, self.built = (
                    selected, reference, device, built
                )
                engine, props = self.render_config()
                self.assertEqual(engine, expected)
                self.assertNotIn("path.vertexconnection.enable", props)

        vp.bidir_gpu_connections = True
        self.config.engine, self.built = "PATH", {"VULKAN"}
        self.assertNotIn("path.vertexconnection.enable", self.render_config()[1])

    def test_panel_and_export_report_the_same_fallback(self):
        draw = load_functions("ui/render/viewport.py", ("draw",), dict(icons=NS(ERROR=0)),
                              owner="SUPERLUXCORE_RENDER_PT_viewport_settings")["draw"]
        labels = []
        layout = NS(label=lambda **kwargs: labels.append(kwargs["text"]),
                    prop=lambda *args, **kwargs: None)
        layout.column = lambda **kwargs: layout
        self.scene.superluxcore.config = NS(engine="PATH", use_tiles=True)
        self.scene.superluxcore.viewport.use_infill = True

        for backend in ("VULKAN", "CUDA"):
            self.backend = backend
            labels.clear()
            draw(NS(layout=layout), NS(scene=self.scene))
            engine, _ = self.render_config()
            if backend == "VULKAN":
                self.assertEqual((engine, labels), ("RTPATHOCL", []))
            else:
                self.assertEqual(engine, "RTPATHCPU")
                self.assertIn(labels[0], self.warnings[-1])

    def test_sessionless_kernel_probe_uses_the_exported_devices(self):
        self.config.min_epsilon, self.config.max_epsilon = 1e-5, 0.1
        self.scene.superluxcore.config = self.config
        worker = NS(is_starting=False, phase="")
        probes = []
        discoveries = []

        def native_devices():
            discoveries.append(True)
            return self.native

        self.devices.get_device_props = native_devices

        def capture(props, scene):
            probes.append(dict(props))
            return NS(HasCachedKernels=lambda: True)

        env = dict(
            _worker=lambda *args: worker, _drain_worker_error=lambda _: None,
            _set_stats=lambda *args: None, convert_viewport_engine=self.export,
            pysuperluxcore=NS(Scene=lambda: NS(Parse=lambda props: None), RenderConfig=capture),
            utils=NS(luxutils=NS(create_props=lambda prefix, values: dict(values)),
                     get_addon_preferences=lambda _: NS(gpu_backend=self.backend)))
        view_draw = load_functions("engine/viewport.py", ("view_draw",), env)["view_draw"]

        for debug in (False, True):
            with self.subTest(opencl_cpu_debug=debug):
                self.debug.enabled = self.debug.use_opencl_cpu = debug
                self.built = {"OPENCL"} if debug else {"VULKAN"}
                engine = NS(session=None, framebuffer=None, viewport_fatal_error=None,
                            kernel_check_cache=None, tag_redraw=lambda: None, tag_update=lambda: None)
                probes.clear()
                discoveries.clear()
                context = NS(scene=self.scene)
                graph = NS(scene_eval=self.scene)
                view_draw(engine, context, graph)
                view_draw(engine, context, graph)
                self.assertEqual(len(probes), 1)
                self.assertEqual(len(discoveries), 1)
                gpu_fields = {key: val for key, val in probes[0].items()
                              if key in {"opencl.devices.select", "opencl.cpu.use", "opencl.gpu.use"}}
                expected = {"opencl.cpu.use": debug, "opencl.gpu.use": not debug}
                if not debug:
                    expected["opencl.devices.select"] = "00100"
                self.assertEqual(gpu_fields, expected)

    def test_opencl_cpu_debug_uses_its_own_backend(self):
        self.debug.enabled = self.debug.use_opencl_cpu = True
        self.built = {"OPENCL"}
        engine, props = self.render_config()
        self.assertEqual(engine, "RTPATHOCL")
        self.assertTrue(props["opencl.cpu.use"])
        self.assertFalse(props["opencl.gpu.use"])
        self.assertNotIn("opencl.devices.select", props)
        self.native = DeviceProps(["OPENCL_GPU"])
        self.assertEqual(self.render_config()[0], "RTPATHCPU")
        self.assertIn("No OpenCL CPU device", self.warnings[-1])


if __name__ == "__main__":
    unittest.main()
