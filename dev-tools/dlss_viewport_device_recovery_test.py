"""Exercise viewport configuration across CUDA discovery changes without Blender or a GPU."""
import ast
import os
import sys
import unittest
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class ViewportDeviceRecoveryTest(unittest.TestCase):
    def setUp(self):
        runtime = TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        self.native = Mock()
        self.compiled = self.native.GetPlatformDesc.return_value.Get.return_value.GetBool
        self.compiled.return_value = True
        self.devices = self.native.GetOpenCLDeviceDescs.return_value
        self.devices.GetAllUniqueSubNames.return_value = []
        self.devices.Get.return_value.GetString.return_value = 'CUDA_GPU'

        spec = spec_from_file_location('addon.dlss_viewport', ROOT / 'engine/dlss_viewport.py')
        self.dlss = module_from_spec(spec)
        helper = SimpleNamespace(CUDADLSS=Mock(), DLSSUnavailable=RuntimeError,
                                 DLSS_PRESETS={'DEFAULT': 0}, _library_path=Mock(return_value=Path(sys.executable)))
        modules = {'pysuperluxcore': self.native, 'numpy': Mock(),
                   'addon.dlss': helper, spec.name: self.dlss}
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.dlss)
        self.now = 0.
        self.dlss.monotonic = lambda: self.now
        self.dlss.configuration = Mock(wraps=self.dlss.configuration)
        self.settings = SimpleNamespace(use_denoiser=True, denoiser='DLSS', device='OCL')
        self.prefs = SimpleNamespace(gpu_backend='CUDA', dlss_library='', dlss_runtime=runtime.name)
        scene = SimpleNamespace(superluxcore=SimpleNamespace(viewport=self.settings), camera=None)
        self.context = SimpleNamespace(scene=scene)
        self.worker = Mock()
        self.worker._dlss_signature = (None, '')
        self.worker.configure_dlss.side_effect = self.configure
        self.engine = SimpleNamespace(session_worker=self.worker, session=None)

        # Exercise the add-on's viewport callbacks; Blender imports at module scope
        # are unavailable to standalone Python.
        source = ROOT / 'engine/viewport.py'
        names = {'_worker', '_submit_config_update', '_dlss_interaction_active',
                 '_dlss_render_size', '_with_dlss_resize', 'view_draw', 'view_update'}
        functions = [node for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        utils = SimpleNamespace(in_material_shading_mode=lambda _: False,
                                is_valid_camera=lambda _: False, using_bidir_in_viewport=lambda _: False)
        env = dict(os=os, dlss_viewport=self.dlss, replace=replace, utils=utils,
                   bpy=SimpleNamespace(path=SimpleNamespace(abspath=os.path.abspath)),
                   get_addon_preferences=lambda _: self.prefs, time=lambda: self.now,
                   _interaction_film_scale=lambda _: 1, _DYN_RES_TAIL_S=.4,
                   _drain_worker_error=lambda _: None, SuperLuxCoreErrorLog=Mock(),
                   _schedule_startup_redraw=Mock(), _set_stats=Mock(),
                   export=SimpleNamespace(Change=SimpleNamespace(
                       CONFIG=1, REQUIRES_SCENE_EDIT=2, REQUIRES_SESSION_PARSE=4)))
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), env)
        self.env = env
        self.draw = lambda: env['_worker'](self.engine, self.context)

    def configure(self, options, reason=''):
        self.worker._dlss_signature = (options, reason)

    def test_unchanged_settings_recover_once_after_enumeration_succeeds(self):
        self.draw()
        self.assertIsNone(self.worker._dlss_signature[0])
        for self.now in (.1, .99, 1., 1.9):
            self.draw()
        self.assertEqual(self.native.GetOpenCLDeviceDescs.call_count, 2)
        self.assertEqual(self.worker.configure_dlss.call_count, 1)
        self.devices.GetAllUniqueSubNames.return_value = ['opencl.device.0']
        self.now = 2.
        self.draw()
        self.assertIsInstance(self.worker._dlss_signature[0], self.dlss.DLSSViewportOptions)
        self.now = 60.
        self.draw()
        self.assertEqual(self.native.GetOpenCLDeviceDescs.call_count, 3)
        self.assertEqual(self.worker.configure_dlss.call_count, 2)

    def run_live_recovery(self, mode, starting, *, redraw=False, guides_active=False):
        class Props(dict):
            def Get(self, key):
                return SimpleNamespace(GetString=lambda: self[key])

            def Set(self, values):
                self.update(values)

        self.settings.dlss_render_mode = mode
        self.env['utils'].calc_filmsize = lambda *_: (300, 180)
        self.env['pysuperluxcore'] = SimpleNamespace(
            Properties=Props, Property=lambda k, v: {k: v})
        self.worker.dlss_status = ''
        self.worker.is_starting = starting
        self.worker.scene_light_count = None
        self.native.DenoisingImagePipeline.supports_upscaling.return_value = True
        self.engine.viewport_fatal_error = None
        self.engine._engine_type = 'RTPATHCPU'
        self.engine.framebuffer = Mock()
        self.engine.framebuffer.needs_replacement.return_value = False
        self.engine.tag_redraw = Mock()
        self.engine._dlss_configuration_key = None
        self.engine.session = None if starting else object()
        self.engine.exporter = Mock()
        initial = Props({'renderengine.type': 'RTPATHCPU', 'film.width': 300,
                         'film.height': 180})
        self.engine.exporter.get_restart_config_props.return_value = initial
        self.draw()
        self.assertIsNone(self.worker._dlss_signature[0])

        # The normal main-thread exporter refreshes the cached native props
        # only after _worker() has observed the new CUDA device.
        gpu = Props(initial)
        gpu.update({'renderengine.type': 'RTPATHOCL', 'rtpath.denoisingframes.enable': True})
        if guides_active:
            # The native exporter discovered the device before the display
            # worker did. The film still needs the newly requested SR scale.
            self.engine.exporter.get_restart_config_props.return_value = gpu
            self.engine._engine_type = 'RTPATHOCL'

        def get_changes(*_):
            changed = self.engine.exporter.get_restart_config_props.return_value != gpu
            self.engine.exporter.get_restart_config_props.return_value = gpu
            return int(changed)

        self.engine.exporter.get_changes.side_effect = get_changes
        self.engine.exporter.get_viewport_changes.side_effect = get_changes
        depsgraph = SimpleNamespace(scene_eval=self.context.scene)

        def update():
            self.env['view_update'](self.engine, self.context, depsgraph)

        def tick():
            callback = self.env['view_draw' if redraw else 'view_update']
            callback(self.engine, self.context, depsgraph)

        self.devices.GetAllUniqueSubNames.return_value = ['opencl.device.0']
        self.now = 2.
        if starting:
            tick()
            self.worker.submit_config.assert_not_called()
            self.engine.exporter.get_changes.assert_not_called()
            self.engine.exporter.get_viewport_changes.assert_not_called()
            self.engine.session = object()
            self.worker.is_starting = False
        tick()
        update()
        self.worker.submit_config.assert_called_once()
        props = self.worker.submit_config.call_args.args[0]
        self.assertEqual(self.engine._engine_type, 'RTPATHOCL')
        self.assertTrue(props['rtpath.denoisingframes.enable'])
        self.assertEqual((props['film.width'], props['film.height']),
                         self.dlss.render_size((300, 180), mode))
        self.assertEqual((gpu['film.width'], gpu['film.height']), (300, 180))

    def test_native_recovery_of_active_cpu_session(self):
        self.run_live_recovery('NATIVE', False)

    def test_quality_recovery_of_active_cpu_session(self):
        self.run_live_recovery('QUALITY', False)

    def test_quality_recovery_while_cpu_session_starts(self):
        self.run_live_recovery('QUALITY', True, redraw=True)

    def test_quality_recovery_with_already_coherent_export(self):
        self.run_live_recovery('QUALITY', False, guides_active=True)

    def test_build_without_cuda_is_permanent(self):
        self.compiled.return_value = False
        self.draw()
        self.now = 5.
        self.draw()
        self.assertIsNone(self.worker._dlss_signature[0])
        self.assertEqual(self.compiled.call_count, 1)
        self.native.GetOpenCLDeviceDescs.assert_not_called()

    def test_runtime_failure_after_recovery_is_permanent(self):
        self.prefs.dlss_runtime = str(Path(self.prefs.dlss_runtime) / 'missing')
        self.draw()
        self.devices.GetAllUniqueSubNames.return_value = ['opencl.device.0']
        for self.now in (1., 5., 10.):
            self.draw()
        self.assertIn('runtime', self.worker._dlss_signature[1])
        self.assertEqual(self.dlss.configuration.call_count, 2)
        self.assertEqual(self.native.GetOpenCLDeviceDescs.call_count, 2)

    def test_disabling_dlss_cancels_recovery(self):
        self.draw()
        self.settings.use_denoiser = False
        self.now = 5.
        self.draw()
        self.assertEqual(self.worker._dlss_signature, (None, ''))
        self.native.GetOpenCLDeviceDescs.assert_called_once()


if __name__ == '__main__':
    unittest.main()
