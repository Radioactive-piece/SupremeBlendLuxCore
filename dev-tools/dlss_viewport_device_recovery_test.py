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

        # Exercise the add-on's worker function; Blender imports at module scope
        # are unavailable to standalone Python.
        source = ROOT / 'engine/viewport.py'
        fn = next(node for node in ast.parse(source.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name == '_worker')
        utils = SimpleNamespace(in_material_shading_mode=lambda _: False,
                                is_valid_camera=lambda _: False, using_bidir_in_viewport=lambda _: False)
        env = dict(os=os, dlss_viewport=self.dlss, replace=replace, utils=utils,
                   bpy=SimpleNamespace(path=SimpleNamespace(abspath=os.path.abspath)),
                   get_addon_preferences=lambda _: self.prefs)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), env)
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
