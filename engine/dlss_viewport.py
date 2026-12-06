"""Optional viewport backend configuration. No Blender or graphics imports."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from time import monotonic

import pysuperluxcore
import numpy as np

from .dlss import CUDADLSS, DLSSUnavailable, DLSS_PRESETS, _library_path

DLSS_RENDER_MODES = {'NATIVE': 1., 'QUALITY': 2. / 3., 'PERFORMANCE': .5}
CUDA_DEVICE_NOT_FOUND = 'DLSS is waiting for an available NVIDIA RTX device'
_CUDA_ENUMERATION_FAILED = 'DLSS could not enumerate devices: '


def waiting_for_cuda(reason):
    return reason == CUDA_DEVICE_NOT_FOUND or reason.startswith(_CUDA_ENUMERATION_FAILED)


def render_size(size, mode='NATIVE'):
    scale = DLSS_RENDER_MODES[mode]
    return tuple(max(16, int(round(value * scale))) for value in size)


@dataclass(frozen=True)
class DLSSViewportOptions:
    library: str
    runtime: str
    cache: str
    channels: int = 4
    preset: str = 'DEFAULT'
    render_mode: str = 'NATIVE'
    output_size: tuple = None
    trace_reduction: int = 1  # Final-render policy; viewport always uses 1.
    cuda_device: int = 0

    def input_size(self, size):
        return render_size(size, self.render_mode)

    def backend(self):
        budget = 512 * 1024**2
        if self.output_size is not None:
            # Reserve enough for a same-scene full-resolution fallback too.
            width, height = (self.output_size if self.trace_reduction > 1
                             else self.input_size(self.output_size))
            budget = max(budget, width * height * 84 + self.output_size[0] * self.output_size[1] * 32)
            if budget > 1024**3:
                raise DLSSUnavailable('DLSS upscaling buffers exceed the 1 GiB budget')
        return CUDADLSS(self.runtime, self.cache, device=self.cuda_device, library=self.library,
                        preset=self.preset, memory_limit=budget)

    def postprocessor(self):
        return DLSSViewportPostprocessor(self.channels)


class DLSSViewportPostprocessor:
    def __init__(self, channels):
        self.channels = channels
        self.pipeline = pysuperluxcore.DenoisingImagePipeline()

    def process(self, frame, pixels, reset=False):
        output = self.pipeline.process(frame, pixels, reset=reset)
        # Pack opaque RGB off the UI thread, just like ordinary film reads.
        return output if self.channels == 4 else np.ascontiguousarray(output[:, :, :3])


def _query_cuda_indices():
    """Numeric hardware-mask indices, in CUDA driver ordinal order."""
    try:
        if not pysuperluxcore.GetPlatformDesc().Get('compile.LUXRAYS_ENABLE_CUDA').GetBool():
            return (), 'This renderer was built without NVIDIA CUDA support'
        if not hasattr(pysuperluxcore, 'DenoisingImagePipeline'):
            return (), 'DLSS requires an updated renderer installation'
        try:
            devices = pysuperluxcore.GetOpenCLDeviceDescs()
        except RuntimeError as error:
            # The native call can fail before the driver can list its devices.
            return (), _CUDA_ENUMERATION_FAILED + str(error)
        count = len(devices.GetAllUniqueSubNames('opencl.device'))
        # The renderer appends every cuDeviceGet(i) result in ordinal order,
        # alongside descriptors for other APIs. Those aliases have no CUDA ordinal.
        indices = tuple(i for i in range(count)
                        if devices.Get(f'opencl.device.{i}.type').GetString() == 'CUDA_GPU')
        return (indices, '') if indices else ((), CUDA_DEVICE_NOT_FOUND)
    except (RuntimeError, KeyError) as error:
        return (), str(error)


def _cuda_indices():
    # Viewport conversion runs on every draw. Cache native driver enumeration
    # for a second, including failures, so delayed devices can recover.
    key = (pysuperluxcore, pysuperluxcore.GetPlatformDesc,
           pysuperluxcore.GetOpenCLDeviceDescs,
           getattr(pysuperluxcore, 'DenoisingImagePipeline', None))
    cached = getattr(_cuda_indices, '_discovery', None)
    if cached is not None and cached[0] == key and monotonic() < cached[1]:
        return cached[2]
    result = _query_cuda_indices()
    _cuda_indices._discovery = (key, monotonic() + 1., result)
    return result


def _selected_cuda_device(device_mask):
    if device_mask and '1' not in device_mask:
        return None, 'No CUDA GPU is enabled for the viewport'
    indices, reason = _cuda_indices()
    for ordinal, index in enumerate(indices):
        if not device_mask or (index < len(device_mask) and device_mask[index] == '1'):
            return ordinal, ''
    return None, reason or CUDA_DEVICE_NOT_FOUND


def producer_available(backend='CUDA', device_mask=''):
    if backend != 'CUDA':
        return False, 'DLSS requires the NVIDIA CUDA backend; ordinary render active'
    ordinal, reason = _selected_cuda_device(device_mask)
    return ordinal is not None, reason


def configuration(library='', runtime='', preset='DEFAULT', render_mode='NATIVE', device_mask=''):
    """Resolve immutable paths without creating a CUDA/NGX context."""
    try:
        if not isinstance(preset, str) or preset not in DLSS_PRESETS:
            return None, 'Unknown DLSS model preset'
        if render_mode not in DLSS_RENDER_MODES:
            return None, 'Unknown DLSS render scale'
        ordinal, reason = _selected_cuda_device(device_mask)
        if ordinal is None:
            return None, reason
        if render_mode != 'NATIVE' and not getattr(
                getattr(pysuperluxcore, 'DenoisingImagePipeline', object), 'supports_upscaling', lambda: False)():
            return None, 'DLSS upscaling requires an updated renderer installation'
        native = _library_path(library or None)
        runtime = runtime or os.environ.get('SUPERLUXCORE_DLSS_RUNTIME', '')
        if not runtime:
            # Optional packages can put the licensed runtime beside the helper.
            for folder in [native.parent/'dlss-runtime', native.parent]:
                if any(folder.glob('libnvidia-ngx-dlssd.so*')) or (folder/'nvngx_dlssd.dll').is_file():
                    runtime = str(folder)
                    break
        if not runtime or not Path(runtime).is_absolute() or not Path(runtime).is_dir():
            return None, 'The optional NVIDIA DLSS runtime is not installed'
        cache = os.environ.get('SUPERLUXCORE_DLSS_CACHE')
        if not cache:
            if sys.platform == 'win32':
                base = Path(os.environ.get('LOCALAPPDATA', Path.home()/'AppData/Local'))
            elif sys.platform == 'darwin':
                base = Path.home()/'Library/Caches'
            else:
                base = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))
            cache = str(base/'SuperLuxCore/DLSS')
        return DLSSViewportOptions(str(native), runtime, cache, preset=preset,
                                   render_mode=render_mode, cuda_device=ordinal), ''
    except (DLSSUnavailable, RuntimeError, KeyError) as error:
        return None, str(error)
