import bpy
from bpy.props import StringProperty, CollectionProperty, BoolProperty
from bpy.types import PropertyGroup
import pysuperluxcore
from ..utils import get_addon_preferences


class SuperLuxCoreOpenCLDevice(PropertyGroup):
    enabled: BoolProperty(default=True)
    name: StringProperty()
    type: StringProperty()


class SuperLuxCoreDeviceSettings(PropertyGroup):
    # A collection of devices (can be enabled/disabled and have a name and type)
    devices: CollectionProperty(type=SuperLuxCoreOpenCLDevice)
    # To check on .blend file loading if the devices are correct for this computer
    devices_hash: StringProperty()

    use_native_cpu: BoolProperty(name="Use CPUs", default=True,
                                 description="Use native C++ threads on the CPU (hybrid rendering)")

    def init_devices(self, device_props):
        print("Updating device list")
        # Set hash here so it is also set when user forces init with operator
        new_devices_hash = self.get_devices_hash_str(device_props)
        self.devices_hash = new_devices_hash

        self.devices.clear()

        for prefix in device_props.GetAllUniqueSubNames("opencl.device"):
            new = self.devices.add()
            new.name = device_props.Get(prefix + ".name").GetString()
            new.type = device_props.Get(prefix + ".type").GetString()
            

    def update_devices_if_necessary(self):
        device_props = self.get_device_props()
        new_devices_hash = self.get_devices_hash_str(device_props)

        if self.devices_hash != new_devices_hash:
            self.init_devices(device_props)
            return True
        return False

    def get_devices_hash_str(self, device_props):
        return str(device_props)

    def _selection_for_type(self, device_type):
        if self.devices:
            return "".join(
                "1" if device.enabled and device.type == device_type else "0"
                for device in self.devices
            )

        # A new scene can reach view_draw before load_post populates its RNA
        # collection. Read device descriptions without mutating Blender data.
        props = self.get_device_props()
        prefixes = props.GetAllUniqueSubNames("opencl.device")
        return "".join(
            "1" if props.Get(f"opencl.device.{index}.type").GetString() == device_type else "0"
            for index in range(len(prefixes))
        )

    def devices_to_selection_string(self):
        if not self.devices:
            return ""  # Preserve the renderer default for non-viewport exports.
        backend = get_addon_preferences(bpy.context).gpu_backend
        return self._selection_for_type(f"{backend}_GPU")

    def viewport_gpu_selection(self, context, scene):
        """Return the native device mask and an actionable CPU-fallback reason."""
        debug = scene.superluxcore.debug
        opencl_cpu = debug.enabled and debug.use_opencl_cpu
        backend = "OPENCL" if opencl_cpu else get_addon_preferences(context).gpu_backend
        flag = "compile.LUXRAYS_ENABLE_" + backend
        try:
            if not pysuperluxcore.GetPlatformDesc().Get(flag, [False]).GetBool():
                return "", f"{backend} is unavailable in this renderer build"

            if opencl_cpu:
                # Debugging selects OpenCL CPUs through opencl.cpu.use and
                # intentionally ignores the ordinary GPU toggles.
                props = self.get_device_props()
                for prefix in props.GetAllUniqueSubNames("opencl.device"):
                    if props.Get(prefix + ".type").GetString() == "OPENCL_CPU":
                        return "", ""
                return "", "No OpenCL CPU device is available for GPU debugging"

            selection = self._selection_for_type(f"{backend}_GPU")
        except RuntimeError as exc:
            return "", f"Cannot enumerate {backend} devices: {exc}"

        if "1" not in selection:
            return "", f"No enabled {backend} GPU; check Render Devices or choose another backend"
        return selection, ""

    def get_gpu_devices(self, context):
        gpu_backend = get_addon_preferences(context).gpu_backend
        if gpu_backend == "OPENCL":
            return [device for device in self.devices if device.type == "OPENCL_GPU"]
        elif gpu_backend == "CUDA":
            return [device for device in self.devices if device.type == "CUDA_GPU"]
        elif gpu_backend == "METAL":
            return [device for device in self.devices if device.type == "METAL_GPU"]
        elif gpu_backend == "VULKAN":
            return [device for device in self.devices if device.type == "VULKAN_GPU"]
        else:
            raise Exception("Unknown GPU Backend")

    def get_device_props(self):
        """
        Returns pysuperluxcore.Properties() of the following form:
        
        opencl.device.0.platform.name = "NVIDIA Corporation
        opencl.device.0.platform.version = "OpenCL 1.2 CUDA 10.2.141
        opencl.device.0.name = "GeForce RTX 2080"
        opencl.device.0.type = "OPENCL_GPU"
        opencl.device.0.units = 46
        opencl.device.0.clock = 1815
        opencl.device.0.nativevectorwidthfloat = 1
        opencl.device.0.maxmemory = 8366784512
        opencl.device.0.maxmemoryallocsize = 2091696128
        opencl.device.0.localmemory = 49152
        opencl.device.0.constmemory = 65536
        opencl.device.1.platform.name = "Intel(R) Corporation
        opencl.device.1.platform.version = "OpenCL 2.1 LINUX
        opencl.device.1.name = "AMD Ryzen 7 2700X Eight-Core Processor         "
        opencl.device.1.type = "OPENCL_CPU"
        opencl.device.1.units = 16
        opencl.device.1.clock = 0
        opencl.device.1.nativevectorwidthfloat = 8
        opencl.device.1.maxmemory = 33686577152
        opencl.device.1.maxmemoryallocsize = 8421644288
        opencl.device.1.localmemory = 32768
        opencl.device.1.constmemory = 131072
        """
        return pysuperluxcore.GetOpenCLDeviceDescs()
