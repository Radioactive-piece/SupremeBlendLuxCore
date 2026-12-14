"""Replay viewport geometry updates with distinct original and evaluated data.

The production ObjectCache2.diff/update and RecordedScene run without Blender.
Synthetic depsgraph notifications and mesh samples stand in for Blender RNA
and the native mesh converter. Run: python3 dev-tools/viewport_animated_geometry_test.py
"""
import ast
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
RecordedScene = runpy.run_path(str(ROOT / "export/recorded_scene.py"))["RecordedScene"]


class ID:
    def __init__(self, name, original=None):
        self.name = name
        self.original = original if original is not None else self

    def as_pointer(self):
        return id(self)


class Mesh(ID):
    pass


class Object(ID):
    type = "MESH"
    particle_systems = ()
    superluxcore = NS(proxy_filepath="")
    matrix_world = None

    def __init__(self, name, data, z=0.0, original=None):
        super().__init__(name, original)
        self.data = data
        self.z = z

    def visible_in_viewport_get(self, space):
        return True


class GeometryUpdateTest(unittest.TestCase):
    def setUp(self):
        # Two modifier-evaluated owners share one original mesh. A linked
        # library supplies a different mesh with precisely the same name.
        self.shared = Mesh("Wing")
        self.linked = Mesh("Wing")
        self.objects = []
        for name, data in (("left", self.shared), ("right", self.shared), ("other", self.linked)):
            original = Object(name, data)
            self.objects.append(Object(name, Mesh(name + " deformed", data), original=original))
        self.instances = []
        self.normal_changed = set()
        types = NS(Object=Object, Mesh=Mesh, Scene=type("Scene", (), {}))
        for name in ("Curve", "Curves", "Volume", "PointCloud"):
            setattr(types, name, type(name, (ID,), {}))
        source = ROOT / "export/caches/object_cache.py"
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == "ObjectCache2")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("diff", "update")]
        env = dict(
            bpy=NS(types=types), MESH_OBJECTS={"MESH"}, supports_live_transform=lambda _: True,
            utils=NS(is_obj_visible=lambda _: True, is_instance_visible=lambda *args: True,
                     make_key_from_instance=lambda instance: instance.key, make_object_id=lambda _: 1,
                     visible_to_camera=lambda *args: True),
            normal_map_attributes=NS(changed=lambda obj: obj.name in self.normal_changed),
            mesh_converter=NS(convert=self.convert),
        )
        exec(compile(ast.Module(methods, []), str(source), "exec"), env)
        self.cache = type("Cache", (), {n.name: env[n.name] for n in methods})()
        self.cache.volume_scene_frame = 1
        self.cache.exported_meshes = {}
        self.cache._get_mesh_key = lambda obj, instanced: obj.name
        self.cache._flush_pointcloud_duplicates = lambda scene: None
        self.context = NS(space_data=None)
        self.exporter = NS(material_cache=NS(changed_materials=[]))

    @staticmethod
    def convert(obj, key, depsgraph, scene, viewport, instanced, transform):
        scene.DefineMesh(key, ((0.0, 0.0, obj.z),), ())
        return NS(mesh_definitions=[])

    def update(self, ids, frame=1):
        updates = [NS(id=block, is_updated_geometry=changed) for block, changed in ids]
        tag = {Object: "OBJECT", Mesh: "MESH"}
        graph = NS(objects=self.objects, object_instances=self.instances, updates=updates,
                   scene=NS(frame_current=frame),
                   id_type_updated=lambda name: any(tag.get(type(update.id)) == name for update in updates))
        self.assertTrue(self.cache.diff(graph))
        recorded = RecordedScene()
        self.cache.update(self.exporter, graph, recorded, None, self.context)
        return [(args[0], args[1][0][-1]) for method, args, _ in recorded.drain() if method == "DefineMesh"]

    def test_mesh_only_advance_and_scrub(self):
        for frame in (1, 2, 1):
            self.objects[0].z, self.objects[1].z = frame, -frame
            self.assertCountEqual(self.update([(Mesh("evaluated data", self.shared), True)], frame),
                                  [("left", frame), ("right", -frame)])

    def test_mixed_tags_do_not_repeat_or_cross_linked_libraries(self):
        self.normal_changed = {"left"}
        self.objects[2].data.name = self.shared.name
        ops = self.update([(self.shared, True), (self.objects[0], True), (self.shared, True),
                           (self.objects[2], False)])
        self.assertCountEqual(ops, [("left", 0), ("right", 0)])

    def test_existing_instances_rebind_only_the_deformed_meshes(self):
        self.cache.exported_objects = {}
        rebound = []
        self.cache._convert_obj = lambda exporter, instance, *args: rebound.append(instance.key)
        for key, obj in zip(("a", "b", "c", "untouched"),
                            (self.objects[0], self.objects[0], self.objects[1], self.objects[2])):
            self.instances.append(NS(key=key, object=obj, matrix_world=None, particle_system=None))
            self.cache.exported_objects[key] = NS(transform=None, obj_id=1, visible_to_camera=True)

        self.update([(self.shared, True)])
        self.assertCountEqual(rebound, ["a", "b", "c"])

    def test_transform_does_not_redefine_geometry(self):
        self.assertEqual(self.update([(self.objects[0], False)]), [])

    def test_direct_object_and_shader_tangent_notifications(self):
        self.normal_changed = {"right"}
        self.assertCountEqual(self.update([(self.objects[0], True)]), [("left", 0), ("right", 0)])


if __name__ == "__main__":
    unittest.main()
