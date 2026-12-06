"""Measure one CUDA vertex-connection viewport session, both sides of a camera edit.

With the patched add-on installed, run in an isolated Blender user profile:
  blender -b --python-exit-code 1 --python dev-tools/viewport_vertex_connection_bench.py -- --output-dir results

Add --ray-reconstruction to request real NGX output from this same session.
Add --save-rr-packets to retain each pose's native input for numeric replay.
A cold native start took 29 minutes on an NVIDIA L4. Budget time for setup too.
Each film-read timeout starts after Start or EndSceneEdit returns. The script
never clears the native kernel cache. Use a new output directory for each run.
The results describe the exported transport, samples and actual images. Neither
light-path counts nor a finished image measure successful vertex connections.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace
import zlib

import numpy as np


WIDTH, HEIGHT = 128, 96
CARD_ID = 741
EMISSION = (.6, .5, .4)
PACKAGE = "bl_ext.user_default.superluxcore"


def marker_position(rgb, object_ids):
    """An emissive card of known area and radiance distinguishes the two views."""
    visible = object_ids == CARD_ID
    if not np.isfinite(rgb).all() or np.count_nonzero(visible) < 80:
        return None
    if not np.allclose(np.median(rgb[visible], axis=0), EMISSION, rtol=.15, atol=.02):
        return None
    return float(np.nonzero(visible)[1].mean())


def matches_view(center, previous):
    if center is None:
        return False
    if previous is None:
        return abs(center - (WIDTH - 1) / 2) < WIDTH * .06
    return abs(center - previous) >= WIDTH * .12


def save_image(directory, name, pixels):
    """Save unmodified numeric pixels and a viewable tone-mapped RGB preview."""
    np.save(directory / (name + ".npy"), pixels)
    rgb = np.maximum(pixels[::-1, :, :3].astype(np.float64), 0)
    display = np.rint(255 * (rgb / (1 + rgb)) ** (1 / 2.2)).astype(np.uint8)
    height, width = display.shape[:2]

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + row.tobytes() for row in display)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    (directory / (name + ".png")).write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def create_scene(slc):
    scene = slc.Scene()
    quads = {
        "floor": ("gray", [(-5, -5, 0), (5, -5, 0), (5, 5, 0), (-5, 5, 0)]),
        "card": ("patch", [(-.55, -.55, .07), (.55, -.55, .07), (.55, .55, .07), (-.55, .55, .07)]),
        "lamp": ("lamp", [(-1.9, -.7, 2.5), (-1.9, .7, 2.5), (-.9, .7, 2.5), (-.9, -.7, 2.5)]),
        "baffle": ("gray", [(-.65, -2, 0), (-.65, 2, 0), (-.65, 2, 2.25), (-.65, -2, 2.25)]),
        "reflector": ("gray", [(-3, 1.05, 0), (2, 1.05, 0), (2, 1.05, 3), (-3, 1.05, 3)]),
    }
    props = slc.Properties()
    props.SetFromString(
        "scene.camera.lookat.orig = 0 0 5\nscene.camera.lookat.target = 0 0 0\n"
        "scene.camera.up = 0 1 0\nscene.camera.fieldofview = 37\n"
        "scene.materials.gray.type = matte\nscene.materials.gray.kd = .65 .62 .55\n"
        "scene.materials.patch.type = matte\nscene.materials.patch.kd = 0 0 0\n"
        "scene.materials.lamp.type = matte\nscene.materials.lamp.kd = 0 0 0\n"
        "scene.materials.lamp.emission = 3 3 3")
    props.Set(slc.Property("scene.materials.patch.emission", list(EMISSION)))
    for name, (material, vertices) in quads.items():
        mesh = name + "_mesh"
        scene.DefineMesh(mesh, vertices, [(0, 1, 2), (0, 2, 3)], None, None, None, None, None)
        props.Set(slc.Property("scene.objects." + name + ".shape", [mesh]))
        props.Set(slc.Property("scene.objects." + name + ".material", [material]))
    props.Set(slc.Property("scene.objects.card.id", [CARD_ID]))
    scene.Parse(props)
    return scene


def exported_config(bpy, slc, rr, emit):
    prefs = bpy.context.preferences.addons[PACKAGE].preferences
    prefs.gpu_backend = 'CUDA'
    scene = bpy.context.scene
    props = scene.superluxcore
    props.devices.use_native_cpu = False
    props.config.engine = 'BIDIR'
    props.config.spectral_enable = False
    props.viewport.device = 'OCL'
    props.viewport.use_bidir = False
    props.viewport.bidir_gpu_connections = True
    props.viewport.reduce_resolution_on_edit = False
    props.viewport.use_denoiser = rr
    if rr:
        props.viewport.denoiser = 'DLSS'
    space = SimpleNamespace(shading=SimpleNamespace(type='RENDERED'), use_render_border=False,
                            render_border_min_x=0., render_border_min_y=0.,
                            render_border_max_x=1., render_border_max_y=1.)
    context = SimpleNamespace(scene=scene, preferences=bpy.context.preferences, space_data=space,
                              region_data=SimpleNamespace(view_perspective='PERSP'),
                              region=SimpleNamespace(width=WIDTH, height=HEIGHT))
    exported = {}
    convert = importlib.import_module(PACKAGE + ".export.config").convert_viewport_engine
    engine, sampler = convert(context, scene, exported, props.config)
    desc = props.devices.get_device_props()
    selected = []
    device_mask = exported.get("opencl.devices.select", "")
    for index, flag in enumerate(device_mask):
        if flag == "1":
            prefix = f"opencl.device.{index}."
            selected.append((desc.Get(prefix + "name").GetString(), desc.Get(prefix + "type").GetString()))
    emit("routing", engine=engine, sampler=sampler, selected_devices=selected, device_mask=device_mask,
         blender=bpy.app.version_string, vertex_connection=exported.get("path.vertexconnection.enable"),
         light_tracing=exported.get("path.lighttracing.enable"),
         shared_depth=exported.get("path.pathdepth.total"),
         coherent=exported.get("rtpath.denoisingframes.enable", False))
    if (engine != 'RTPATHOCL' or not selected or any(kind != "CUDA_GPU" for _, kind in selected)
            or exported.get('opencl.native.threads.count') != 0
            or not exported.get('path.vertexconnection.enable') or not exported.get('path.lighttracing.enable')
            or exported.get('path.lighttracing.only') is not False):
        raise RuntimeError("Exporter did not select the requested CUDA camera/light vertex preview")
    if rr and not exported.get("rtpath.denoisingframes.enable"):
        raise RuntimeError("Exporter could not enable independent CUDA frames")
    config = slc.Properties()
    for key, value in exported.items():
        config.Set(slc.Property(key, list(value) if isinstance(value, tuple) else value))
    config.SetFromString(
        f"renderengine.type = {engine}\nsampler.type = {sampler}\nrenderengine.seed = 1\n"
        f"film.width = {WIDTH}\nfilm.height = {HEIGHT}\n"
        "film.outputs.0.type = RGB\nfilm.outputs.0.filename = unused.exr\n"
        "film.outputs.1.type = OBJECT_ID\nfilm.outputs.1.filename = unused-id.png\n"
        "rtpath.resolutionreduction.preview = 1\nrtpath.resolutionreduction = 1")
    return config, prefs, device_mask


def read_view(session, slc, label, directory, phase_start, start, timeout, previous, emit):
    film = session.GetFilm()
    rgb = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    ids = np.zeros((HEIGHT, WIDTH), np.uint32)
    first = None
    eye = light = 0
    center = None
    diagnostic_time = None
    saved_nonblack = False
    deadline = phase_start + timeout
    sample_seen = False
    while time.monotonic() < deadline:
        session.UpdateStats()
        stats = film.GetStats()
        eye = stats.Get("stats.film.total.eye.samplecount").GetFloat()
        light = stats.Get("stats.film.total.light.samplecount").GetFloat()
        now = time.monotonic()
        diagnostic_due = diagnostic_time is None or now - diagnostic_time >= 15
        if eye > 0 or diagnostic_due:
            film.GetOutputFloat(slc.FilmOutputType.RGB, rgb.ravel(), 0, False)
            film.GetOutputUInt(slc.FilmOutputType.OBJECT_ID, ids.ravel(), 0, False)
            finite = bool(np.isfinite(rgb).all())
            peak = float(rgb.max()) if finite else None
            nonblack = finite and peak > 0
            if not sample_seen and (eye > 0 or nonblack):
                sample_seen = True
                deadline = min(deadline, now + 150)
            if nonblack and not saved_nonblack:
                np.save(directory / (label + "-first-nonblack-rgb.npy"), rgb)
                np.save(directory / (label + "-first-nonblack-object-id.npy"), ids)
                saved_nonblack = True
                emit("first_nonblack_diagnostic", view=label, rgb_max=peak,
                     eye_samples=eye, light_samples=light, phase_seconds=now-phase_start)
            center = marker_position(rgb, ids)
            if eye > 0 and matches_view(center, previous):
                now = time.monotonic()
                if first is None:
                    first = now
                    emit("first_valid_frame", view=label, phase_seconds=now-phase_start,
                         seconds_from_start=now-start, card_center_x=center)
                if eye >= 16 * WIDTH * HEIGHT and light > 0:
                    save_image(directory, label, rgb)
                    np.save(directory / (label + "-object-id.npy"), ids)
                    emit("image", view=label, phase_seconds=now-phase_start,
                         seconds_from_start=now-start, eye_samples=eye, light_samples=light,
                         card_center_x=center, linear_rgb_sha256=hashlib.sha256(rgb).hexdigest())
                    return center
            # Preserve an actual readback while sampling, including when the outer
            # process deadline expires before the image qualifies.
            now = time.monotonic()
            if diagnostic_due:
                np.save(directory / (label + "-unaccepted-rgb.npy"), rgb)
                np.save(directory / (label + "-unaccepted-object-id.npy"), ids)
                diagnostic_time = now
                mask = ids == CARD_ID
                emit("unaccepted_readback", view=label, eye_samples=eye, light_samples=light,
                     phase_seconds=now-phase_start, finite_rgb=finite, rgb_max=peak,
                     card_pixels=int(mask.sum()), validated_card_x=center,
                     object_id_center_x=float(np.nonzero(mask)[1].mean()) if mask.any() else None,
                     card_median=np.median(rgb[mask], axis=0).tolist() if finite and mask.any() else None)
        time.sleep(.1)
    if diagnostic_time is not None:
        np.save(directory / (label + "-unaccepted-rgb.npy"), rgb)
        np.save(directory / (label + "-unaccepted-object-id.npy"), ids)
    raise TimeoutError(f"{label}: no qualifying readback in {time.monotonic()-phase_start:.1f}s after phase start "
                       f"(eye={eye}, light={light}, card_x={center})")


def read_rr_packet(session, label, last_id, timeout):
    deadline = time.monotonic() + timeout
    expected_x = 0 if label == "initial" else .8
    while time.monotonic() < deadline:
        packet = session.GetDenoisingFrame(last_id, 200)
        if packet is None or packet['frame_id'] <= last_id:
            continue
        last_id = packet['frame_id']
        if (not packet.get('complete') or packet.get('source') != 'renderer_gpu'
                or not packet.get('independent_samples')):
            continue
        # A camera edit can preserve temporal history and the scene epoch.
        # Check the renderer-owned pose of the exact packet we will evaluate.
        origin = np.linalg.solve(packet['world_to_camera'], [0., 0., 0., 1.])
        if not np.allclose(origin, [expected_x, 0., 5., 1.], atol=.002, rtol=0):
            continue
        return packet, origin[:3].tolist()
    raise TimeoutError(f"No complete {label} independent frame from the expected camera pose")


def save_rr_packet(packet, origin, directory, label, emit):
    """Persist the native arrays and JSON metadata. The private lease belongs to the session."""
    arrays = {}
    metadata = {}
    for key, value in packet.items():
        if key == '_frame_lease':
            continue
        if not key.isidentifier() or key in ('file', 'allow_pickle', 'metadata_json'):
            raise ValueError(f"Unexpected native packet key: {key!r}")
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in 'buif':
                raise ValueError(f"Unexpected native array type for {key}: {value.dtype}")
            arrays[key] = value
        else:
            metadata[key] = value
    arrays['metadata_json'] = np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))
    path = directory / (label + "-rr-packet.npz")
    partial = path.with_suffix('.npz.part')
    try:
        with partial.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    emit("rr_packet", view=label, frame_id=packet['frame_id'], scene_epoch=packet['scene_epoch'],
         camera_origin=origin, file=path.name, bytes=path.stat().st_size,
         sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def evaluate_rr(packet, origin, consumer, backend, directory, label, emit):
    before = backend.stats()['frames']
    pixels = consumer.process(packet)
    stats = backend.stats()
    if (stats['frames'] != before + 1 or pixels.shape != (HEIGHT, WIDTH, 4)
            or pixels.dtype != np.float32 or not np.isfinite(pixels).all()
            or pixels[:, :, :3].max() <= 0):
        raise RuntimeError("NGX returned no verified nonblack evaluation")
    save_image(directory, label + "-rr", pixels)
    emit("rr_image", view=label, frame_id=packet['frame_id'], scene_epoch=packet['scene_epoch'],
         camera_origin=origin, frames_before=before,
         frames_after=stats['frames'], evaluate_readback_seconds=stats['evaluate_readback_seconds'],
         rgba_sha256=hashlib.sha256(np.ascontiguousarray(pixels)).hexdigest())


def run(args, emit):
    import bpy
    bpy.ops.preferences.addon_enable(module=PACKAGE)
    import pysuperluxcore as slc
    coherent = args.ray_reconstruction or args.save_rr_packets
    config, prefs, device_mask = exported_config(bpy, slc, coherent, emit)
    scene = create_scene(slc)
    session = slc.RenderSession(slc.RenderConfig(config, scene))
    start = time.monotonic()
    emit("starting")
    with ExitStack() as stack:
        session.Start()
        stack.callback(session.Stop)
        ready = time.monotonic()
        emit("started", startup_seconds=ready-start)
        center = None
        last_id = 0
        consumer = backend = None
        rr_error = None
        pending_evaluations = []

        def ensure_backend():
            nonlocal backend, consumer
            if consumer is None:
                dlss = importlib.import_module(PACKAGE + ".engine.dlss_viewport")
                opts, reason = dlss.configuration(prefs.dlss_library, prefs.dlss_runtime,
                                                  device_mask=device_mask)
                if opts is None:
                    raise RuntimeError(reason)
                backend = stack.enter_context(opts.backend())
                consumer = importlib.import_module(PACKAGE + ".engine.dlss").RendererDLSS(backend)

        for label in ("initial", "moved"):
            if label == "moved":
                camera = slc.Properties()
                camera.SetFromString("scene.camera.lookat.orig = .8 0 5\nscene.camera.lookat.target = .8 0 0\n"
                                     "scene.camera.up = 0 1 0\nscene.camera.fieldofview = 37")
                session.BeginSceneEdit()
                try:
                    scene.Parse(camera)
                finally:
                    session.EndSceneEdit()
                ready = time.monotonic()
            center = read_view(session, slc, label, args.output_dir, ready, start,
                               args.frame_timeout, center, emit)
            if not args.save_rr_packets and (not args.ray_reconstruction or rr_error):
                continue
            packet = None
            timeout = min(args.frame_timeout, 35)
            try:
                if not args.save_rr_packets:
                    ensure_backend()
                packet, origin = read_rr_packet(session, label, last_id, timeout)
                last_id = packet['frame_id']
                if args.save_rr_packets:
                    save_rr_packet(packet, origin, args.output_dir, label, emit)
                    if args.ray_reconstruction:
                        # Keep the immutable renderer lease until both poses are safely on disk.
                        pending_evaluations.append((label, packet, origin))
                else:
                    evaluate_rr(packet, origin, consumer, backend, args.output_dir, label, emit)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                rr_error = rr_error or reason
                emit("rr_failure", view=label, reason=reason)
            finally:
                packet = None
        for label, packet, origin in pending_evaluations:
            try:
                ensure_backend()
                evaluate_rr(packet, origin, consumer, backend, args.output_dir, label, emit)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                rr_error = rr_error or reason
                emit("rr_failure", view=label, reason=reason)
                break
        pending_evaluations.clear()
        packet = None
        if rr_error:
            operation = "NGX verification" if args.ray_reconstruction else "RR packet capture"
            raise RuntimeError(f"Raw camera sequence saved; {operation} failed: " + rr_error)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ray-reconstruction", action="store_true")
    parser.add_argument("--save-rr-packets", action="store_true",
                        help="save native input arrays and JSON metadata per pose; load with allow_pickle=False")
    parser.add_argument("--frame-timeout", type=int, default=120,
                        help="seconds for a readback after native Start/EndSceneEdit returns")
    args = parser.parse_args(argv)
    if args.frame_timeout <= 0:
        parser.error("--frame-timeout must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("--output-dir must be empty to preserve previous measurements")
    events = []
    benchmark_start = time.monotonic()

    def emit(event, **fields):
        record = {"event": event, "seconds_from_benchmark": time.monotonic() - benchmark_start, **fields}
        print("VCBENCH " + json.dumps(record, allow_nan=False), flush=True)
        events.append(record)
        (args.output_dir / "report.json").write_text(json.dumps(events, allow_nan=False, indent=2) + "\n")

    try:
        run(args, emit)
    except Exception as exc:
        emit("failure", reason=f"{type(exc).__name__}: {exc}")
        raise
    emit("complete")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
