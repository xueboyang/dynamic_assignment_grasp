"""Save Replicator RGB frames first, then encode the recording separately."""
from pathlib import Path
from shutil import which
import subprocess


class SimulationVideo:
    def __init__(self, layout, output, fps):
        import omni.replicator.core as rep
        from PIL import Image
        from pxr import Gf, Sdf, UsdGeom
        from isaacsim.core.utils.stage import get_current_stage

        self.rep = rep
        self.image = Image
        self.fps = fps
        self.output = Path(output)
        self.captures = 0
        self.frame_dir = self.output.parent / "frames"
        self.product = None
        self.product_path = None
        self.rgb = None
        self.close_errors = []
        # Frame the entire conveyor row with a fixed perspective.
        width = max(pose[0, 3] for pose in layout.robots.values())
        length = float(layout.station_y[-1])
        extent = max(width, length)
        center = Gf.Vec3d(width / 2, length / 2, .35)
        eye = center + Gf.Vec3d(.3 * extent, -1.3 * extent - 1.8, 1.1 * extent + 1.5)
        stage = get_current_stage()
        camera_path = Sdf.Path('/World/RecordingCamera')
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.GetFocalLengthAttr().Set(24.)
        try:
            rep.orchestrator.set_capture_on_play(False)
            self.product = rep.create.render_product(str(camera_path), (1280, 720))
            # Newer Replicator releases return a HydraTexture handle, while the
            # synthetic-data layer behind some Isaac Sim installs expects the
            # render-product path string when an annotator is detached.
            self.product_path = (self.product if isinstance(self.product, str)
                                 else getattr(self.product, 'path', None))
            self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            self.rgb.attach([self.product_path or self.product])
            self.frame_dir.mkdir()
        except Exception:
            self.close()
            raise

    def capture(self, world):
        before = float(world.current_time)
        for _ in range(8 if self.captures == 0 else 1):
            # step() is synchronous on the Replicator API used with Isaac Sim
            # releases that predate wait_for_render. On newer releases it waits
            # for rendering by default, so omitting that optional keyword keeps
            # both APIs blocking until annotator data is ready.
            self.rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=False)
            if abs(float(world.current_time) - before) > 1e-6:
                raise SimulationClockError('Video capture unexpectedly advanced simulation time')
            frame = self.rgb.get_data()
            if frame is not None and frame.ndim == 3 and frame.size:
                break
        else:
            raise RuntimeError('Replicator returned no RGB frame')
        self.image.fromarray(frame[..., :3]).save(self.frame_dir / f'rgb_{self.captures:06d}.png')
        self.captures += 1

    def close(self):
        annotator, self.rgb = self.rgb, None
        product, product_path = self.product, self.product_path
        self.product = None
        self.product_path = None
        if annotator is not None:
            try:
                target = product_path or product
                if target is not None:
                    annotator.detach([target])
                else:
                    annotator.detach()
            except Exception as exc:
                # Cleanup must not replace the original capture/initialization
                # exception or prevent an otherwise valid video from finishing.
                self.close_errors.append(f'annotator detach: {exc}')
        if product is not None:
            destroy = getattr(product, 'destroy', None)
            if callable(destroy):
                try:
                    destroy()
                except Exception as exc:
                    self.close_errors.append(f'render product destroy: {exc}')

    def finish(self):
        self.close()
        frames = sorted(self.frame_dir.rglob('rgb_*.png'))
        result = dict(file=None, frames_dir=self.frame_dir.name, fps=self.fps,
                      frames=len(frames), requested_frames=self.captures)
        if self.close_errors:
            result['cleanup_errors'] = list(self.close_errors)
        if not frames or len(frames) != self.captures:
            result['error'] = 'Saved RGB frame count does not match the capture count'
            return result

        encoder = which('ffmpeg')
        if encoder is None:
            try:
                from imageio_ffmpeg import get_ffmpeg_exe
                encoder = get_ffmpeg_exe()
            except (ImportError, RuntimeError):
                result['error'] = 'MP4 encoding requires FFmpeg or imageio-ffmpeg'
                return result

        # PNGs stay available for independent encoding and inspection.
        partial = self.output.with_name('simulation.partial.mp4')
        try:
            with partial.with_suffix('.frames.txt').open('w', encoding='utf-8') as listing:
                for frame in frames:
                    filename = frame.relative_to(partial.parent).as_posix()
                    listing.write(f"file '{filename}'\n")
                listing_path = listing.name
            command = [encoder, '-nostdin', '-y', '-loglevel', 'error',
                       '-r', str(self.fps), '-f', 'concat', '-safe', '0', '-i', listing_path,
                       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                       str(partial)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            partial.replace(self.output)
            result['file'] = self.output.name
        except (OSError, subprocess.CalledProcessError) as exc:
            result['error'] = getattr(exc, 'stderr', None) or str(exc)
        finally:
            partial.with_suffix('.frames.txt').unlink(missing_ok=True)
            partial.unlink(missing_ok=True)
        return result


class SimulationClockError(Exception):
    """A capture changed the physical state clock."""
