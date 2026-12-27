"""Stream Replicator RGB frames directly into a single MP4 encoder."""
from pathlib import Path
from shutil import which
import subprocess


WIDTH, HEIGHT = 1280, 720


class SimulationVideo:
    def __init__(self, layout, output, fps):
        import omni.replicator.core as rep
        from pxr import Gf, Sdf, UsdGeom
        from isaacsim.core.utils.stage import get_current_stage

        self.rep = rep
        self.fps = fps
        self.output = Path(output)
        self.partial = self.output.with_name(self.output.stem + '.partial' + self.output.suffix)
        self.captures = 0
        self.product = None
        self.product_path = None
        self.rgb = None
        self.process = None
        self.encoder = self._find_encoder()
        self.encode_result = None
        self.close_errors = []
        # Frame the entire conveyor row with a fixed perspective.
        width = max(pose[0, 3] for pose in layout.robots.values())
        length = float(layout.station_y[-1])
        extent = max(width, length)
        center = Gf.Vec3d(width / 2, length * .42, .30)
        eye = center + Gf.Vec3d(.25 * extent, -1.45 * extent - 2.1, 1.20 * extent + 1.7)
        stage = get_current_stage()
        camera_path = Sdf.Path('/World/RecordingCamera')
        camera = UsdGeom.Camera.Define(stage, camera_path)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, center, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.GetFocalLengthAttr().Set(22.)
        try:
            rep.orchestrator.set_capture_on_play(False)
            self.product = rep.create.render_product(str(camera_path), (WIDTH, HEIGHT))
            # Newer Replicator releases return a HydraTexture handle, while the
            # synthetic-data layer behind some Isaac Sim installs expects the
            # render-product path string when an annotator is detached.
            self.product_path = (self.product if isinstance(self.product, str)
                                 else getattr(self.product, 'path', None))
            self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
            self.rgb.attach([self.product_path or self.product])
        except Exception:
            self.close()
            raise

    @staticmethod
    def _find_encoder():
        encoder = which('ffmpeg')
        if encoder is not None:
            return encoder
        try:
            from imageio_ffmpeg import get_ffmpeg_exe
            return get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None

    def _start_encoder(self):
        if self.encoder is None:
            raise RuntimeError('MP4 encoding requires FFmpeg or imageio-ffmpeg')
        if self.process is not None:
            return
        command = [self.encoder, '-nostdin', '-y', '-loglevel', 'error',
                   '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
                   '-s', f'{WIDTH}x{HEIGHT}', '-r', str(self.fps), '-i', '-',
                   '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(self.partial)]
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                            stdout=subprocess.DEVNULL,
                                            stderr=subprocess.PIPE)
        except OSError as exc:
            raise RuntimeError(f'Could not start MP4 encoder: {exc}') from exc

    def capture(self, world):
        if self.encoder is None:
            raise RuntimeError('MP4 encoding requires FFmpeg or imageio-ffmpeg')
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
        if frame.shape[0] != HEIGHT or frame.shape[1] != WIDTH or frame.shape[2] < 3:
            raise RuntimeError(f'Unexpected RGB frame shape: {frame.shape}')
        self._start_encoder()
        try:
            self.process.stdin.write(frame[..., :3].tobytes(order='C'))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self._finish_encoder()
            raise RuntimeError(f'MP4 encoder stopped while writing frame: {exc}') from exc
        self.captures += 1

    def _close_renderer(self):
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

    def _finish_encoder(self):
        if self.encode_result is not None:
            return dict(self.encode_result)
        result = dict(file=None, fps=self.fps, frames=self.captures,
                      requested_frames=self.captures)
        process, self.process = self.process, None
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            stderr = process.stderr.read() if process.stderr is not None else b''
            code = process.wait()
            message = stderr.decode('utf-8', errors='replace').strip() if isinstance(stderr, bytes) else str(stderr)
            if code == 0 and self.partial.is_file() and self.partial.stat().st_size > 0:
                self.partial.replace(self.output)
                result['file'] = self.output.name
            else:
                result['error'] = message or f'FFmpeg exited with status {code}'
                self.partial.unlink(missing_ok=True)
        elif self.captures == 0:
            result['error'] = ('MP4 encoding requires FFmpeg or imageio-ffmpeg'
                               if self.encoder is None else 'No RGB frames were captured')
        self.encode_result = dict(result)
        return dict(result)

    def close(self):
        self._close_renderer()
        self._finish_encoder()

    def finish(self):
        self._close_renderer()
        result = self._finish_encoder()
        if self.close_errors:
            result['cleanup_errors'] = list(self.close_errors)
        return result


class SimulationClockError(Exception):
    """A capture changed the physical state clock."""
