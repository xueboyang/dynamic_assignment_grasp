"""One persistent AR-RLS instance per object. Reported velocity is not injected."""
import math
import numpy as np
from dynamic_grasp_toolkit import ARConfig, create_predictor
from .types import ObjectPoseSequence


class PredictionBank:
    def __init__(self, config, sample_hz):
        config.validate_sampling(sample_hz)
        self.config, self.sample_hz = config, sample_hz
        self.models, self.forecasts = {}, {}

    def _new(self):
        return create_predictor(self.config.predictor,
            config=ARConfig(order=self.config.ar_order, model_step=self.config.ar_step,
                forgetting_time=self.config.forgetting_time, prior_covariance=self.config.prior_covariance,
                rls_update_interval=self.config.rls_update_interval), warmup_duration=self.config.warmup_duration)

    def update(self, frame, excluded=()):
        resets = set()
        for object_id, observation in frame.objects.items():
            if object_id in excluded:
                continue
            if object_id not in self.models:
                self.models[object_id] = self._new()
            model = self.models[object_id]
            if model.last_time is not None and frame.time-model.last_time > 1.5/self.sample_hz:
                model.reset(); self.forecasts.pop(object_id,None); resets.add(object_id)
            model.update(observation.pose)
        return resets

    def snapshot(self, object_ids, now):
        horizon = min(self.config.prediction_horizon,self.config.deadline-now)
        forecasts = {}
        times = self._output_times(now, horizon) if horizon > 0 else None
        for object_id in object_ids:
            model = self.models.get(object_id)
            if model is not None and model.ready and abs(model.last_time-now) <= 1e-6 and horizon > 0:
                predictor = model.snapshot(horizon)
                positions, quaternions = predictor.predict_pose_arrays(times)
                forecasts[object_id] = ObjectPoseSequence(now, horizon, times, positions, quaternions)
        self.forecasts = forecasts
        return forecasts

    def _output_times(self, now, horizon):
        """Prepare the shared grasp/cross-check grid or the legacy pose times."""
        step = self.config.reachability_step
        if step is not None:
            steps = math.floor(horizon/step+1e-9)
            return now+np.arange(steps+1)*step
        end = now+horizon
        first, last = math.ceil(now*self.sample_hz-1e-6), math.floor(end*self.sample_hz+1e-6)
        ticks = np.arange(first, last+1)/self.sample_hz
        nodes = {}
        def add(values):
            for value in values:
                value = float(value)
                if now-1e-10 <= value <= end+1e-10:
                    value = min(max(value, now), end)
                    nodes.setdefault(round(value, 12), value)
        add(ticks)  # Preserve exact observation/execution timestamps first.
        add([now, end])
        add(now+np.arange(1, int(np.ceil(horizon/self.config.ar_step)))*self.config.ar_step)
        for offset in range(1, self.config.max_tcp_candidates):
            add(ticks+offset*self.config.tcp_interval)
            add(ticks-offset*self.config.tcp_interval)
        return np.array(sorted(nodes.values()))

    def deviations(self, frame, object_ids):
        result = {}
        for object_id in object_ids:
            forecast = self.forecasts.get(object_id)
            observed = frame.objects.get(object_id)
            if forecast is None or observed is None:
                continue
            if not forecast.has_time(frame.time):
                continue
            predicted = forecast.pose_at(frame.time)
            position_error = float(((predicted.position-observed.pose.position)**2).sum()**.5)
            angle_error = float((predicted.rotation*observed.pose.rotation.inv()).magnitude())
            if position_error > self.config.position_deviation_threshold or angle_error > self.config.orientation_deviation_threshold:
                result[object_id] = dict(position_error_m=position_error, orientation_error_rad=angle_error)
        return result
