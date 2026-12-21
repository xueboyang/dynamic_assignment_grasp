"""Optional eager-mode MPC timings. No CUDA synchronization between sub-stages.

CPU times measure host scope duration. CUDA Event times measure elapsed time on
the current stream (including idle gaps), not the sum of kernel execution times.
Inclusive parent scopes must not be added to their children. One final event
wait resolves all timings after a sampled MpcSolver.step().
"""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from time import perf_counter, perf_counter_ns


_active = ContextVar('mpc_rollout_timing', default=None)
_noop = nullcontext()


def timing_stage(name, cuda=True, neighbor_id=None):
    capture = _active.get()
    return capture.stage(name, cuda, neighbor_id) if capture is not None else _noop


@contextmanager
def timing_iteration(iteration):
    capture = _active.get()
    if capture is None:
        yield
        return
    previous = capture.iteration
    capture.iteration = iteration
    try:
        yield
    finally:
        capture.iteration = previous


@contextmanager
def timing_attempt(attempt):
    capture = _active.get()
    if capture is None:
        yield
        return
    previous = capture.attempt
    capture.attempt = attempt
    try:
        yield
    finally:
        capture.attempt = previous


class _Capture:
    def __init__(self, owner, index):
        self.owner = owner
        self.index = index
        self.iteration = None
        self.attempt = 0
        self.stack = []
        self.records = []
        self.sequence = 0
        self.entry_wait_ms = 0.0
        self.neighbor_id = None

    @contextmanager
    def stage(self, name, cuda=True, neighbor_id=None):
        previous_neighbor = self.neighbor_id
        if neighbor_id is not None:
            self.neighbor_id = neighbor_id
        record = {'id': self.sequence, 'parent_id': self.stack[-1] if self.stack else None,
                  'stage': name, 'attempt': self.attempt, 'iteration': self.iteration,
                  'neighbor_id': self.neighbor_id}
        self.sequence += 1
        events = None
        if cuda and self.owner.use_cuda:
            torch = self.owner.torch
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record(self.owner.stream)
        self.stack.append(record['id'])
        started_ns = perf_counter_ns()
        record['cpu_start_ns'] = started_ns
        try:
            yield record
        finally:
            ended_ns = perf_counter_ns()
            record['cpu_end_ns'] = ended_ns
            record['cpu_ms'] = (ended_ns - started_ns) / 1_000_000.0
            if events is not None:
                events[1].record(self.owner.stream)
            self.stack.pop()
            self.neighbor_id = previous_neighbor
            self.records.append((record, events))

    def finish(self, started):
        wait_started = perf_counter()
        # The root scope exits last; waiting on its event also resolves children.
        if self.owner.use_cuda:
            self.records[-1][1][1].synchronize()
        # Read device-side work counts once, after the sampled solve.
        device_counts = []
        for record, _ in self.records:
            for name in ('evaluated_neighbors', 'penalty_active_cells'):
                count = record.get(name)
                if count is not None and not isinstance(count, int):
                    device_counts.append((record, name, count))
        if device_counts:
            import torch
            counts = torch.stack([count for _, _, count in device_counts]).tolist()
            for (record, name, _), count in zip(device_counts, counts):
                record[name] = count
        finished = perf_counter()
        stages = []
        for record, events in self.records:
            record['cuda_ms'] = events[0].elapsed_time(events[1]) if events is not None else None
            stages.append(record)
        if self.owner.retain_cuda_events:
            # Transient references consumed by the system-frame recorder. Never
            # include CUDA Event objects in the saved/pickled report dictionary.
            self.owner.last_cuda_events = [(record, events) for record, events in self.records
                                           if events is not None]
        return {
            'step_index': self.index, 'warmup': self.index < self.owner.warmup_steps,
            'mode': 'eager_cuda_events' if self.owner.use_cuda else 'cpu_only',
            'step_wall_ms': (finished - started) * 1000.0,
            'entry_wait_ms': self.entry_wait_ms,
            'tail_wait_ms': (finished - wait_started) * 1000.0,
            'stages': sorted(stages, key=lambda record: record['id']),
        }


class RolloutProfiler:
    def __init__(self, device='cpu', warmup_steps=10, sample_every=1, cuda_events=True,
                 retain_cuda_events=False):
        for key, value, minimum in (('warmup_steps', warmup_steps, 0), ('sample_every', sample_every, 1)):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}')
        self.warmup_steps = warmup_steps
        self.sample_every = sample_every
        self.step_index = -1
        self.last_report = None
        self.retain_cuda_events = retain_cuda_events
        self.last_cuda_events = None
        self.use_cuda = cuda_events and str(device).startswith('cuda')
        self.device = device
        self.stream = None
        if self.use_cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA timing requested but CUDA is unavailable')
            self.torch = torch


def profile_mpc_step(function):
    @wraps(function)
    def wrapped(solver, *args, **kwargs):
        owner = getattr(solver, 'rollout_profiler', None)
        if owner is None:
            return function(solver, *args, **kwargs)
        inner = getattr(solver, 'solver', None)
        if (getattr(solver, 'use_cuda_graph_full_step', False)
                or getattr(inner, 'use_cuda_graph_metrics', False)
                or any(getattr(opt, 'use_cuda_graph', False) for opt in getattr(inner, 'optimizers', []))):
            raise ValueError('Detailed rollout timing requires CUDA Graphs disabled before solver initialization')
        owner.step_index += 1
        owner.last_report = None
        owner.last_cuda_events = None
        if owner.step_index % owner.sample_every:
            return function(solver, *args, **kwargs)
        capture = _Capture(owner, owner.step_index)
        if owner.use_cuda:
            owner.stream = owner.torch.cuda.current_stream(device=owner.device)
            before = perf_counter()
            owner.stream.synchronize()
            capture.entry_wait_ms = (perf_counter() - before) * 1000.0
        token = _active.set(capture)
        started = perf_counter()
        try:
            with timing_stage('mpc_step'):
                result = function(solver, *args, **kwargs)
            owner.last_report = capture.finish(started)
            return result
        finally:
            _active.reset(token)
    return wrapped


def profiling_solver_options(options, config):
    """Detailed scopes execute on every iteration; CUDA Graph replay bypasses them."""
    options = dict(options)
    if config.get('enabled', False):
        options.update(use_cuda_graph=False, use_cuda_graph_full_step=False,
                       use_cuda_graph_metrics=False)
    return options


def profiling_stat_config(config, stat_name='rollout_timing'):
    """Add a per-step stat while respecting StatManager's scalar/list settings."""
    from copy import deepcopy
    config = deepcopy(config)
    names = config.setdefault('stat_names', [])
    if stat_name not in names:
        previous_count = len(names)
        names.append(stat_name)
        for key, value in (('collect_dt', 1), ('dt_key_type', 'tstep'), ('verbose', False)):
            previous = config.get(key, value)
            config[key] = (previous if isinstance(previous, list)
                           else [previous] * previous_count) + [value]
    return config
