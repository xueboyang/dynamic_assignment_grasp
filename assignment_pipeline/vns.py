"""Original route-based VNS, adapted to several disjoint windows per pair."""
from functools import lru_cache
from itertools import combinations
import math
import random
from time import perf_counter

EPS = 1e-6


class VnsSession:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.last_stats = {}


def decode_route(sequence, bounds, cursor, gap):
    ticks = []
    for object_id in sequence:
        selected = None
        for lo,hi in bounds.get(object_id,()):
            candidate = max(lo,cursor)
            if candidate <= hi:
                selected = candidate
                break
        if selected is None:
            return None
        ticks.append(selected)
        cursor = selected+gap
    return tuple(ticks)


def solve_schedule(windows, ready, now, hz, fixed_finish, solver, config, *, pair_distances=None):
    started = perf_counter()
    deadline = started+config.vns.time_limit
    # Grasp nodes begin at the current snapshot time. Shift the start grid by
    # the grasp offset so a valid decoded grasp always points at a saved pose.
    start_origin = 0.
    if config.reachability_step is not None:
        hz = 1/config.reachability_step
        start_origin = now-config.grasp_offset
    bounds = {}
    for (object_id,robot),segments in windows.items():
        intervals = []
        for window in segments:
            earliest = max(window.start-config.grasp_offset,now+config.planning_lead,ready[robot])
            latest = min(window.end-config.grasp_offset,config.deadline-config.task_duration)
            lo = math.ceil((earliest-start_origin)*hz-EPS)
            hi = math.floor((latest-start_origin)*hz+EPS)
            if lo <= hi:
                intervals.append((lo,hi))
        merged = []
        for lo,hi in sorted(intervals):
            if merged and lo <= merged[-1][1]+1:
                merged[-1] = (merged[-1][0],max(hi,merged[-1][1]))
            else:
                merged.append((lo,hi))
        if merged:
            bounds[object_id,robot] = tuple(merged)
    if not bounds:
        solver.last_stats = dict(selected=0,shakes=0,moves=0,bound_reached=True,search_ms=(perf_counter()-started)*1000)
        return []
    robots = list(ready)
    objects = sorted({i for i,r in bounds})
    eligible = {i:[j for j,r in enumerate(robots) if (i,r) in bounds] for i in objects}
    gap = max(1,math.ceil((config.task_duration+config.post_task_wait)*hz-EPS))
    base = [math.ceil((max(now+config.planning_lead,ready[r])-start_origin)*hz-EPS) for r in robots]
    dist_map = pair_distances or {}
    def pair_dist(i, r):
        return float(dist_map.get((i, r), 0.))
    min_dist = {i: min(pair_dist(i, robots[j]) for j in eligible[i]) for i in objects}
    urgency = {i:min(bounds[i,robots[j]][-1][1] for j in eligible[i]) for i in objects}
    moves = shakes = 0

    @lru_cache(maxsize=config.vns.route_cache_size)
    def decode(j,sequence):
        robot_bounds = {i:bounds.get((i,robots[j]),()) for i in sequence}
        return decode_route(sequence,robot_bounds,base[j],gap)

    def key(routes):
        count,finish,total_dist = 0,fixed_finish,0.
        for j,sequence in enumerate(routes):
            ticks = decode(j,sequence)
            if ticks is None:
                return None
            count += len(sequence)
            if ticks:
                finish = max(finish,start_origin+ticks[-1]/hz+config.task_duration)
                total_dist += sum(pair_dist(i,robots[j]) for i in sequence)
        return -count,round(finish,6),round(total_dist,6)

    def replace(routes,j,sequence):
        return routes[:j]+(tuple(sequence),)+routes[j+1:]

    def repair(routes,randomized=False):
        pending = set(objects)-{i for sequence in routes for i in sequence}
        while pending:
            if dist_map:
                order = sorted(pending,key=lambda i:(len(eligible[i]),round(min_dist[i],4),urgency[i],i))
            else:
                order = sorted(pending,key=lambda i:(len(eligible[i]),urgency[i],i))
            if randomized:
                prefix = order[:min(3,len(order))]
                solver.rng.shuffle(prefix)
                order[:len(prefix)] = prefix
            inserted = False
            for i in order:
                options = []
                for j in eligible[i]:
                    for pos in range(len(routes[j])+1):
                        sequence = routes[j][:pos]+(i,)+routes[j][pos:]
                        ticks = decode(j,sequence)
                        if ticks is None:
                            continue
                        candidate = replace(routes,j,sequence)
                        options.append((key(candidate),round(pair_dist(i,robots[j]),4),ticks[pos],len(sequence),j,pos,candidate))
                if options:
                    options.sort(key=lambda value:value[:6])
                    choice = solver.rng.randrange(min(3,len(options))) if randomized else 0
                    routes = options[choice][-1]
                    pending.remove(i); inserted = True
                    break
            if not inserted or perf_counter() >= deadline:
                break
        return routes

    lower_finish = max(fixed_finish,max(start_origin+min(bounds[i,robots[j]][0][0] for j in eligible[i])/hz
                                       +config.task_duration for i in objects))
    matched = {}
    def augment(i,seen):
        for j in eligible[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in matched or augment(matched[j],seen):
                matched[j] = i
                return True
        return False
    for i in objects:
        augment(i,set())
    if len(matched) < len(objects):
        earliest = start_origin+min(segments[0][0] for segments in bounds.values())/hz
        lower_finish = max(lower_finish,earliest+2*config.task_duration+config.post_task_wait)

    lower_dist = sum(min_dist[i] for i in objects)

    def bound_reached(routes):
        score = key(routes)
        return score[0] == -len(objects) and score[1] <= lower_finish+EPS and score[2] <= lower_dist+EPS

    def descent(routes):
        nonlocal moves
        neighborhood,passes = 1,0
        while neighborhood <= 3 and passes < config.vns.max_descent_passes and perf_counter() < deadline:
            if bound_reached(routes):
                break
            passes += 1
            incumbent,improved = key(routes),None
            if neighborhood == 1:
                candidate = repair(routes)
                if key(candidate) < incumbent:
                    improved = candidate
            elif neighborhood == 2:
                for source in range(len(robots)):
                    for pos,i in enumerate(routes[source]):
                        removed = replace(routes,source,routes[source][:pos]+routes[source][pos+1:])
                        for target in eligible[i]:
                            for ins in range(len(removed[target])+1):
                                sequence = removed[target][:ins]+(i,)+removed[target][ins:]
                                if decode(target,sequence) is None:
                                    continue
                                candidate = replace(removed,target,sequence)
                                if -key(candidate)[0] < len(objects):
                                    candidate = repair(candidate)
                                if key(candidate) < incumbent:
                                    improved = candidate
                                    break
                            if improved is not None:
                                break
                        if improved is not None or perf_counter() >= deadline:
                            break
                    if improved is not None or perf_counter() >= deadline:
                        break
            else:
                positions = [(j,pos,i) for j,sequence in enumerate(routes) for pos,i in enumerate(sequence)]
                for (a,pa,i),(b,pb,other) in combinations(positions,2):
                    if b not in eligible[i] or a not in eligible[other]:
                        continue
                    seq_a = list(routes[a])
                    if a == b:
                        seq_a[pa],seq_a[pb] = seq_a[pb],seq_a[pa]
                        candidate = replace(routes,a,seq_a)
                    else:
                        seq_b = list(routes[b])
                        seq_a[pa],seq_b[pb] = other,i
                        candidate = replace(replace(routes,a,seq_a),b,seq_b)
                    score = key(candidate)
                    if score is None:
                        continue
                    if -score[0] < len(objects):
                        candidate = repair(candidate)
                    if key(candidate) < incumbent:
                        improved = candidate
                        break
                    if perf_counter() >= deadline:
                        break
            if improved is not None:
                routes = improved; moves += 1; neighborhood = 1
            else:
                neighborhood += 1
        return routes

    best = descent(repair(tuple(() for _ in robots)))
    strength = 1
    while shakes < config.vns.max_shakes and perf_counter() < deadline and not bound_reached(best):
        selected = [i for sequence in best for i in sequence]
        if not selected:
            break
        removed = set(solver.rng.sample(selected,min(strength,len(selected))))
        perturbed = tuple(tuple(i for i in sequence if i not in removed) for sequence in best)
        candidate = descent(repair(perturbed,randomized=True)); shakes += 1
        if key(candidate) < key(best):
            best = candidate; strength = 1
        else:
            strength = strength%config.vns.max_neighborhood+1
    selected = [i for sequence in best for i in sequence]
    if len(selected) != len(set(selected)):
        raise RuntimeError('VNS returned duplicate objects')
    plan = []
    for j,sequence in enumerate(best):
        ticks = decode(j,sequence)
        if ticks is None:
            raise RuntimeError('VNS returned an invalid route')
        for i,tick in zip(sequence,ticks):
            start = start_origin+tick/hz
            component = next((lo,hi) for lo,hi in bounds[i,robots[j]] if lo <= tick <= hi)
            plan.append(dict(robot=robots[j],object=i,start=start,grasp=start+config.grasp_offset,
                             finish=start+config.task_duration,latest=start_origin+component[1]/hz))
    solver.last_stats = dict(selected=len(selected),shakes=shakes,moves=moves,bound_reached=bound_reached(best),
                             lower_finish=lower_finish,search_ms=(perf_counter()-started)*1000)
    return sorted(plan,key=lambda task:(task['start'],round(pair_dist(task['object'],task['robot']),4),task['robot'],task['object']))
