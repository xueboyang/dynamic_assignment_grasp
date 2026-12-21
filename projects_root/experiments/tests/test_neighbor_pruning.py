import ast
from contextlib import nullcontext
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

from projects_root.projects.dynamic_obs.dynamic_obs_predictor.neighbor_pruning import (
    NeighborDistanceGNN, NeighborPruning, neighbor_clearances, translational_manipulability,
)


class NeighborPruningTests(unittest.TestCase):
    def test_radius_sums_refresh_when_neighbor_radii_arrive_after_own(self):
        source = (Path(__file__).resolve().parents[2] / 'projects' / 'dynamic_obs'
                  / 'dynamic_obs_predictor' / 'dynamic_obs_coll_checker.py')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        predictor = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        methods = {'set_own_rads', 'set_obs_rads', 'set_obs_rads_for_robot', '_refresh_radius_sums'}
        ns = {'torch': torch}
        body = [node for node in predictor.body if isinstance(node, ast.FunctionDef) and node.name in methods]
        exec(compile(ast.Module(body=body, type_ignores=[]), str(source), 'exec'), ns)
        state = SimpleNamespace(valid_own_spheres=[0, 1], valid_obs_spheres=[0, 1, 2],
                                rad_own_buf=torch.zeros(2), rad_obs_buf=torch.zeros(3),
                                pairwise_radsum_broadcast=torch.zeros(1, 1, 2, 3, 1),
                                col_with_idx_map={7: {'start_idx': 1, 'end_idx': 3, 'valid_indices': [0, 2]}},
                                init_rad_buffs=torch.zeros(1))
        state._refresh_radius_sums = lambda *args: ns['_refresh_radius_sums'](state, *args)
        own = torch.tensor([0.05, 0.10])
        ns['set_own_rads'](state, own)
        ns['set_obs_rads_for_robot'](state, 7, torch.tensor([0.20, 0.30, 0.40]))
        sums = state.pairwise_radsum_broadcast[0, 0, :, :, 0]
        torch.testing.assert_close(sums, own[:, None] + torch.tensor([0.0, 0.20, 0.40]))
        new_radii = torch.tensor([0.30, 0.20, 0.10])
        ns['set_obs_rads'](state, new_radii)
        torch.testing.assert_close(sums, own[:, None] + new_radii)

    @unittest.skipUnless(importlib.util.find_spec('warp'), 'Warp is unavailable')
    def test_fused_full_distances_and_near_penalties_match_dense(self):
        from projects_root.projects.dynamic_obs.dynamic_obs_predictor.fused_neighbor_distance import FusedNeighborDistance

        devices = ['cpu']
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            if f'sm_{major}{minor}' in torch.cuda.get_arch_list():
                devices.append('cuda')
        for device in devices:
            with self.subTest(device=device):
                own = torch.zeros((2, 2, 2, 3), device=device)
                own[1, :, :, 0] = 0.7
                own[0, 0, 1, 1] = 0.15
                other = torch.zeros((2, 4, 3), device=device)
                other[:, :, 0] = torch.tensor([0.18, 0.85, 0.97, 1.9], device=device)
                other[1, 0, 0] = 0.38  # Surface clearance at the activation boundary.
                own_r = torch.tensor([0.05, -0.02], device=device)
                other_r = torch.tensor([0.03, 0.05, -0.01, 0.01], device=device)
                radius_sums = own_r[:, None] + other_r
                starts, ends = [0, 1, 3], [1, 3, 4]
                fused = FusedNeighborDistance(starts, ends, 2, 2, 2, device)
                clearances = fused.clearances(own, other, radius_sums)
                pairwise = torch.linalg.vector_norm(own.unsqueeze(3) - other[None, :, None], dim=-1) - radius_sums
                dense = torch.stack([pairwise[..., start:end].amin(dim=(2, 3))
                                     for start, end in zip(starts, ends)], dim=-1)
                self.assertEqual(tuple(clearances.shape), (2, 2, 3))
                self.assertTrue(torch.isfinite(clearances).all())
                self.assertEqual(fused.sphere_pair_count, 2 * 2 * 2 * 4)
                torch.testing.assert_close(clearances, dense)
                weights = torch.tensor([1.25, 0.3, 2.0], device=device)
                output = torch.empty((2, 2), device=device)
                graph_offsets = torch.tensor([0.25, -0.12, 0.0], device=device)
                config = NeighborPruning(mode='gnn', protected_distance=0.05)
                graph_keep = config.retain(dense.amin(dim=(0, 1)), 0.30, graph_offsets)
                self.assertFalse(graph_keep[0])
                for included in (fused.all_neighbors, graph_keep, ~fused.all_neighbors):
                    fused.near_penalties(clearances, weights, included, 0.30, output)
                    expected = ((1.0 - dense.relu() * (1 / 0.30)).relu() * weights).masked_fill(~included, 0)
                    torch.testing.assert_close(output, expected.sum(dim=2))

    def test_distance_cost_matches_full_with_unequal_spheres(self):
        # Exercise the actual predictor method without importing the simulator stack.
        source = (Path(__file__).resolve().parents[2] / 'projects' / 'dynamic_obs'
                  / 'dynamic_obs_predictor' / 'dynamic_obs_coll_checker.py')
        tree = ast.parse(source.read_text(encoding='utf-8'))
        predictor = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        method = next(node for node in predictor.body if isinstance(node, ast.FunctionDef)
                      and node.name == '_batched_neighbor_penalty')
        ns = dict(torch=torch, neighbor_clearances=neighbor_clearances,
                  timing_stage=lambda name: nullcontext())
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), ns)
        surface = torch.full((2, 3, 2, 5, 1), 0.5)
        surface[0, 2, 1, 0, 0] = 0.27
        surface[1, 0, 0, 3, 0] = -0.02
        surface[0, 0, 1, 4, 0] = 0.30
        predictor = SimpleNamespace(pairwise_surface_dist_buf=surface, wta_trust=3.0,
                                    fused_distance=None,
                                    safety_margin=0.3, neighbor_indices={5: 0, 9: 1, 2: 2},
                                    neighbor_pruning=NeighborPruning(mode='distance'), graph_offsets=None,
                                    sphere_owners=torch.tensor([0, 0, 1, 1, 2]), uniform_sphere_count=0,
                                    tmp_cost_mat_buf_sparse=torch.zeros((2, 3)))
        errors = {9: (0.75, 0), 2: (0.2, 0), 5: (0.4, 0)}
        record = {}
        ns[method.name](predictor, 0.5, errors, record)
        self.assertEqual((record['neighbor_axis_size'], record['evaluated_neighbors'].item()), (3, 2))
        expected = torch.zeros((2, 3))
        for robot, start, end in ((9, 2, 4), (2, 4, 5), (5, 0, 2)):
            distance = surface[:, :, :, start:end].amin(dim=(2, 3, 4)).relu()
            expected += ((0.5 / errors[robot][0]) ** 3) * (1.0 - distance * (1 / 0.3)).relu()
        torch.testing.assert_close(predictor.tmp_cost_mat_buf_sparse, expected)
        predictor.neighbor_pruning = NeighborPruning(mode='batched_full')
        ns[method.name](predictor, 0.5, errors, record)
        self.assertEqual(record['evaluated_neighbors'], 3)
        torch.testing.assert_close(predictor.tmp_cost_mat_buf_sparse, expected)
        surface[:, :, :, 4] = torch.nan
        ns[method.name](predictor, 0.5, {9: errors[9], 5: errors[5]}, record)
        self.assertEqual((record['neighbor_axis_size'], record['evaluated_neighbors'].item()), (3, 2))
        torch.testing.assert_close(predictor.tmp_cost_mat_buf_sparse, expected)
        predictor.neighbor_pruning = NeighborPruning(mode='distance')
        surface.fill_(0.5)
        ns[method.name](predictor, 0.5, errors, record)
        self.assertEqual((record['neighbor_axis_size'], record['evaluated_neighbors'].item()), (3, 0))
        torch.testing.assert_close(predictor.tmp_cost_mat_buf_sparse, torch.zeros_like(expected))

    def test_uniform_sphere_reduction_matches_grouped_reduction(self):
        distances = torch.randn((3, 4, 2, 7, 1), generator=torch.Generator().manual_seed(0))
        owners = torch.tensor([0, 0, 1, 1, 2, 2])
        torch.testing.assert_close(neighbor_clearances(distances, owners, 3, 2),
                                   neighbor_clearances(distances, owners, 3, 0))

    def test_graph_changes_soft_neighborhood_and_protects_close_pairs(self):
        graph = NeighborPruning(mode='gnn')
        paths = torch.tensor([[[0.0, 0, 0], [0.0, 0, 0]],
                              [[1.0, 0, 0], [1.0, 0, 0]],
                              [[1.0, 0, 0], [0.6, 0, 0]],
                              [[float('nan'), 0, 0], [0.6, 0, 0]]])
        model = NeighborDistanceGNN(graph)
        offsets = model(paths, torch.tensor([1.0, 1.0, 1.0, float('nan')]))
        self.assertLess(offsets[1], offsets[0])
        self.assertEqual(offsets[2], 0)
        self.assertEqual(graph.retain(torch.tensor([0.29, 0.29, 0.29]), 0.3, offsets).tolist(),
                         [False, True, True])
        self.assertEqual(graph.retain(torch.tensor([0.05, -0.01, 0.31]), 0.3,
                                      torch.ones(3)).tolist(), [True, True, False])
        offsets.sum().backward()
        self.assertTrue(torch.isfinite(model.readout_weight.grad).all())

    def test_translational_manipulability_discriminates_singular_jacobian(self):
        joints = torch.zeros(6)
        self.assertAlmostEqual(translational_manipulability(lambda q: q[:, :3], joints).item(), 1.0)
        self.assertEqual(translational_manipulability(lambda q: q[:, :1].expand(-1, 3), joints).item(), 0.0)
