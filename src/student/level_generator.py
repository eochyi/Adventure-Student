"""TODO: build a canonical level using the injected terrain generator."""
"""Build a canonical level using the injected terrain generator."""
from collections import deque
import random
from src.api import (
    GenerationFailure,
    LevelDefinition,
    LevelSpecification,
    Position,
    Terrain,
    TerrainGeneratorContract,
    TerrainTopology,
    to_artifact_definition,
    to_character_definition,
    to_enemy_definition,
)
from src.student.artifact import Artifact
from src.student.character import Character
from src.student.enemy import Enemy

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class LevelGenerator:
    """Use the supplied TerrainGeneratorContract; do not instantiate a replacement."""

    def __init__(self, terrain_generator: TerrainGeneratorContract) -> None:
        self._terrain_generator = terrain_generator

    def _build_graph(self, terrain: Terrain) -> dict[tuple[int, int], tuple[tuple[int, int], ...]]:
        open_tiles = {
            (r, c)
            for r, row in enumerate(terrain.terrain_rows)
            for c, ch in enumerate(row)
            if ch == "."
        }
        return {
            (r, c): tuple((r + dr, c + dc) for dr, dc in _DIRS if (r + dr, c + dc) in open_tiles)
            for r, c in open_tiles
        }

    def _bfs_distances(
        self, graph: dict[tuple[int, int], tuple[tuple[int, int], ...]], start: tuple[int, int]
    ) -> dict[tuple[int, int], int]:
        dist = {start: 0}
        q = deque([start])
        while q:
            curr = q.popleft()
            for nxt in graph[curr]:
                if nxt not in dist:
                    dist[nxt] = dist[curr] + 1
                    q.append(nxt)
        return dist

    def _has_alternate_path(
        self,
        graph: dict[tuple[int, int], tuple[tuple[int, int], ...]],
        start: tuple[int, int],
        exit_pos: tuple[int, int],
    ) -> bool:
        discovery = {start: 0}
        low = {start: 0}
        parents: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        bridges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
        pending = [(start, iter(graph[start]))]

        while pending:
            vertex, neighbors = pending[-1]
            neighbor = next(neighbors, None)
            if neighbor is not None:
                if neighbor == parents[vertex]:
                    continue
                if neighbor in discovery:
                    low[vertex] = min(low[vertex], discovery[neighbor])
                else:
                    parents[neighbor] = vertex
                    discovery[neighbor] = low[neighbor] = len(discovery)
                    pending.append((neighbor, iter(graph[neighbor])))
            else:
                pending.pop()
                parent = parents[vertex]
                if parent is not None:
                    if low[vertex] > discovery[parent]:
                        bridges.add((parent, vertex))
                    low[parent] = min(low[parent], low[vertex])

        curr = exit_pos
        while curr != start:
            parent = parents[curr]
            if parent is None:
                return False
            if (parent, curr) not in bridges:
                return True
            curr = parent
        return False

    def generate_level(self, specification: LevelSpecification, seed: int) -> LevelDefinition:
        terrain = self._terrain_generator.generate_terrain(specification.terrain_spec, seed)
        rng = random.Random(seed)
        graph = self._build_graph(terrain)

        branches = sum(len(nbrs) >= 3 for nbrs in graph.values())
        dead_ends = sum(len(nbrs) == 1 for nbrs in graph.values())
        if branches < specification.min_branch_tiles or dead_ends > specification.max_dead_end_tiles:
            raise GenerationFailure("LevelGenerator", "Terrain branch/dead-end counts out of spec.")

        topo = specification.terrain_spec.topology
        if topo in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH):
            leaves = [v for v, nbrs in graph.items() if len(nbrs) == 1]
            if len(leaves) != 2:
                raise GenerationFailure("LevelGenerator", "Path topology must have 2 leaves.")
            candidate_starts = leaves
        else:
            candidate_starts = sorted(graph.keys())
            rng.shuffle(candidate_starts)

        valid_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
        for s in candidate_starts:
            dists = self._bfs_distances(graph, s)
            exits = (
                [v for v in candidate_starts if v != s]
                if topo in (TerrainTopology.STRAIGHT_PATH, TerrainTopology.BENT_PATH)
                else sorted(dists.keys())
            )
            for e in exits:
                if e == s:
                    continue
                d = dists.get(e, -1)
                if not (specification.min_route_moves <= d <= specification.max_route_moves):
                    continue
                if specification.require_alternate_path and not self._has_alternate_path(graph, s, e):
                    continue
                valid_pairs.append((s, e))

        if not valid_pairs:
            raise GenerationFailure("LevelGenerator", "No valid start/exit pair found.")

        start_rc, exit_rc = rng.choice(valid_pairs)
        all_open = sorted(graph.keys())

        artifact_pool = [
            rc for rc in all_open
            if specification.allow_entities_on_endpoints or (rc != start_rc and rc != exit_rc)
        ]
        enemy_pool = [
            rc for rc in all_open
            if rc != start_rc and (specification.allow_entities_on_endpoints or rc != exit_rc)
        ]

        if not specification.allow_entity_overlap:
            if len(artifact_pool) < specification.artifact_count or len(enemy_pool) < specification.enemy_count:
                raise GenerationFailure("LevelGenerator", "Not enough valid tiles for entities.")
            rng.shuffle(enemy_pool)
            chosen_enemies = enemy_pool[: specification.enemy_count]
            used = set(chosen_enemies)
            remaining_for_artifacts = [rc for rc in artifact_pool if rc not in used]
            if len(remaining_for_artifacts) < specification.artifact_count:
                raise GenerationFailure("LevelGenerator", "Not enough non-overlapping tiles.")
            rng.shuffle(remaining_for_artifacts)
            chosen_artifacts = remaining_for_artifacts[: specification.artifact_count]
        else:
            if (specification.artifact_count > 0 and not artifact_pool) or (
                specification.enemy_count > 0 and not enemy_pool
            ):
                raise GenerationFailure("LevelGenerator", "Empty placement pool.")
            chosen_artifacts = [rng.choice(artifact_pool) for _ in range(specification.artifact_count)]
            chosen_enemies = [rng.choice(enemy_pool) for _ in range(specification.enemy_count)]

        character = to_character_definition(Character(specification.agent_id))
        artifacts = tuple(
            to_artifact_definition(
                Artifact(
                    f"artifact-{i}",
                    Position(rc[0], rc[1]),
                    rng.randint(specification.artifact_value_min, specification.artifact_value_max),
                )
            )
            for i, rc in enumerate(chosen_artifacts)
        )
        enemies = tuple(
            to_enemy_definition(
                Enemy(
                    f"enemy-{i}",
                    Position(rc[0], rc[1]),
                    rng.randint(specification.enemy_penalty_min, specification.enemy_penalty_max),
                )
            )
            for i, rc in enumerate(chosen_enemies)
        )

        return LevelDefinition(
            level_id=specification.level_id,
            profile_id=specification.profile_id,
            seed=seed,
            terrain=terrain,
            start=Position(start_rc[0], start_rc[1]),
            exit=Position(exit_rc[0], exit_rc[1]),
            character=character,
            artifacts=artifacts,
            enemies=enemies,
        )