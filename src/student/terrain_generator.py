"""TODO: generate canonical terrain deterministically from specification and seed."""
"""Generate canonical terrain deterministically from specification and seed."""
import random
from src.api import GenerationFailure, Terrain, TerrainGenerationSpec, TerrainTopology

_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class TerrainGenerator:
    """Keep state local; identical inputs must also agree across fresh instances."""

    def __init__(self) -> None:
        pass

    def _to_terrain(self, rows: int, cols: int, open_tiles: set[tuple[int, int]]) -> Terrain:
        grid = [
            "".join("." if (r, c) in open_tiles else "#" for c in range(cols))
            for r in range(rows)
        ]
        return Terrain(terrain_rows=tuple(grid))

    def _gen_straight(self, spec: TerrainGenerationSpec, rng: random.Random) -> set[tuple[int, int]] | None:
        rows, cols = spec.rows, spec.columns
        lo, hi = max(2, spec.min_open_tiles), spec.max_open_tiles
        if lo > hi:
            return None

        candidates: list[tuple[str, int]] = []
        if cols >= lo:
            candidates.extend(("H", r) for r in range(rows))
        if rows >= lo:
            candidates.extend(("V", c) for c in range(cols))
        if not candidates:
            return None

        rng.shuffle(candidates)
        for axis, fixed in candidates:
            max_len = min(hi, cols if axis == "H" else rows)
            if max_len < lo:
                continue
            length = rng.randint(lo, max_len)
            if axis == "H":
                start_c = rng.randint(0, cols - length)
                return {(fixed, start_c + i) for i in range(length)}
            start_r = rng.randint(0, rows - length)
            return {(start_r + i, fixed) for i in range(length)}
        return None

    def _gen_bent(self, spec: TerrainGenerationSpec, rng: random.Random) -> set[tuple[int, int]] | None:
        rows, cols = spec.rows, spec.columns
        lo, hi = max(3, spec.min_open_tiles), spec.max_open_tiles
        if lo > hi or rows < 2 or cols < 2:
            return None

        for _ in range(max(40, spec.max_attempts * 8)):
            start = (rng.randrange(rows), rng.randrange(cols))
            path = [start]
            visited = {start}
            target_len = rng.randint(lo, hi)

            while len(path) < target_len:
                r, c = path[-1]
                neighbors = []
                for dr, dc in _DIRS:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < rows and 0 <= nc < cols) or (nr, nc) in visited:
                        continue
                    adj = sum((nr + adr, nc + adc) in visited for adr, adc in _DIRS)
                    if adj == 1:
                        neighbors.append((nr, nc))
                if not neighbors:
                    break
                nxt = rng.choice(neighbors)
                path.append(nxt)
                visited.add(nxt)

            if len(path) >= lo:
                on_one_axis = (
                    all(r == path[0][0] for r, _ in path)
                    or all(c == path[0][1] for _, c in path)
                )
                if not on_one_axis:
                    return visited
        return None

    def _gen_tree(self, spec: TerrainGenerationSpec, rng: random.Random) -> set[tuple[int, int]] | None:
        rows, cols = spec.rows, spec.columns
        lo, hi = max(4, spec.min_open_tiles), spec.max_open_tiles
        if lo > hi:
            return None

        for _ in range(max(40, spec.max_attempts * 8)):
            root = (rng.randrange(rows), rng.randrange(cols))
            open_tiles = {root}
            target_len = rng.randint(lo, hi)

            while len(open_tiles) < target_len:
                frontier = []
                for r, c in open_tiles:
                    for dr, dc in _DIRS:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in open_tiles:
                            adj = sum((nr + adr, nc + adc) in open_tiles for adr, adc in _DIRS)
                            if adj == 1:
                                frontier.append((nr, nc))
                if not frontier:
                    break
                open_tiles.add(rng.choice(frontier))

            if len(open_tiles) >= lo:
                has_branch = any(
                    sum((r + dr, c + dc) in open_tiles for dr, dc in _DIRS) >= 3
                    for r, c in open_tiles
                )
                if has_branch:
                    return open_tiles
        return None

    def _gen_general(self, spec: TerrainGenerationSpec, rng: random.Random) -> set[tuple[int, int]] | None:
        rows, cols = spec.rows, spec.columns
        lo, hi = spec.min_open_tiles, spec.max_open_tiles
        if lo == 0 and hi == 0:
            return set()

        lo = max(1, lo)
        for _ in range(max(40, spec.max_attempts * 8)):
            start = (rng.randrange(rows), rng.randrange(cols))
            open_tiles = {start}
            target_len = rng.randint(lo, hi)

            while len(open_tiles) < target_len:
                frontier = [
                    (r + dr, c + dc)
                    for r, c in open_tiles
                    for dr, dc in _DIRS
                    if 0 <= r + dr < rows and 0 <= c + dc < cols and (r + dr, c + dc) not in open_tiles
                ]
                if not frontier:
                    break
                open_tiles.add(rng.choice(frontier))

            if len(open_tiles) >= lo:
                return open_tiles
        return None

    def generate_terrain(self, specification: TerrainGenerationSpec, seed: int) -> Terrain:
        rng = random.Random(seed)
        topo = specification.topology
        if topo is TerrainTopology.STRAIGHT_PATH:
            tiles = self._gen_straight(specification, rng)
        elif topo is TerrainTopology.BENT_PATH:
            tiles = self._gen_bent(specification, rng)
        elif topo is TerrainTopology.BRANCHING_TREE:
            tiles = self._gen_tree(specification, rng)
        else:
            tiles = self._gen_general(specification, rng)

        if tiles is None:
            raise GenerationFailure("TerrainGenerator", "Unable to generate valid terrain for spec.")
        return self._to_terrain(specification.rows, specification.columns, tiles)