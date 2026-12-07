"""Select one public action from each immutable world observation."""

from collections import deque

from src.api import (
    Position,
    WorldAction,
    WorldActionType,
    WorldSnapshot,
)

_DIRECTIONS: tuple[tuple[WorldActionType, int, int], ...] = (
    (WorldActionType.MOVE_NORTH, -1, 0),
    (WorldActionType.MOVE_SOUTH, 1, 0),
    (WorldActionType.MOVE_WEST, 0, -1),
    (WorldActionType.MOVE_EAST, 0, 1),
)


class AgentController:
    """A new controller is constructed for each run; arrival still needs EXIT."""

    def __init__(self) -> None:
        self.algorithm = "bfs"
        self._cached_path: deque[WorldActionType] = deque()
        self._cached_target: Position | None = None
        self._last_pos: Position | None = None

    def _patrol_occupied_at(self, state: WorldSnapshot, turn_offset: int) -> set[Position]:
        occupied: set[Position] = set()
        target_turn = state.turn + turn_offset
        for patrol in state.level.patrols:
            period = len(patrol.positions)
            occupied.add(patrol.positions[(patrol.initial_phase + target_turn) % period])
        return occupied

    def _static_enemy_map(self, state: WorldSnapshot) -> dict[Position, tuple[str, int]]:
        """Map active non-patrol enemy positions to (enemy_id, encounter_penalty)."""
        defeated = set(state.defeated_enemy_ids)
        patrol_ids = {p.enemy_id for p in state.level.patrols}
        obs_map = {o.enemy_id: o for o in state.enemy_observations}
        enemies: dict[Position, tuple[str, int]] = {}

        for enemy in state.level.enemies:
            if enemy.enemy_id in defeated or enemy.enemy_id in patrol_ids:
                continue
            obs = obs_map.get(enemy.enemy_id)
            pos = (
                obs.position
                if (obs is not None and obs.position is not None)
                else enemy.position
            )
            enemies[pos] = (enemy.enemy_id, enemy.encounter_penalty)
        return enemies

    def _plan_spacetime_bfs(
        self,
        state: WorldSnapshot,
        goal: Position,
        blocked_tiles: set[Position],
        allowed: set[WorldActionType],
        max_horizon: int = 80,
    ) -> deque[WorldActionType]:
        """Time-aware BFS avoiding dynamic patrols at both turn t and t+1."""
        start = state.agent_position
        if start == goal:
            return deque()

        has_patrols = bool(state.level.patrols)
        horizon = min(max_horizon, max(1, state.max_turns - state.turn)) if has_patrols else 1

        # State: (row, col, t_mod)
        start_node = (start.row, start.column, 0)
        queue: deque[tuple[int, int, int]] = deque([start_node])
        came_from: dict[tuple[int, int, int], tuple[tuple[int, int, int] | None, WorldActionType | None]] = {
            start_node: (None, None)
        }
        goal_node: tuple[int, int, int] | None = None

        while queue:
            r, c, t = queue.popleft()
            if (r, c) == (goal.row, goal.column):
                goal_node = (r, c, t)
                break
            if has_patrols and t + 1 >= horizon:
                continue

            next_t = t + 1 if has_patrols else 0
            patrol_now = self._patrol_occupied_at(state, t) if has_patrols else set()
            patrol_after = self._patrol_occupied_at(state, t + 1) if has_patrols else set()

            for action_type, dr, dc in _DIRECTIONS:
                if action_type not in allowed:
                    continue
                nr, nc = r + dr, c + dc
                nxt_pos = Position(nr, nc)
                if not state.is_in_bounds(nxt_pos):
                    continue
                if nxt_pos != goal and nxt_pos in blocked_tiles:
                    continue
                if nxt_pos != goal and not state.is_traversable(nxt_pos):
                    continue
                if nxt_pos in patrol_now or nxt_pos in patrol_after:
                    continue

                nxt_node = (nr, nc, next_t)
                if nxt_node not in came_from:
                    came_from[nxt_node] = ((r, c, t), action_type)
                    queue.append(nxt_node)

            if has_patrols and WorldActionType.WAIT in allowed:
                stay_pos = Position(r, c)
                if stay_pos not in patrol_after:
                    wait_node = (r, c, next_t)
                    if wait_node not in came_from:
                        came_from[wait_node] = ((r, c, t), WorldActionType.WAIT)
                        queue.append(wait_node)

        if goal_node is None:
            return deque()

        actions: deque[WorldActionType] = deque()
        curr: tuple[int, int, int] | None = goal_node
        while curr is not None and came_from[curr][0] is not None:
            parent, action_type = came_from[curr]
            if action_type is not None:
                actions.appendleft(action_type)
            curr = parent
        return actions

    def _plan_exit_facing_south(
        self,
        state: WorldSnapshot,
        exit_pos: Position,
        blocked_tiles: set[Position],
        allowed: set[WorldActionType],
    ) -> deque[WorldActionType]:
        """Approach exit_pos from its north tile so the final move is MOVE_SOUTH."""
        north_of_exit = Position(exit_pos.row - 1, exit_pos.column)
        patrol_now = self._patrol_occupied_at(state, 0)
        patrol_next = self._patrol_occupied_at(state, 1)

        if (
            state.agent_position == north_of_exit
            and WorldActionType.MOVE_SOUTH in allowed
            and exit_pos not in blocked_tiles
            and exit_pos not in patrol_now
            and exit_pos not in patrol_next
        ):
            return deque([WorldActionType.MOVE_SOUTH])

        if (
            state.agent_position != north_of_exit
            and state.is_in_bounds(north_of_exit)
            and state.is_traversable(north_of_exit)
            and north_of_exit not in blocked_tiles
        ):
            path_to_north = self._plan_spacetime_bfs(
                state, north_of_exit, blocked_tiles, allowed
            )
            if path_to_north:
                # Verify final step onto exit_pos is clear of patrols at arrival turn
                arrival_offset = len(path_to_north)
                if (
                    exit_pos not in self._patrol_occupied_at(state, arrival_offset)
                    and exit_pos not in self._patrol_occupied_at(state, arrival_offset + 1)
                ):
                    path_to_north.append(WorldActionType.MOVE_SOUTH)
                    return path_to_north

        return self._plan_spacetime_bfs(state, exit_pos, blocked_tiles, allowed)

    def choose_action(self, state: WorldSnapshot, agent_id: str) -> WorldAction:
        current_pos = state.agent_position
        exit_pos = state.exit_position
        allowed = set(state.allowed_actions)
        collected = set(state.collected_artifact_ids)
        has_patrols = bool(state.level.patrols)

        static_enemies = self._static_enemy_map(state)
        static_positions = set(static_enemies.keys())
        patrol_now = self._patrol_occupied_at(state, 0)
        patrol_next = self._patrol_occupied_at(state, 1)

        # Invalidate cache on dynamic maps or if position did not advance
        if has_patrols or (self._last_pos is not None and current_pos == self._last_pos):
            self._cached_path.clear()
        self._last_pos = current_pos

        # 1. Collect artifact immediately when standing on its tile
        if WorldActionType.COLLECT in allowed:
            for artifact in state.level.artifacts:
                if artifact.artifact_id not in collected and artifact.position == current_pos:
                    self._cached_path.clear()
                    self._cached_target = None
                    return WorldAction(WorldActionType.COLLECT, target_id=artifact.artifact_id)

        # 2. Exit immediately once standing on the exit tile
        if current_pos == exit_pos and WorldActionType.EXIT in allowed:
            return WorldAction(WorldActionType.EXIT)

        # 3. Reuse cached path on static maps if next move is valid and unblocked
        if not has_patrols and self._cached_path and self._cached_target is not None:
            next_act = self._cached_path[0]
            if next_act in allowed:
                dr, dc = next((r, c) for a, r, c in _DIRECTIONS if a == next_act)
                nxt_tile = Position(current_pos.row + dr, current_pos.column + dc)
                if nxt_tile not in static_positions and state.is_traversable(nxt_tile):
                    self._cached_path.popleft()
                    return WorldAction(next_act)
            self._cached_path.clear()

        # 4. Evaluate uncollected artifacts by net score gain
        remaining_artifacts = [
            a for a in state.level.artifacts if a.artifact_id not in collected
        ]
        remaining_artifacts.sort(
            key=lambda a: (current_pos.manhattan_distance(a.position), -a.value)
        )

        chosen_target: Position | None = None
        chosen_path: deque[WorldActionType] = deque()

        # Pass A: Reachable without fighting any static enemy
        for artifact in remaining_artifacts:
            if artifact.position in static_positions:
                continue
            path = self._plan_spacetime_bfs(
                state, artifact.position, blocked_tiles=static_positions, allowed=allowed
            )
            if path:
                # Ensure enough turns remain to collect and still reach exit
                remaining_turns = (state.deadline_turn or state.max_turns) - state.turn
                est_exit_steps = artifact.position.manhattan_distance(exit_pos) + 2
                if len(path) + est_exit_steps <= remaining_turns:
                    chosen_target = artifact.position
                    chosen_path = path
                    break

        # Pass B: Guarded by static enemies — engage ONLY if net points gained > 0
        if not chosen_path and remaining_artifacts and WorldActionType.ENGAGE in allowed:
            for artifact in remaining_artifacts:
                path_through = self._plan_spacetime_bfs(
                    state, artifact.position, blocked_tiles=set(), allowed=allowed
                )
                if not path_through:
                    continue
                # Sum penalties of static enemies along this path
                sim_r, sim_c = current_pos.row, current_pos.column
                total_penalty = 0
                fights = 0
                for act in path_through:
                    dr, dc = next((r, c) for a, r, c in _DIRECTIONS if a == act)
                    sim_r, sim_c = sim_r + dr, sim_c + dc
                    info = static_enemies.get(Position(sim_r, sim_c))
                    if info is not None:
                        total_penalty += info[1]
                        fights += 1
                step_cost = (len(path_through) + fights) * state.deduction_rate
                if artifact.value > total_penalty + step_cost:
                    chosen_target = artifact.position
                    chosen_path = path_through
                    break

        # 5. Route to EXIT (preferring north approach -> MOVE_SOUTH front-facing pose)
        if not chosen_path:
            chosen_target = exit_pos
            chosen_path = self._plan_exit_facing_south(
                state, exit_pos, blocked_tiles=static_positions, allowed=allowed
            )
            if not chosen_path and WorldActionType.ENGAGE in allowed:
                chosen_path = self._plan_exit_facing_south(
                    state, exit_pos, blocked_tiles=set(), allowed=allowed
                )

        # 6. Execute next step (or ENGAGE if the next step has a static enemy)
        if chosen_path:
            self._cached_target = chosen_target
            next_move = chosen_path[0]
            if next_move == WorldActionType.WAIT:
                chosen_path.popleft()
                self._cached_path = chosen_path
                return WorldAction.wait()

            dr, dc = next((r, c) for a, r, c in _DIRECTIONS if a == next_move)
            nxt_tile = Position(current_pos.row + dr, current_pos.column + dc)

            if nxt_tile in static_enemies and WorldActionType.ENGAGE in allowed:
                self._cached_path.clear()
                return WorldAction(WorldActionType.ENGAGE, target_id=static_enemies[nxt_tile][0])

            chosen_path.popleft()
            self._cached_path = chosen_path
            if next_move in allowed:
                return WorldAction(next_move)

        # 7. Safe fallback move
        for action_type, d_row, d_col in _DIRECTIONS:
            if action_type in allowed:
                nxt = Position(current_pos.row + d_row, current_pos.column + d_col)
                if (
                    state.is_traversable(nxt)
                    and nxt not in static_positions
                    and nxt not in patrol_now
                    and nxt not in patrol_next
                ):
                    return WorldAction(action_type)

        if WorldActionType.WAIT in allowed and current_pos not in patrol_next:
            return WorldAction.wait()

        for action_type, d_row, d_col in _DIRECTIONS:
            if action_type in allowed:
                nxt = Position(current_pos.row + d_row, current_pos.column + d_col)
                if state.is_traversable(nxt) and nxt not in patrol_now and nxt not in patrol_next:
                    return WorldAction(action_type)

        return WorldAction.wait()