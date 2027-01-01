import numpy as np
from flatland.envs.observations import TreeObsForRailEnv
from flatland.envs.step_utils.states import TrainState

# ordinea copiilor din TreeObsForRailEnv: L (left), F (forward), R (right), B (backward)
BRANCH_KEYS = getattr(TreeObsForRailEnv, "tree_explored_actions_char", ["L", "F", "R", "B"])
FEATURES_PER_NODE = 12 # 7 distante + 5 informatii 

def _collect_nodes(node, depth: int, max_depth: int, out: list) -> None:
    # parcurg arborele pe adancime in ordine fixa si pastrez pozitia nodurilor lipsa
    if node is None or not hasattr(node, "childs"):
        branch_factor = len(BRANCH_KEYS)
        missing_count = sum(branch_factor ** d for d in range(max_depth - depth + 1))
        out.extend([None] * missing_count)
        return
    out.append(node)
    if depth < max_depth:
        childs = node.childs if isinstance(node.childs, dict) else {}
        for key in BRANCH_KEYS:
            _collect_nodes(childs.get(key), depth + 1, max_depth, out)

def _scale_value(value, max_val: float) -> float:
    # inlocuiesc inf/NaN cu -1.0 si scalez valorile finite in [0.0; 1.0]
    if value is None:
        return -1.0

    try:
        num = float(value)
    except (TypeError, ValueError):
        print(f"[DEBUG] Valoare neconvertibila: type = {type(value)}, value = {value!r}")
        return -1.0
    
    if not np.isfinite(num):
        return -1.0
    
    if max_val <= 0:
        return 0.0
    
    return float(np.clip(value, 0.0, max_val) / max_val)

def normalize_obs(tree_obs, max_depth: int = 2, max_dist: float = 100.0, max_agents: float = 10.0, max_malfunction: float = 40.0) -> np.ndarray:
    # transform un obiect TreeObsForRailEnv intr un vector plat de 252 float32
    # valorile lipsa/infinit devin -1.0
    # valorile finite sunt taiate si scalate in [0.0; 1.0]
    # interval final: [-1.0; 1.0]
    nodes = []
    _collect_nodes(tree_obs, depth = 0, max_depth = max_depth, out = nodes)

    features = []
    for node in nodes:
        if node is None:
            features.extend([-1.0] * FEATURES_PER_NODE)
            continue
        # 6 distante pe ramura + distanta minima pana la tinta
        dist_vals = [
            node.dist_own_target_encountered,
            node.dist_other_target_encountered,
            node.dist_other_agent_encountered,
            node.dist_potential_conflict,
            node.dist_unusable_switch,
            node.dist_to_next_branch,
            node.dist_min_to_target
        ]
        # 5 statistici despre agentii intalniti pe ramura
        agent_vals = [
            (node.num_agents_same_direction, max_agents),
            (node.num_agents_opposite_direction, max_agents),
            (node.num_agents_malfunctioning, max_malfunction),
            (node.speed_min_fractional, 1.0),
            (node.num_agents_ready_to_depart, max_agents)
        ]
        features.extend(_scale_value(v, max_dist) for v in dist_vals)
        features.extend(_scale_value(v, scale) for v, scale in agent_vals)
    return np.asarray(features, dtype = np.float32)

def sees_other_train(env, handle: int) -> bool:
    # True daca trenul handle vede alt tren in fata, pe ramurile din observatia lui
    others = [a for a in env.agents if a.handle != handle and a.state != TrainState.DONE]
    if not others: # pe o bucla, trenul se poate vedea pe el insusi
        return False
    nodes = []
    _collect_nodes(env.obs_dict.get(handle), depth = 0, max_depth = 2, out = nodes)
    # sar peste radacina, care are mereu 0 la distante
    return any(node is not None and np.isfinite(node.dist_other_agent_encountered) for node in nodes[1:])

def valid_actions(env, handle: int) -> np.ndarray:
    # returnez masca booleana a actiunilor posibile pt trenul handle
    # 0: DO_NOTHING, 1:MOVE_LEFT, 2: MOVE_FORWARD, 3: MOVE_RIGHT, 4: STOP_MOVING
    # garanteaza ca cel putin o actiune este true
    mask = np.zeros(5, dtype = bool)
    agent = env.agents[handle]

    # tren ajuns la destinatie sau defect
    if agent.state == TrainState.DONE:
        mask[0] = True
        return mask

    malfunction_state = getattr(TrainState, "MALFUNCTION", None)
    ready_state = getattr(TrainState, "READY_TO_DEPART", None)

    # tren care nu este inca pe sine 
    if agent.current_configuration is None:
        if ready_state is not None and agent.state == ready_state:
            can_wait = sees_other_train(env, handle)
            mask[0] = can_wait # asteapta
            mask[2] = True # intra pe sine
            mask[4] = can_wait # sta pe loc
        else:
            mask[0] = True
        return mask

    if malfunction_state is not None and agent.state == malfunction_state:
        mask[0] = True
        return mask

    pos, direction = agent.current_configuration
    if pos is None or direction is None:
        mask[0] = True
        return mask

    # 0 = nord, 1 = est, 2 = sud, 3 = vest
    transitions = env.rail.get_transitions((pos, direction))

    left_dir = (direction - 1) % 4
    forward_dir = direction
    right_dir = (direction + 1) % 4
    back_dir = (direction + 2) % 4

    mask[0] = True
    mask[1] = bool(transitions[left_dir])
    mask[2] = bool(transitions[forward_dir])
    mask[3] = bool(transitions[right_dir])
    mask[4] = True

    # caz limita: fundatura -> permitem MOVE_FORWARD pentru intoarcere
    if not (mask[1] or mask[2] or mask[3]) and transitions[back_dir]:
        mask[2] = True

    # trenul poate astepta doar daca vede alt tren in fata, altfel invata sa stea pe loc
    if mask[1:4].any() and not sees_other_train(env, handle):
        mask[0] = False
        mask[4] = False

    return mask