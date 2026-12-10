from flatland.envs.rail_env import RailEnv
from flatland.envs.rail_generators import sparse_rail_generator
from flatland.envs.line_generators import sparse_line_generator
from flatland.envs.malfunction_generators import ParamMalfunctionGen, MalfunctionParameters
from flatland.envs.observations import TreeObsForRailEnv
from flatland.envs.predictions import ShortestPathPredictorForRailEnv

# initializare Environment

def create_flatland_env(width=25, height=25, trains=3, stops=3,malfunction_rate=1/200, min_duration=10, max_duration=25,
    speed_ratios=None, max_depth=2, predictor_depth=30, seed=42):

    if speed_ratios is None:
        speed_ratios = {1.0: 1.0}

    shortest_path_predictor = ShortestPathPredictorForRailEnv(max_depth=predictor_depth)
    tree_observation = TreeObsForRailEnv(max_depth=max_depth,predictor=shortest_path_predictor)
    malfunction_params = MalfunctionParameters(
        malfunction_rate=malfunction_rate,
        min_duration=min_duration,
        max_duration=max_duration
    )
    env = RailEnv(width=width,
                  height=height,
                  rail_generator=sparse_rail_generator(
                                            max_num_cities=stops,
                                            seed=seed,
                                            grid_mode=False,
                                            max_rails_between_cities=2,
                                            max_rail_pairs_in_city=1),
        line_generator=sparse_line_generator(speed_ratio_map=speed_ratios),
        number_of_agents=trains,
        malfunction_generator=ParamMalfunctionGen(malfunction_params),
        obs_builder_object=tree_observation,
        random_seed=seed)
    env.reset(regenerate_rail=True, regenerate_schedule=True)
    return env

LEVELS = {
    1: {"width": 25, "height": 25, "trains": 3, "stops": 3,
        "malfunction_rate": 0.0, "min_duration": 0, "max_duration": 0, "speed_ratios": {1.0: 1.0}},
    2: {"width": 30, "height": 30, "trains": 5, "stops": 4,
        "malfunction_rate": 1/300, "min_duration": 10, "max_duration": 20, "speed_ratios": {1.0: 0.7, 0.5: 0.3}},
    3: {"width": 40, "height": 40, "trains": 8, "stops": 6,
        "malfunction_rate": 1/200, "min_duration": 15, "max_duration": 30, "speed_ratios": {1.0: 0.5, 0.5: 0.3, 0.33: 0.2}},
    4: {"width": 50, "height": 50, "trains": 10, "stops": 8,
        "malfunction_rate": 1/100, "min_duration": 20, "max_duration": 40, "speed_ratios": {1.0: 0.4, 0.5: 0.3, 0.33: 0.2, 0.25: 0.1}},
} 

if __name__ == "__main__":
    envs = {}
    for level, cfg in LEVELS.items():
        envs[level] = create_flatland_env(
            width=cfg["width"],
            height=cfg["height"],
            trains=cfg["trains"],
            stops=cfg["stops"],
            malfunction_rate=cfg["malfunction_rate"],
            min_duration=cfg["min_duration"],
            max_duration=cfg["max_duration"],
            speed_ratios=cfg["speed_ratios"]
        )
        print(f"Nivel {level} - nr. trenuri: {envs[level].get_num_agents()}")