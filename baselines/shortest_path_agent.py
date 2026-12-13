import sys
from pathlib import Path
import numpy as np
from flatland.envs.rail_env import RailEnvActions
from flatland.envs.step_utils.states import TrainState
from flatland.core.grid.grid4_utils import get_new_position
sys.path.append(str(Path(__file__).resolve().parent.parent))


class ShortestPathAgent:
    
    def __init__(self, env):
        self.env = env

    # gaseste toate mutarile valide dintr-o pozitie si o directie data
    def _get_valid_moves(self, pos, direction):

        transitions = self.env.rail.get_transitions((pos, direction)) # cerem hartii de sine tranzitiile permise (un tuplu de 4 valori booleene pt n,e,s,v)
        moves = [] # lista completa cu toate mutarile valide din acea celula

        # parcurgem cele 4 directii posibile de iesire din celula 
        # 0 - nord, 1 - est, 2 - sud, 3 - vest
        for new_dir in range(4):
            if transitions[new_dir]: # verificam daca sina permite iesirea in directia new_dir
                diff = (new_dir - direction) % 4 # diferenta de unghi (pasi de 90 de grade) intre directia noua si veche
                if diff == 0:
                    action = RailEnvActions.MOVE_FORWARD
                elif diff == 1:
                    action = RailEnvActions.MOVE_RIGHT
                elif diff == 3:
                    action = RailEnvActions.MOVE_LEFT
                else:
                    action = RailEnvActions.MOVE_FORWARD # intoarcerea la capat de linie se executa cu MOVE_FORWARD
                
                next_pos = get_new_position(pos, new_dir) # coordonatele (rand, coloana) celulei in care ajunge trenul daca merge in new_dir
                moves.append((action, next_pos, new_dir)) # adaugam tuplul (actiune, celula_urmatoare, directie_noua) in lista de mutari valide

        return moves 

    # alege actiunile trenurilor
    def select_action(self, obs, info):
        
        num_trains = self.env.get_num_agents()
        distance_map = self.env.distance_map.get() # extragem matricea 4D cu distantele minime precalculate pana la destinatie pentru fiecare tren
        actions = {} # dictionarul in care vom pune {id_tren: actiune_aleasa}
        occupied_cells = set() # aici retinem celulele ocupate in prezent de trenuri pe harta

        # parcurgem fiecare tren din lista de agenti ai mediului
        for agent in self.env.agents:
            if agent.current_configuration is not None and agent.state != TrainState.DONE:
                pos = agent.current_configuration[0]
                if pos is not None:
                    occupied_cells.add(pos) # adaugam celula in multimea celulelor ocupate in prezent

        reserved_cells = set() # aici retinem celulele in care alte trenuri au decis deja sa intre la acest pas

        for train in range(num_trains): # luam o decizie pe rand pentru fiecare tren 
            agent = self.env.agents[train]

            if not info["action_required"][train]:
                actions[train] = RailEnvActions.DO_NOTHING
                continue

            if agent.state in (TrainState.WAITING, TrainState.READY_TO_DEPART): # daca trenul asteaspta sa intre pe harta
                start_pos = agent.initial_configuration[0]
                if start_pos in occupied_cells or start_pos in reserved_cells: # verificam daca celula de intrare este deja ocupata sau rezervata de alt tren la acest pas
                    actions[train] = RailEnvActions.STOP_MOVING
                else:
                    actions[train] = RailEnvActions.MOVE_FORWARD
                    reserved_cells.add(start_pos) # rezervam celula de start ca sa nu intre si alt tren peste el la acelasi pas
                continue

            if agent.current_configuration is None:
                actions[train] = RailEnvActions.DO_NOTHING
                continue

            pos = agent.current_configuration[0]
            direction = agent.current_configuration[1]

            if pos is None or direction is None:
                actions[train] = RailEnvActions.DO_NOTHING
                continue

            valid_moves = self._get_valid_moves(pos, direction)

            best_action = RailEnvActions.STOP_MOVING #in caz ca nu gasim niciun drum valid
            best_dist = np.inf
            best_next_pos = None

            # pt fiecare mutare valida gasita
            for action_id, next_pos, next_dir in valid_moves:
                # citim din distance_map cat mai are de mers acest tren din celula next_pos cu directia next_dir
                dist = distance_map[train, next_pos[0], next_pos[1], next_dir]
                if dist < best_dist:
                    best_dist = dist
                    best_action = action_id
                    best_next_pos = next_pos

            if best_next_pos is not None:
                # verificam daca acea celula urm este ocupata sau rezervata de alt tren
                if best_next_pos in occupied_cells or best_next_pos in reserved_cells:
                    actions[train] = RailEnvActions.STOP_MOVING
                    reserved_cells.add(pos) # rezervam celula lui curenta, pentru ca ramane acolo
                else:
                    actions[train] = best_action
                    reserved_cells.add(best_next_pos)
                    occupied_cells.discard(pos)
            else:
                actions[train] = RailEnvActions.STOP_MOVING

        return actions #dictionarul complet cu actiunile alese pentru toate trenurile