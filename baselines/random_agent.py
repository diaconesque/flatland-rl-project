import numpy as np

def random_policy(info, num_trains):
    actions={}
    for train in range(num_trains):
        if info["action_required"][train]:
            actions[train]=np.random.randint(0,5)
        else:
            actions[train]=0
    return actions

