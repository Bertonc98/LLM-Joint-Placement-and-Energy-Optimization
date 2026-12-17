import time

import gurobipy as gp
from gurobipy import GRB


def cb(model, where):
    if where == GRB.Callback.MIPNODE:
        # Get model objective
        obj = model.cbGet(GRB.Callback.MIPNODE_OBJBST)
        # Has objective changed?
        if abs(obj - model._cur_obj) > 1e-8:
            # If so, update incumbent and time
            model._cur_obj = obj
            model._time = time.time()

    # Terminate if objective has not improved in 20s
    try:
        if time.time() - model._time > 0.5:
            print("EARLY TERMINATION")
            model.terminate()
    except AttributeError:
        pass


if __name__ == "__main__":
    m = gp.Model("TEST_MODEL")

    n = 1000
    x = m.addVars(n, vtype=GRB.CONTINUOUS, name="x")
    for i in range(n):
        x[i].LB=5

    m.setObjective(
        gp.quicksum(x[i] for i in range(n)),
        GRB.MINIMIZE,
    )

    for i in range(n):
        m.addConstr(x[i] <= 5, name="UB")

    m.optimize(callback=cb)
