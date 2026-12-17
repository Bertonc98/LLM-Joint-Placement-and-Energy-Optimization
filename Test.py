import time

import gurobipy as gp
from gurobipy import GRB
import sys
import os
import shutil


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

    print("=== Python ===")
    print("Executable:", sys.executable)

    print("\n=== Gurobi Python package ===")
    print("Version:", gp.gurobi.version())
    print("Location:", gp.__file__)

    print("\n=== Gurobi executable ===")
    print("gurobi_cl:", shutil.which("gurobi_cl"))

    print("\n=== Environment ===")
    for key in ["GUROBI_HOME", "GRB_LICENSE_FILE"]:
        print(f"{key}: {os.environ.get(key)}")

    print("\n=== License test ===")
    try:
        with gp.Env() as env:
            print("Gurobi environment initialized successfully")
            with gp.Model("diagnostic", env=env) as model:
                model.optimize()
    except gp.GurobiError as e:
        print("Gurobi error:", e)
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
