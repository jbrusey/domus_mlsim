"""

scenario


Author
------
J. Brusey, 24 May 2021


Defines a scenario or start state for simulation.

Revised to use a singleton approach

"""

import pandas as pd
import importlib.resources

scenarios = pd.read_csv(
    str(importlib.resources.files(__package__).joinpath('model/scenarios.csv'))
)


def load_scenarios():
    return scenarios
