import time

import numpy as np
from spiral import train

import dezero.cuda

t = time.perf_counter()
xp = np
if dezero.cuda.available:
    xp = dezero.cuda.cupy
train(xp)
print(time.perf_counter() - t)
