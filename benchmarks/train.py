import time

from spiral import train

t = time.perf_counter()
train()
print(time.perf_counter() - t)
