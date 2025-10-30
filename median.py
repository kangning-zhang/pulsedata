
from utilities.median import geometric_median
import matplotlib.pyplot as plt

import numpy as np


# points = [
#     [1, 1],
#     [1.2, 1],
#     [1, 0.8],
#     [3, 3],
#     [2.8, 3],
#     [3, 3.2],
#     [3.1, 2.9],
# ]

points = [
    [1, 1],
    [1.1, 1],
    [1, 0.9],
    [2, 3],
    [2.1, 3],
    [2, 3.1],
    # [2.1, 2.9],
    [3, 2],
    [3.1, 2],
    [3, 2.1],
]

# points = [
#     [1, 1],
#     [3, 2],
#     [2, 3]
# ]

plt.figure()
for point in points:
    plt.plot(*point, 'x')

colors = ['r', 'g', 'b']
for idx, method in enumerate(['simple', 'weiszfeld', 'minimize']):
    med = geometric_median(points, method=method)
    plt.plot(*med, 'o', color=colors[idx])

plt.show()
