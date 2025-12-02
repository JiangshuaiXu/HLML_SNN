import numpy as np
from typing import List, Tuple

def split_cifar10_tasks(num_tasks: int = 5, seed: int = 42, shuffle: bool = True) -> List[List[int]]:
    np.random.seed(seed)
    classes = np.arange(10)
    if shuffle:
        np.random.shuffle(classes)
    classes_per_task = 10 // num_tasks
    return [classes[i * classes_per_task: (i + 1) * classes_per_task].tolist()
            for i in range(num_tasks)]
