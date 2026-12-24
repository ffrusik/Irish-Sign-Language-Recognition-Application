import sys
sys.path.insert(0, "src")

import numpy as np
from dataset import load_all, load_persons

X, y, sessions, names = load_all()
persons = load_persons()
print(len(X), len(persons))  # expected: 450, 450
print(np.unique(persons, return_counts=True))  # expected: P01, P02, P03 - 150 each
for p in np.unique(persons):
  mask = persons == p
  print(p, np.unique(sessions[mask], return_counts=True))  # expected: classes 0, 1, 2 - 50 each