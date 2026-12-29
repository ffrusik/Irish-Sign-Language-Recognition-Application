import csv
import json

import numpy as np
from sklearn.linear_model import LogisticRegression

with open("data/meta/direction.csv") as f:
  rows = list(csv.DictReader(f))

X = np.array([[float(row["growth"]), float(row["forward"])] for row in rows])  # (61, 2)
y = np.array([row["answer"] for row in rows])                                  # (61, )
sessions = np.array([row["session"] for row in rows])

def train(X, y):
  # z-score first, same as for the GRU model
  mean, std = X.mean(axis=0), X.std(axis=0)
  model = LogisticRegression(C=3)
  model.fit((X - mean) / std, y)
  return model, mean, std

# train on one session, test on the other
for test_session in np.unique(sessions):
  test = sessions == test_session
  model, mean, std = train(X[~test], y[~test])
  predicted = model.predict((X[test] - mean) / std)
  print(f"test on session {test_session}: {(predicted == y[test]).sum()} / {test.sum()}")
  for right, answer in zip(y[test], predicted):
    if answer != right:
      print(f"  mistake: {right} -> {answer}")

# the final mode learns from everything we have
model, mean, std = train(X, y)
with open("models/direction.json", "w") as f:
  json.dump({
    "names": model.classes_.tolist(),
    "mean": mean.tolist(),
    "std": std.tolist(),
    "weights": model.coef_.tolist(),
    "bias": model.intercept_.tolist(),
  }, f, indent=2)
print("saved models/direction.json")