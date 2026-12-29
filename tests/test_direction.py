import numpy as np

from direction import get_direction


def make_values(before, after):
  # one number per frame: 30 frames before the movement, 30 frames after it
  return np.array([before] * 30 + [after] * 30)


def test_hand_moves_forward():
  sizes, depths = make_values(0.24, 0.32), make_values(2.6, 3.6)

  assert get_direction(sizes, depths) == "you"


def test_hand_moves_back():
  sizes, depths = make_values(0.32, 0.28), make_values(2.9, 2.8)

  assert get_direction(sizes, depths) == "me"


def test_hand_stays():
  sizes, depths = make_values(0.25, 0.28), make_values(2.8, 3.0)

  assert get_direction(sizes, depths) == "neutral"


def test_no_hands():
  nothing = np.full(60, np.nan)

  assert get_direction(nothing, nothing) is None


def test_small_hand_gives_the_same_answer():
  sizes, depths = make_values(0.24, 0.32), make_values(2.6, 3.6)

  assert get_direction(sizes * 0.7, depths) == get_direction(sizes, depths)