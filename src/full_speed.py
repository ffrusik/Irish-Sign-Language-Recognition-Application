import ctypes
import sys

PROCESS_POWER_THROTTLING = 4   # which process setting we change
EXECUTION_SPEED = 1            # the rule that slows a program down

class PowerThrottlingState(ctypes.Structure):
  # same three fields as PROCESS_POWER_THROTTLING_STATE in Windows
  _fields_ = [
    ("Version", ctypes.c_ulong),
    ("ControlMask", ctypes.c_ulong),   # which rules we want to control
    ("StateMask", ctypes.c_ulong),     # 1 = rule on, 0 = rule off
  ]

def keep_full_speed():
  # ask Windows not to slow this program down when another window is in front
  if sys.platform != "win32":
    return
  kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
  kernel32.GetCurrentProcess.restype = ctypes.c_void_p
  kernel32.SetProcessInformation.argtypes = [
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]

  state = PowerThrottlingState(Version=1, ControlMask=EXECUTION_SPEED, StateMask=0)
  ok = kernel32.SetProcessInformation(
    kernel32.GetCurrentProcess(), PROCESS_POWER_THROTTLING,
    ctypes.byref(state), ctypes.sizeof(state))
  if not ok:
    print("could not turn off slowdown, error", ctypes.get_last_error())