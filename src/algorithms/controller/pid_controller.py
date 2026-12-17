from src.utils.math_utils import _clamp

TIMESTEP = 1e-2

DEFAULT_CONFIG_PID = {
    # steering PID: error in pixels -> steer in deci-degrees
    "KP": 1.5,
    "KI": 0.0,
    "KD": 0.05,
    "STEER_LIMIT": 250,            # deci-degrees (+-25 deg)
    "STEER_SIGN": 1,               # flip to -1 if the car steers away from the centre
    # speed ramp in mm/s (donkeycar-style throttle stepping)
    "BASE_SPEED": 150,
    "SPEED_MIN": 100,
    "SPEED_STEP": 10,
    "ERROR_SLOW_THRESHOLD_PX": 40,
    "MAX_SPEED": 200,
    "MIN_SPEED": 0
}

class LongitudinalPID:
    """Longitudinal PID controller."""

    def __init__(self):
        self.kp = DEFAULT_CONFIG_PID["KP"] # Proportional Gain of the Controller
        self.ki = DEFAULT_CONFIG_PID["KI"] # Integral Gain of the Controller
        self.kd = DEFAULT_CONFIG_PID["KD"] # Derivative Gain of the Controller
        self.prev_error = 0
        self.integral_value = 0
        self.dt = TIMESTEP

    def __init__(self, kp, ki, kd, outMin, outMax):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.prev_error = 0
        self.integral_value = 0
        self.outMin = outMin
        self.outMax = outMax
        self.reset()

    def reset(self):
        self._integral = 0.0
        self._prevError = None

    def __call__(self, error, dt):
        dt = max(float(dt), 1e-3)
        if self.ki:
            self._integral += error * dt
            # keep the integral term alone within the output range
            self._integral = _clamp(self._integral, self.outMin / abs(self.ki), self.outMax / abs(self.ki))
        derivative = 0.0 if self._prevError is None else (error - self._prevError) / dt
        self._prevError = error
        output = self.kp * error + self.ki * self._integral + self.kd * derivative
        return _clamp(output, self.outMin, self.outMax)

    def loop(self, speed_to_reach : float, speed_actual : float):
        """ loop:
            error := setpoint − measured_value
            proportional := error;
            integral := integral + error × dt
            derivative := (error - previous_error) / dt
            output := Kp × proportional + Ki × integral + Kd × derivative
            previous_error := error
            wait(dt)
            goto loop 
        """
        error = speed_to_reach - speed_actual
        proportional = error
        self.integral_value = self.integral_value + error * TIMESTEP
        derivative = (error - self.prev_error) / TIMESTEP
        output = self.kp * proportional + self.ki * self.integral_value + self.kd * derivative
        self.prev_error = error

        return _clamp(output, DEFAULT_CONFIG_PID["MIN_SPEED"], DEFAULT_CONFIG_PID["MAX_SPEED"])