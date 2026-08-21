from pidkit import PID

class PIDController:
    def __init__(self, kp, ki, kd, dt, setpoint=0.0):
        self.pid = PID(kp=kp, ki=ki, kd=kd, setpoint=setpoint)
        self.dt = dt

    def act(self, obs) -> float:
        pv = obs[0] # x1
        u = self.pid.compute(pv=pv, dt=self.dt)
        return u