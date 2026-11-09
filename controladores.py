class PIDController:
    def __init__(self, kp, ki, kd, out_min, out_max):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.erro_int = 0.0
        self.erro_ant = 0.0

        self.out_min = out_min
        self.out_max = out_max

    def compute(self, setpoint, measured_value, dt, active=True):
        if not active:
            return 0.0

        erro = setpoint - measured_value
        
        # --- Termo Proporcional ---
        P = self.kp * erro
        
        # --- Termo Derivativo ---
        D = self.kd * (erro - self.erro_ant) / dt
        
        saida_sem_I = P + (self.ki * self.erro_int) + D
        
        if self.out_min < saida_sem_I < self.out_max:
            self.erro_int += erro * dt # Integração numérica pelo método Retangular (Euler)
            
        # --- Termo Integral Final ---
        I = self.ki * self.erro_int
        
        # Saída final saturada
        output = P + I + D
        output_clipped = max(self.out_min, min(output, self.out_max))
        
        self.erro_ant = erro
        return output_clipped

    def reset(self):
        self.erro_int = 0.0
        self.erro_ant = 0.0

class CompensadorFeedforward:
    def __init__(self, ganho, tau_zero, tau_polo, passo_simulacao):
        """
        Implementa C(s) = K * (tau_zero * s + 1) / (tau_polo * s + 1)
        discretizado pelo método de Tustin.
        """
        Ts = passo_simulacao
        den = 2.0 * tau_polo + Ts
        
        # Coeficientes da equação de diferenças
        self.a1 = (2.0 * tau_polo - Ts) / den
        self.b0 = ganho * (2.0 * tau_zero + Ts) / den
        self.b1 = ganho * (Ts - 2.0 * tau_zero) / den
        
        self.u_ant = 0.0
        self.y_ant = 0.0

    def compute(self, u, active=True):
        if not active:
            return 0.0
            
        # Calcula a saída via equação de diferenças
        y = self.a1 * self.y_ant + self.b0 * u + self.b1 * self.u_ant
        
        # Atualiza os estados (memória) para a próxima iteração
        self.u_ant = u
        self.y_ant = y
        return y
        
    def reset(self):
        self.u_ant = 0.0
        self.y_ant = 0.0