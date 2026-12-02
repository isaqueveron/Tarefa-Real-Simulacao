import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm

from modelo_torre_destilacao import ColunaDestilacao
from controladores import PIDController

# =============================================================================
# REJEICAO DE PERTURBACAO PERIODICA em zF (modelo NAO linear)
#   zF(t) = 0.5 + 0.01*sin(W_PERT*t + phi)
# Compara:  'PI' -> cascata PI da secao anterior (sem feedforward)
#           'MI' -> cascata com modelo interno em +-j0.2 + pre-filtros
# Tempo em MINUTOS. Salvar este arquivo na mesma pasta dos outros tres.
# =============================================================================
PASSO = 0.005
TEMPO_TOTAL_MIN = 400.0
JANELA_AJUSTE_MIN = 95.0            # ultimos 95 min (~3 periodos) para o ajuste

AMPLITUDE_PERT = 0.01
W_PERT = 0.2                        # frequencia REAL da perturbacao [rad/min]
                                    # (use 0.22 para o ensaio de erro de frequencia)
W_MODELO = 0.2                      # frequencia embutida no controlador (fixa)
FASES = [0.0, np.pi / 2]            # phi a testar
ESTRUTURAS = ['PI', 'MI']

UL0 = UV0 = 0.5
ZF0 = 0.5
L0, V0 = 1.5, 2.0
XD_REF, XB_REF = 0.90, 0.10         # referencias nominais (constantes)

# --- Malhas internas (inalteradas) ---
POLO_DESEJADO = 10.87
Z_L, K_L = 2.0, POLO_DESEJADO / 12.0
Z_V, K_V = 1.25, POLO_DESEJADO / 10.0

# --- PI externo (secao anterior) ---
KP_XD, KI_XD = 6.0, 3.0
KP_XB, KI_XB = -7.0, -3.5
LIM_LR = LIM_VR = 0.3

# --- Controladores com modelo interno: C(s) = K*(s+z)(s^2+a s+b)/(s(s^2+w0^2)) ---
K_D, NUM_D = 11.75, np.polymul([1, 0.792], [1, 0.710, 0.269])
K_B, NUM_B = -10.22, np.polymul([1, 1.034], [1, 0.703, 0.238])


# -----------------------------------------------------------------------------
# Sistema linear em espaco de estados (forma canonica controlavel), discretizado
# exatamente (ZOH) com expm. Serve para o controlador e para o pre-filtro.
# -----------------------------------------------------------------------------
class SistemaLinear:
    def __init__(self, num, den, dt):
        den = np.asarray(den, float)
        num = np.asarray(num, float)
        den, num = den / den[0], num / den[0]
        n = len(den) - 1
        num = np.concatenate([np.zeros(n + 1 - len(num)), num])   # mesmo tamanho de den
        A = np.zeros((n, n))
        A[:-1, 1:] = np.eye(n - 1)
        A[-1, :] = -den[:0:-1]
        B = np.zeros((n, 1)); B[-1, 0] = 1.0
        self.D = num[0]
        self.C = (num[:0:-1] - num[0] * den[:0:-1]).reshape(1, n)
        M = np.zeros((n + 1, n + 1))
        M[:n, :n] = A * dt
        M[:n, n:] = B * dt
        E = expm(M)
        self.Ad, self.Bd = E[:n, :n], E[:n, n:]
        self.x = np.zeros((n, 1))

    def saida(self, u):
        return (self.C @ self.x).item() + self.D * u

    def avancar(self, u):
        self.x = self.Ad @ self.x + self.Bd * u


class ControladorMI:
    """C(s) = K*num(s)/(s(s^2+w0^2)) com saturacao e congelamento do estado."""
    def __init__(self, K, num, w0, dt, lim):
        self.sys = SistemaLinear(K * np.asarray(num), [1.0, 0.0, w0**2, 0.0], dt)
        self.lim = lim

    def compute(self, erro):
        y = self.sys.saida(erro)
        if abs(y) < self.lim:                 # anti-windup: congela se saturar
            self.sys.avancar(erro)
        return float(np.clip(y, -self.lim, self.lim))


def simular(estrutura, fase):
    coluna = ColunaDestilacao(abertura_inicial_refluxo=UL0,
                              abertura_inicial_vapor=UV0,
                              composicao_alimentacao_inicial=ZF0)
    pi_L = PIDController(K_L, K_L * Z_L, 0.0, -0.2, 0.2)
    pi_V = PIDController(K_V, K_V * Z_V, 0.0, -0.2, 0.2)

    if estrutura == 'PI':
        c_D = PIDController(KP_XD, KI_XD, 0.0, -LIM_LR, LIM_LR)
        c_B = PIDController(KP_XB, KI_XB, 0.0, -LIM_VR, LIM_VR)
    else:
        c_D = ControladorMI(K_D, NUM_D, W_MODELO, PASSO, LIM_LR)
        c_B = ControladorMI(K_B, NUM_B, W_MODELO, PASSO, LIM_VR)
        # pre-filtros omitidos: referencia constante => desvio de referencia nulo

    n = int(TEMPO_TOTAL_MIN / PASSO)
    t_v = np.arange(n) * PASSO
    xD = np.zeros(n); xB = np.zeros(n); zF_v = np.zeros(n)
    uL_v = np.zeros(n); uV_v = np.zeros(n)

    for i in range(n):
        t = t_v[i]
        zF = ZF0 + AMPLITUDE_PERT * np.sin(W_PERT * t + fase)

        if estrutura == 'PI':
            dL = c_D.compute(XD_REF, coluna.get_composicao_destilado(), PASSO)
            dV = c_B.compute(XB_REF, coluna.get_composicao_fundo(), PASSO)
        else:
            dL = c_D.compute(XD_REF - coluna.get_composicao_destilado())
            dV = c_B.compute(XB_REF - coluna.get_composicao_fundo())

        uL = UL0 + pi_L.compute(L0 + dL, coluna.get_vazao_refluxo(), PASSO)
        uV = UV0 + pi_V.compute(V0 + dV, coluna.get_vazao_vapor(), PASSO)

        coluna.executar_passo_simulacao(uL, uV, PASSO, composicao_alimentacao=zF)

        xD[i] = coluna.get_composicao_destilado()
        xB[i] = coluna.get_composicao_fundo()
        zF_v[i] = zF
        uL_v[i] = coluna.get_abertura_refluxo()
        uV_v[i] = coluna.get_abertura_vapor()

    return t_v, xD, xB, zF_v, uL_v, uV_v


def amplitude_residual(t, y, w, janela):
    """Ajuste por minimos quadrados y = a sin(wt) + b cos(wt) + c na janela final."""
    m = t >= (t[-1] - janela)
    A = np.column_stack([np.sin(w * t[m]), np.cos(w * t[m]), np.ones(m.sum())])
    a, b, _ = np.linalg.lstsq(A, y[m], rcond=None)[0]
    return float(np.hypot(a, b))


# -----------------------------------------------------------------------------
# Ensaios
# -----------------------------------------------------------------------------
print(f"Perturbacao: zF = 0.5 + {AMPLITUDE_PERT}*sin({W_PERT} t + phi) | "
      f"modelo interno em {W_MODELO} rad/min")
res = {}
for est in ESTRUTURAS:
    for fase in FASES:
        r = simular(est, fase)
        res[(est, fase)] = r
        t, xD, xB, zF, uL, uV = r
        print(f"\n[{est}] phi = {fase:.4f} rad")
        print(f"  Amplitude residual em {W_PERT} rad/min: "
              f"xD = {amplitude_residual(t, xD, W_PERT, JANELA_AJUSTE_MIN):.3e} | "
              f"xB = {amplitude_residual(t, xB, W_PERT, JANELA_AJUSTE_MIN):.3e}")
        print(f"  Desvio maximo (todo o ensaio): "
              f"xD = {np.max(np.abs(xD - XD_REF)):.3e} | xB = {np.max(np.abs(xB - XB_REF)):.3e}")
        print(f"  uL: [{uL.min():.3f}, {uL.max():.3f}] | uV: [{uV.min():.3f}, {uV.max():.3f}]")

# -----------------------------------------------------------------------------
# Graficos (fase = ultima da lista): desvios e envelope por periodo (log)
# -----------------------------------------------------------------------------
fase_plot = FASES[-1]
cores = {'PI': 'tab:blue', 'MI': 'tab:red'}
fig, axs = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f'Rejeicao de perturbacao periodica (phi = {fase_plot:.2f} rad, w = {W_PERT} rad/min)',
             fontweight='bold')
periodo = 2 * np.pi / W_PERT
for est in ESTRUTURAS:
    t, xD, xB, *_ = res[(est, fase_plot)]
    for j, (y, ref, nome) in enumerate([(xD, XD_REF, 'xD'), (xB, XB_REF, 'xB')]):
        axs[0, j].plot(t, y - ref, color=cores[est], label=est)
        axs[0, j].set_ylabel(f'{nome} - ref')
        # envelope: maximo |desvio| em cada periodo
        k = int(periodo / PASSO)
        nper = len(y) // k
        env = [np.max(np.abs(y[p*k:(p+1)*k] - ref - np.mean(y[p*k:(p+1)*k] - ref)))
               for p in range(nper)]
        axs[1, j].semilogy((np.arange(nper) + 0.5) * periodo, np.maximum(env, 1e-16),
                           color=cores[est], marker='o', ms=3, label=est)
        axs[1, j].set_ylabel(f'envelope de {nome} (log)')
        axs[1, j].set_xlabel('Tempo [min]')
for ax in axs.flat:
    ax.grid(True, ls='--'); ax.legend()
plt.tight_layout()
fig.savefig("rejeicao_periodica_naolinear.pdf", bbox_inches='tight')
plt.show()