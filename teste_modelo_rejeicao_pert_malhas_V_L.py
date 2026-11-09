import numpy as np
import matplotlib.pyplot as plt

from modelo_torre_destilacao import ColunaDestilacao
from controladores import PIDController

# =============================================================================
# REJEICAO DE DEGRAUS EM dL E dV (item 4) - tempo em MINUTOS
# Referencias de vazao nominais. Compara COM PI de vazao x SEM realimentacao.
# =============================================================================
PASSO_SIMULACAO_MIN = 0.005
TEMPO_TOTAL_MIN = 40.0
TEMPO_DEGRAU_MIN = 1.0
AMPLITUDE_DEGRAU_D = 0.10        # degrau em dL ou dV

UL0 = UV0 = 0.5
ZF0 = 0.5
L0 = 1.5
V0 = 2.0
XD0 = 0.90
XB0 = 0.10

# PIs das malhas de vazao: C(s) = K (s + z)/s  ->  kp = K , ki = K*z
POLO_DESEJADO = 10.87
Z_L = 2.0
K_L = POLO_DESEJADO / 12.0
Z_V = 1.25
K_V = POLO_DESEJADO / 10.0


def simular(degrau_dL, degrau_dV, malha_fechada):
    coluna = ColunaDestilacao(abertura_inicial_refluxo=UL0,
                              abertura_inicial_vapor=UV0,
                              composicao_alimentacao_inicial=ZF0)
    pi_L = PIDController(kp=K_L, ki=K_L * Z_L, kd=0.0, out_min=-0.2, out_max=0.2)
    pi_V = PIDController(kp=K_V, ki=K_V * Z_V, kd=0.0, out_min=-0.2, out_max=0.2)

    n = int(TEMPO_TOTAL_MIN / PASSO_SIMULACAO_MIN)
    tempos = np.zeros(n)
    L = np.zeros(n); V = np.zeros(n); D = np.zeros(n); B = np.zeros(n)
    uL_reg = np.zeros(n); uV_reg = np.zeros(n)
    xD = np.zeros(n); xB = np.zeros(n)
    regiao_ok = np.zeros(n, dtype=bool)

    for i in range(n):
        t = i * PASSO_SIMULACAO_MIN

        dL = 0.0
        dV = 0.0
        if t >= TEMPO_DEGRAU_MIN:
            dL = degrau_dL
            dV = degrau_dV

        if malha_fechada:
            uL = UL0 + pi_L.compute(L0, coluna.get_vazao_refluxo(), PASSO_SIMULACAO_MIN)
            uV = UV0 + pi_V.compute(V0, coluna.get_vazao_vapor(), PASSO_SIMULACAO_MIN)
        else:
            uL = UL0
            uV = UV0

        coluna.executar_passo_simulacao(uL, uV, PASSO_SIMULACAO_MIN,
                                        composicao_alimentacao=ZF0,
                                        perturbacao_pressao_refluxo=dL,
                                        perturbacao_pressao_vapor=dV)

        tempos[i] = t
        L[i] = coluna.get_vazao_refluxo()
        V[i] = coluna.get_vazao_vapor()
        D[i] = coluna.get_vazao_destilado()
        B[i] = coluna.get_vazao_fundo()
        uL_reg[i] = coluna.get_abertura_refluxo()
        uV_reg[i] = coluna.get_abertura_vapor()
        xD[i] = coluna.get_composicao_destilado()
        xB[i] = coluna.get_composicao_fundo()
        regiao_ok[i] = coluna.verificar_regiao_operacao()

    return tempos, L, V, D, B, uL_reg, uV_reg, xD, xB, regiao_ok


def tempo_de_retorno(tempos, desvio, limite):
    """Tempo apos o degrau a partir do qual |desvio| fica abaixo do limite."""
    acima = np.where(np.abs(desvio) > limite)[0]
    if len(acima) == 0:
        return 0.0
    return tempos[acima[-1]] - TEMPO_DEGRAU_MIN


# -----------------------------------------------------------------------------
# Simulacoes: 4 ensaios
# -----------------------------------------------------------------------------
print("Simulando degrau em dL e em dV, com e sem realimentacao de vazao...")
dL_mf = simular(AMPLITUDE_DEGRAU_D, 0.0, True)
dL_ma = simular(AMPLITUDE_DEGRAU_D, 0.0, False)
dV_mf = simular(0.0, AMPLITUDE_DEGRAU_D, True)
dV_ma = simular(0.0, AMPLITUDE_DEGRAU_D, False)

# -----------------------------------------------------------------------------
# Resultados
# -----------------------------------------------------------------------------
t = dL_mf[0]


def imprimir(nome, vazao, y0, mf, ma):
    desvio_mf = mf[vazao] - y0
    desvio_ma = ma[vazao] - y0
    limite = 0.05 * abs(desvio_ma[-1])
    print(f"\n--- {nome} ---")
    print(f"  Sem realimentacao: pico = {np.max(np.abs(desvio_ma)):.4f} | erro final = {desvio_ma[-1]:+.4f} kmol/min")
    print(f"  Com PI de vazao  : pico = {np.max(np.abs(desvio_mf)):.4f} | erro final = {desvio_mf[-1]:+.2e} kmol/min")
    print(f"  Tempo para o desvio ficar abaixo de 5% do erro sem realimentacao: "
          f"{tempo_de_retorno(t, desvio_mf, limite):.3f} min")
    print(f"  Maior desvio de xD: sem = {np.max(np.abs(ma[7] - XD0)):.4f} | com = {np.max(np.abs(mf[7] - XD0)):.4f}")
    print(f"  Maior desvio de xB: sem = {np.max(np.abs(ma[8] - XB0)):.4f} | com = {np.max(np.abs(mf[8] - XB0)):.4f}")
    print(f"  Regiao (8) respeitada: sem = {ma[9].all()} | com = {mf[9].all()}")


# indices do retorno de simular(): 1=L 2=V 3=D 4=B 5=uL 6=uV 7=xD 8=xB 9=regiao
imprimir(f"Degrau dL = {AMPLITUDE_DEGRAU_D}", 1, L0, dL_mf, dL_ma)
imprimir(f"Degrau dV = {AMPLITUDE_DEGRAU_D}", 2, V0, dV_mf, dV_ma)

# -----------------------------------------------------------------------------
# Graficos
# -----------------------------------------------------------------------------
plt.style.use('default')

# 1. Vazoes e sinais de controle
fig1, axs1 = plt.subplots(2, 2, sharex=True, figsize=(11, 7))
fig1.suptitle('Rejeicao de perturbacoes de pressao nas malhas de vazao', fontsize=14, fontweight='bold')

axs1[0, 0].plot(t, dL_ma[1], color='firebrick', lw=2, label='sem realimentacao')
axs1[0, 0].plot(t, dL_mf[1], color='dodgerblue', lw=2, label='com PI de vazao')
axs1[0, 0].axhline(L0, color='gray', ls=':')
axs1[0, 0].set_title(f'Degrau dL = {AMPLITUDE_DEGRAU_D}'); axs1[0, 0].set_ylabel('L [kmol/min]')

axs1[1, 0].plot(t, dL_ma[5], color='firebrick', lw=2, label='sem realimentacao')
axs1[1, 0].plot(t, dL_mf[5], color='dodgerblue', lw=2, label='com PI de vazao')
axs1[1, 0].set_ylabel('uL [-]'); axs1[1, 0].set_xlabel('Tempo [min]')

axs1[0, 1].plot(t, dV_ma[2], color='firebrick', lw=2, label='sem realimentacao')
axs1[0, 1].plot(t, dV_mf[2], color='dodgerblue', lw=2, label='com PI de vazao')
axs1[0, 1].axhline(V0, color='gray', ls=':')
axs1[0, 1].set_title(f'Degrau dV = {AMPLITUDE_DEGRAU_D}'); axs1[0, 1].set_ylabel('V [kmol/min]')

axs1[1, 1].plot(t, dV_ma[6], color='firebrick', lw=2, label='sem realimentacao')
axs1[1, 1].plot(t, dV_mf[6], color='dodgerblue', lw=2, label='com PI de vazao')
axs1[1, 1].set_ylabel('uV [-]'); axs1[1, 1].set_xlabel('Tempo [min]')

for ax in axs1.flat:
    ax.set_xlim(0, 6); ax.legend(loc='best'); ax.grid(True, ls='--')
plt.tight_layout()

# 2. Efeito nas composicoes
fig2, axs2 = plt.subplots(2, 2, sharex=True, figsize=(11, 7))
fig2.suptitle('Efeito da perturbacao nas composicoes', fontsize=14, fontweight='bold')

axs2[0, 0].plot(t, dL_ma[7], color='firebrick', lw=2, label='sem realimentacao')
axs2[0, 0].plot(t, dL_mf[7], color='dodgerblue', lw=2, label='com PI de vazao')
axs2[0, 0].set_title(f'Degrau dL = {AMPLITUDE_DEGRAU_D}'); axs2[0, 0].set_ylabel('xD [-]')
axs2[1, 0].plot(t, dL_ma[8], color='firebrick', lw=2, label='sem realimentacao')
axs2[1, 0].plot(t, dL_mf[8], color='dodgerblue', lw=2, label='com PI de vazao')
axs2[1, 0].set_ylabel('xB [-]'); axs2[1, 0].set_xlabel('Tempo [min]')

axs2[0, 1].plot(t, dV_ma[7], color='firebrick', lw=2, label='sem realimentacao')
axs2[0, 1].plot(t, dV_mf[7], color='dodgerblue', lw=2, label='com PI de vazao')
axs2[0, 1].set_title(f'Degrau dV = {AMPLITUDE_DEGRAU_D}'); axs2[0, 1].set_ylabel('xD [-]')
axs2[1, 1].plot(t, dV_ma[8], color='firebrick', lw=2, label='sem realimentacao')
axs2[1, 1].plot(t, dV_mf[8], color='dodgerblue', lw=2, label='com PI de vazao')
axs2[1, 1].set_ylabel('xB [-]'); axs2[1, 1].set_xlabel('Tempo [min]')

for ax in axs2.flat:
    ax.legend(loc='best'); ax.grid(True, ls='--')
plt.tight_layout()

plt.ioff()
plt.show()