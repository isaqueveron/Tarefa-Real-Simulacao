import numpy as np
import matplotlib.pyplot as plt

from modelo_torre_destilacao import ColunaDestilacao
from controladores import PIDController, CompensadorFeedforward

# =============================================================================
# CASCATA (item 5): xD -> referencia de L  e  xB -> referencia de V
# Malhas internas: PI de vazao de L e PI de V (item 4). Sem perturbacoes.
# Tempo em MINUTOS.
# =============================================================================
PASSO_SIMULACAO_MIN = 0.005
TEMPO_TOTAL_MIN = 40.0
TEMPO_DEGRAU_MIN = 0.0

UL0 = UV0 = 0.5
ZF0 = 0.5
L0 = 1.5
V0 = 2.0
XD_REF_NOMINAL = 0.90
XB_REF_NOMINAL = 0.10

# -----------------------------------------------------------------------------
# QUAL MALHA TESTAR:  'XD'    -> so a malha de xD (xB livre)      : xD 0.95 e 0.85
#                     'XB'    -> so a malha de xB (xD livre)      : xB 0.05 e 0.15
#                     'AMBAS' -> as duas malhas fechadas juntas   : os 4 testes basicos
# -----------------------------------------------------------------------------
MALHAS_ATIVAS = 'AMBAS'

# Malha externa de xD: PI cuja saida e o DESVIO da referencia de L (L0 + saida)
KP_XD = 6.0
KI_XD = 3.0
LIMITE_DESVIO_LR = 0.3                 # 1.2 <= Lr <= 1.8

# Malha externa de xB: PI cuja saida e o DESVIO da referencia de V (V0 + saida)
# >>> PREENCHER com os ganhos do projeto pelo lugar das raizes <<<
# ATENCAO: o ganho estatico de V para xB e NEGATIVO (aumentar V diminui xB),
# entao os ganhos do PI de xB devem sair NEGATIVOS (acao reversa).
KP_XB = -7.0
KI_XB = -3.5
LIMITE_DESVIO_VR = 0.3                 # 1.7 <= Vr <= 2.3

# Malhas internas de vazao (item 4): C(s) = K (s + z)/s -> kp = K , ki = K*z
POLO_DESEJADO = 10.87
Z_L = 2.0
K_L = POLO_DESEJADO / 12.0
Z_V = 1.25
K_V = POLO_DESEJADO / 10.0

# Ensaios: lista de (xD_ref_final, xB_ref_final), cada um a partir do equilibrio nominal
if MALHAS_ATIVAS == 'XD':
    ENSAIOS = [(0.95, 0.10), (0.85, 0.10)]
elif MALHAS_ATIVAS == 'XB':
    ENSAIOS = [(0.90, 0.05), (0.90, 0.15)]
else:
    ENSAIOS = [(0.95, 0.10), (0.85, 0.10), (0.90, 0.05), (0.90, 0.15)]

MALHA_XD_ATIVA = MALHAS_ATIVAS in ('XD', 'AMBAS')
MALHA_XB_ATIVA = MALHAS_ATIVAS in ('XB', 'AMBAS')

if MALHA_XB_ATIVA and KP_XB == 0.0 and KI_XB == 0.0:
    print("AVISO: ganhos de xB nulos (KP_XB = KI_XB = 0) -> a malha de xB nao atua.")
if MALHA_XB_ATIVA and (KP_XB > 0.0 or KI_XB > 0.0):
    print("AVISO: ganho positivo na malha de xB (V -> xB tem ganho negativo): malha instavel.")


def simular(xD_final, xB_final):
    coluna = ColunaDestilacao(abertura_inicial_refluxo=UL0,
                              abertura_inicial_vapor=UV0,
                              composicao_alimentacao_inicial=ZF0)
    pi_xD = PIDController(kp=KP_XD, ki=KI_XD, kd=0.0,
                          out_min=-LIMITE_DESVIO_LR, out_max=LIMITE_DESVIO_LR)
    pi_xB = PIDController(kp=KP_XB, ki=KI_XB, kd=0.0,
                          out_min=-LIMITE_DESVIO_VR, out_max=LIMITE_DESVIO_VR)
    pi_L = PIDController(kp=K_L, ki=K_L * Z_L, kd=0.0, out_min=-0.2, out_max=0.2)
    pi_V = PIDController(kp=K_V, ki=K_V * Z_V, kd=0.0, out_min=-0.2, out_max=0.2)
    
    ff_L = CompensadorFeedforward(ganho=0.8163, tau_zero=0.0, tau_polo=1.8367, passo_simulacao=PASSO_SIMULACAO_MIN)
    ff_V = CompensadorFeedforward(ganho=0.7750, tau_zero=0.3226, tau_polo=2.5000, passo_simulacao=PASSO_SIMULACAO_MIN)

    n = int(TEMPO_TOTAL_MIN / PASSO_SIMULACAO_MIN)
    tempos = np.zeros(n)
    xD = np.zeros(n); xB = np.zeros(n); xD_ref = np.zeros(n); xB_ref = np.zeros(n)
    L = np.zeros(n); V = np.zeros(n); D = np.zeros(n); B = np.zeros(n)
    L_ref = np.zeros(n); V_ref = np.zeros(n)
    uL_reg = np.zeros(n); uV_reg = np.zeros(n)
    regiao_ok = np.zeros(n, dtype=bool)

    for i in range(n):
        t = i * PASSO_SIMULACAO_MIN

        xD_referencia = XD_REF_NOMINAL
        xB_referencia = XB_REF_NOMINAL
        if t >= TEMPO_DEGRAU_MIN:
            xD_referencia = xD_final
            xB_referencia = xB_final

        # Malhas externas: composicao -> referencia de vazao
        saida_pi_xD = 0.0
        saida_pi_xB = 0.0
        
        if MALHA_XD_ATIVA:
            saida_pi_xD = pi_xD.compute(xD_referencia, coluna.get_composicao_destilado(), PASSO_SIMULACAO_MIN)
        if MALHA_XB_ATIVA:
            saida_pi_xB = pi_xB.compute(xB_referencia, coluna.get_composicao_fundo(), PASSO_SIMULACAO_MIN)

        # --- AÇÕES ANTECIPATIVAS DINÂMICAS ---
        # A ação em L usa a saída do PI de xB (V), e vice-versa
        acao_ff_L = ff_L.compute(saida_pi_xB, active=MALHA_XB_ATIVA)
        acao_ff_V = ff_V.compute(saida_pi_xD, active=MALHA_XD_ATIVA)

        Lr = L0 + saida_pi_xD + acao_ff_L
        Vr = V0 + saida_pi_xB + acao_ff_V

        # Malhas internas de vazao
        uL = UL0 + pi_L.compute(Lr, coluna.get_vazao_refluxo(), PASSO_SIMULACAO_MIN)
        uV = UV0 + pi_V.compute(Vr, coluna.get_vazao_vapor(), PASSO_SIMULACAO_MIN)

        coluna.executar_passo_simulacao(uL, uV, PASSO_SIMULACAO_MIN, composicao_alimentacao=ZF0)

        tempos[i] = t
        xD[i] = coluna.get_composicao_destilado()
        xB[i] = coluna.get_composicao_fundo()
        xD_ref[i] = xD_referencia
        xB_ref[i] = xB_referencia
        L[i] = coluna.get_vazao_refluxo()
        V[i] = coluna.get_vazao_vapor()
        D[i] = coluna.get_vazao_destilado()
        B[i] = coluna.get_vazao_fundo()
        L_ref[i] = Lr
        V_ref[i] = Vr
        uL_reg[i] = coluna.get_abertura_refluxo()
        uV_reg[i] = coluna.get_abertura_vapor()
        regiao_ok[i] = coluna.verificar_regiao_operacao()

    return (tempos, xD, xB, xD_ref, xB_ref, L, V, D, B, L_ref, V_ref,
            uL_reg, uV_reg, regiao_ok)


def tempo_acomodacao_5(tempos, y, ref_inicial, ref_final):
    """Ts5%: faixa de +-5% da variacao de referencia em torno da referencia final."""
    variacao = abs(ref_final - ref_inicial)
    fora_da_faixa = np.where(np.abs(y - ref_final) > 0.05 * variacao)[0]
    if len(fora_da_faixa) == 0:
        return 0.0
    return tempos[fora_da_faixa[-1]] - TEMPO_DEGRAU_MIN


def sobresinal_percentual(y, ref_inicial, ref_final):
    sentido = np.sign(ref_final - ref_inicial)
    variacao = abs(ref_final - ref_inicial)
    excesso = np.max((y - ref_final) * sentido)
    return max(0.0, excesso) / variacao * 100.0


def imprimir_composicao(nome, tempos, y, ref_inicial, ref_final, controlada):
    estado = "controlada" if controlada else "nao controlada"
    if abs(ref_final - ref_inicial) < 1e-9:
        # referencia constante: maior desvio (acoplamento)
        print(f"  {nome} ({estado}, ref. constante {ref_final:.2f}): "
              f"maior desvio = {np.max(np.abs(y - ref_final)):.4f} | final = {y[-1]:.4f}")
    else:
        print(f"  {nome} ({estado}, {ref_inicial:.2f} -> {ref_final:.2f}): "
              f"Ts5% = {tempo_acomodacao_5(tempos, y, ref_inicial, ref_final):.3f} min | "
              f"sobresinal = {sobresinal_percentual(y, ref_inicial, ref_final):.2f} % | "
              f"erro final = {y[-1] - ref_final:+.2e}")


# -----------------------------------------------------------------------------
# Ensaios
# -----------------------------------------------------------------------------
print(f"Cascata, malhas ativas: {MALHAS_ATIVAS}")
print(f"  PI de xD: Kp = {KP_XD}, Ki = {KI_XD}")
print(f"  PI de xB: Kp = {KP_XB}, Ki = {KI_XB}")

resultados = []
for xD_final, xB_final in ENSAIOS:
    r = simular(xD_final, xB_final)
    resultados.append(r)
    (tempos, xD, xB, xD_ref, xB_ref, L, V, D, B, L_ref, V_ref,
     uL_reg, uV_reg, regiao_ok) = r

    print(f"\n--- xD,r: {XD_REF_NOMINAL:.2f} -> {xD_final:.2f} | xB,r: {XB_REF_NOMINAL:.2f} -> {xB_final:.2f} ---")
    imprimir_composicao('xD', tempos, xD, XD_REF_NOMINAL, xD_final, MALHA_XD_ATIVA)
    imprimir_composicao('xB', tempos, xB, XB_REF_NOMINAL, xB_final, MALHA_XB_ATIVA)
    for nome, y in [('uL', uL_reg), ('uV', uV_reg), ('L', L), ('V', V), ('D', D), ('B', B)]:
        print(f"  {nome:>2}: min = {y.min():.4f} | max = {y.max():.4f} | final = {y[-1]:.4f}")
    print(f"  Regiao (8) respeitada o tempo todo: {regiao_ok.all()}")

# -----------------------------------------------------------------------------
# Graficos
# -----------------------------------------------------------------------------
plt.style.use('default')
n_ensaios = len(ENSAIOS)
fig, axs = plt.subplots(5, n_ensaios, sharex=True, figsize=(5.5 * n_ensaios, 12), squeeze=False)
fig.suptitle(f'Cascata de composicao (malhas ativas: {MALHAS_ATIVAS})', fontsize=14, fontweight='bold')

for c, ((xD_final, xB_final), r) in enumerate(zip(ENSAIOS, resultados)):
    (tempos, xD, xB, xD_ref, xB_ref, L, V, D, B, L_ref, V_ref,
     uL_reg, uV_reg, regiao_ok) = r

    axs[0, c].plot(tempos, xD, color='blue', lw=2, label='xD')
    axs[0, c].plot(tempos, xD_ref, color='orange', lw=2, ls='--', label='xD ref')
    axs[0, c].set_title(f'xD,r -> {xD_final:.2f} | xB,r -> {xB_final:.2f}')
    axs[0, c].set_ylabel('xD [-]')

    axs[1, c].plot(tempos, xB, color='red', lw=2, label='xB')
    axs[1, c].plot(tempos, xB_ref, color='orange', lw=2, ls='--', label='xB ref')
    axs[1, c].set_ylabel('xB [-]')

    axs[2, c].plot(tempos, L, color='dodgerblue', lw=2, label='L')
    axs[2, c].plot(tempos, L_ref, color='orange', lw=2, ls='--', label='Lr')
    axs[2, c].axhline(1.2, color='gray', ls=':'); axs[2, c].axhline(1.8, color='gray', ls=':')
    axs[2, c].set_ylabel('L [kmol/min]')

    axs[3, c].plot(tempos, V, color='firebrick', lw=2, label='V')
    axs[3, c].plot(tempos, V_ref, color='orange', lw=2, ls='--', label='Vr')
    axs[3, c].axhline(1.7, color='gray', ls=':'); axs[3, c].axhline(2.3, color='gray', ls=':')
    axs[3, c].set_ylabel('V [kmol/min]')

    axs[4, c].plot(tempos, uL_reg, color='dodgerblue', lw=2, label='uL')
    axs[4, c].plot(tempos, uV_reg, color='firebrick', lw=2, label='uV')
    axs[4, c].axhline(0.3, color='gray', ls=':'); axs[4, c].axhline(0.7, color='gray', ls=':')
    axs[4, c].set_ylabel('u [-]'); axs[4, c].set_xlabel('Tempo [min]')

for ax in axs.flat:
    ax.legend(loc='best'); ax.grid(True, ls='--')
plt.tight_layout()
fig.savefig(f"cascata_{MALHAS_ATIVAS}_ff.pdf", format='pdf', bbox_inches='tight')

plt.ioff()
plt.show()