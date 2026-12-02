import numpy as np
import matplotlib.pyplot as plt

from modelo_torre_destilacao import ColunaDestilacao
from controladores import PIDController, CompensadorFeedforward

CONFIGURACOES = ['INDEPENDENTES', 'FF']

PRESETS = {
    'INDEPENDENTES':        dict(cascata=True, malhas='AMBAS', ff=False, mi=False, prefiltro=False),
    'FF':                   dict(cascata=True, malhas='AMBAS', ff=True,  mi=False, prefiltro=False),
    'CASCATA_MI_FF':        dict(cascata=True, malhas='AMBAS', ff=True,  mi=True,  prefiltro=False),
    'CASCATA_MI_FF_FILTRO': dict(cascata=True, malhas='AMBAS', ff=True,  mi=True,  prefiltro=True),
}

ENSAIOS_ATIVOS = ['REFERENCIA']     # 'REFERENCIA' e/ou 'PERTURBACAO'

ENSAIOS_REF = [(0.95, 0.10), (0.85, 0.10), (0.90, 0.05), (0.90, 0.15)]
TEMPO_REF_MIN = 40.0
TEMPO_DEGRAU_MIN = 0.0

TEMPO_PERT_MIN = 400.0
AMPLITUDE_PERT = 0.01
W_PERT = 0.2                  # frequencia "REAL"
W_MODELO = 0.2                # frequencia embutida no controlador MI
FASES = [0.0, np.pi / 2]
JANELA_AJUSTE_MIN = 95.0

# ------------------------------ PARAMETROS ------------------------------------
PASSO = 0.005
UL0 = UV0 = 0.5
ZF0 = 0.5
L0, V0 = 1.5, 2.0
XD_NOM, XB_NOM = 0.90, 0.10

POLO_DESEJADO = 10.87
Z_L, K_L = 2.0, POLO_DESEJADO / 12.0
Z_V, K_V = 1.25, POLO_DESEJADO / 10.0

KP_XD, KI_XD = 6.0, 3.0
KP_XB, KI_XB = -7.0, -3.5
LIM_LR = LIM_VR = 0.3

K_D, NUM_D = 11.75, np.polymul([1, 0.792], [1, 0.710, 0.269])
K_B, NUM_B = -10.22, np.polymul([1, 1.034], [1, 0.703, 0.238])

COR = {
    'INDEPENDENTES': 'tab:blue',
    'FF': 'tab:green',
    'CASCATA_MI_FF': 'tab:orange',
    'CASCATA_MI_FF_FILTRO': 'tab:red',
}


# ------------------------------- simulacao ------------------------------------
def simular(cfg, xD_final, xB_final, tempo_total, fase=None):
    """fase=None -> zF constante; fase=numero -> zF periodica."""
    cascata, malhas = cfg['cascata'], cfg['malhas']
    xd_on = cascata and malhas in ('XD', 'AMBAS')
    xb_on = cascata and malhas in ('XB', 'AMBAS')

    coluna = ColunaDestilacao(
        abertura_inicial_refluxo=UL0,
        abertura_inicial_vapor=UV0,
        composicao_alimentacao_inicial=ZF0,
    )
    pi_L = PIDController(K_L, K_L * Z_L, 0.0, -0.2, 0.2)
    pi_V = PIDController(K_V, K_V * Z_V, 0.0, -0.2, 0.2)

    if cfg['mi']:
        coluna.configurar_modelo_interno(
            ganho_xD=K_D, num_xD=NUM_D,
            ganho_xB=K_B, num_xB=NUM_B,
            w0=W_MODELO,
            limite_L=LIM_LR, limite_V=LIM_VR,
            usar_prefiltro=cfg['prefiltro'],
            xD_nominal=XD_NOM, xB_nominal=XB_NOM,
        )
    else:
        c_D = PIDController(KP_XD, KI_XD, 0.0, -LIM_LR, LIM_LR)
        c_B = PIDController(KP_XB, KI_XB, 0.0, -LIM_VR, LIM_VR)

    ff_L = CompensadorFeedforward(0.8163, 0.0, 1.8367, PASSO)
    ff_V = CompensadorFeedforward(0.7750, 0.3226, 2.5000, PASSO)

    n = int(tempo_total / PASSO)
    d = {k: np.zeros(n) for k in [
        't', 'xD', 'xB', 'xD_ref', 'xB_ref', 'L', 'V', 'D', 'B', 'Lr', 'Vr', 'uL', 'uV'
    ]}
    regiao = np.zeros(n, dtype=bool)

    for i in range(n):
        t = i * PASSO
        zF = ZF0 if fase is None else ZF0 + AMPLITUDE_PERT * np.sin(W_PERT * t + fase)

        if fase is None and t >= TEMPO_DEGRAU_MIN:
            rD, rB = xD_final, xB_final
        else:
            rD, rB = XD_NOM, XB_NOM

        xD_m, xB_m = coluna.get_composicao_destilado(), coluna.get_composicao_fundo()
        dL = dV = 0.0
        if cfg['mi']:
            dL_mi, dV_mi = coluna.calcular_acao_modelo_interno(rD, rB)
            if xd_on:
                dL = dL_mi
            if xb_on:
                dV = dV_mi
        else:
            if xd_on:
                dL = c_D.compute(rD, xD_m, PASSO)
            if xb_on:
                dV = c_B.compute(rB, xB_m, PASSO)

        # acoes antecipativas: saida do PI/MI de xB -> L ; saida de xD -> V
        aL = ff_L.compute(dV, active=cfg['ff'] and xb_on)
        aV = ff_V.compute(dL, active=cfg['ff'] and xd_on)

        Lr, Vr = L0 + dL + aL, V0 + dV + aV
        uL = UL0 + pi_L.compute(Lr, coluna.get_vazao_refluxo(), PASSO)
        uV = UV0 + pi_V.compute(Vr, coluna.get_vazao_vapor(), PASSO)

        coluna.executar_passo_simulacao(
            uL, uV, PASSO, composicao_alimentacao=zF, ref_xD=rD, ref_xB=rB
        )

        d['t'][i] = t
        d['xD'][i], d['xB'][i] = coluna.get_composicao_destilado(), coluna.get_composicao_fundo()
        d['xD_ref'][i], d['xB_ref'][i] = rD, rB
        d['L'][i], d['V'][i] = coluna.get_vazao_refluxo(), coluna.get_vazao_vapor()
        d['D'][i], d['B'][i] = coluna.get_vazao_destilado(), coluna.get_vazao_fundo()
        d['Lr'][i], d['Vr'][i] = Lr, Vr
        d['uL'][i], d['uV'][i] = coluna.get_abertura_refluxo(), coluna.get_abertura_vapor()
        regiao[i] = coluna.verificar_regiao_operacao()
    d['regiao'] = regiao
    return d


# -------------------------------- metricas ------------------------------------
def ts5(t, y, r0, rf):
    var = abs(rf - r0)
    fora = np.where(np.abs(y - rf) > 0.05 * var)[0]
    return 0.0 if len(fora) == 0 else t[fora[-1]] - TEMPO_DEGRAU_MIN


def sobresinal(y, r0, rf):
    s = np.sign(rf - r0)
    return max(0.0, np.max((y - rf) * s)) / abs(rf - r0) * 100.0


def amp_residual(t, y, w, janela):
    m = t >= (t[-1] - janela)
    A = np.column_stack([np.sin(w * t[m]), np.cos(w * t[m]), np.ones(m.sum())])
    a, b, _ = np.linalg.lstsq(A, y[m], rcond=None)[0]
    return float(np.hypot(a, b))


def rel_comp(nome, d, y, r0, rf):
    if abs(rf - r0) < 1e-9:
        return f"  {nome} (ref. const. {rf:.2f}): maior desvio = {np.max(np.abs(y - rf)):.4f}"
    return (
        f"  {nome} ({r0:.2f}->{rf:.2f}): Ts5% = {ts5(d['t'], y, r0, rf):.3f} min | "
        f"sobresinal = {sobresinal(y, r0, rf):.2f} % | erro final = {y[-1] - rf:+.2e}"
    )


# --------------------------------- execucao -----------------------------------
def checar(cfg, nome):
    if cfg['prefiltro'] and not cfg['mi']:
        print(f"AVISO [{nome}]: prefiltro so e aplicado com mi=True (ignorado).")
    if cfg['ff'] and cfg['mi']:
        print(f"AVISO [{nome}]: FF + modelo interno nao foi avaliado no relatorio.")


res_ref = {}    # res_ref[nome] = lista de dicts (um por ensaio)
res_pert = {}   # res_pert[(nome, fase)] = dict

for nome in CONFIGURACOES:
    cfg = PRESETS[nome]
    checar(cfg, nome)
    print(f"\n================ {nome}: {cfg} ================")

    if 'REFERENCIA' in ENSAIOS_ATIVOS:
        res_ref[nome] = []
        for xDf, xBf in ENSAIOS_REF:
            d = simular(cfg, xDf, xBf, TEMPO_REF_MIN)
            res_ref[nome].append(d)
            print(f"\n--- Referencia: xD {XD_NOM:.2f}->{xDf:.2f} | xB {XB_NOM:.2f}->{xBf:.2f} ---")
            print(rel_comp('xD', d, d['xD'], XD_NOM, xDf))
            print(rel_comp('xB', d, d['xB'], XB_NOM, xBf))
            for k in ['uL', 'uV', 'L', 'V', 'D', 'B']:
                print(f"  {k:>2}: min = {d[k].min():.4f} | max = {d[k].max():.4f} | final = {d[k][-1]:.4f}")
            print(f"  Regiao (8) respeitada: {d['regiao'].all()}")

    if 'PERTURBACAO' in ENSAIOS_ATIVOS:
        for fase in FASES:
            d = simular(cfg, XD_NOM, XB_NOM, TEMPO_PERT_MIN, fase=fase)
            res_pert[(nome, fase)] = d
            print(f"\n--- Perturbacao periodica: phi = {fase:.4f} rad, w = {W_PERT} rad/min ---")
            print(
                f"  Amplitude residual em {W_PERT}: "
                f"xD = {amp_residual(d['t'], d['xD'], W_PERT, JANELA_AJUSTE_MIN):.3e} | "
                f"xB = {amp_residual(d['t'], d['xB'], W_PERT, JANELA_AJUSTE_MIN):.3e}"
            )
            print(
                f"  Desvio maximo: xD = {np.max(np.abs(d['xD'] - XD_NOM)):.3e} | "
                f"xB = {np.max(np.abs(d['xB'] - XB_NOM)):.3e}"
            )

# --------------------------------- graficos -----------------------------------
if res_ref:
    nE = len(ENSAIOS_REF)
    fig, axs = plt.subplots(5, nE, sharex=True, figsize=(5 * nE, 12), squeeze=False)
    fig.suptitle('Ensaios de referencia', fontweight='bold')
    for c, (xDf, xBf) in enumerate(ENSAIOS_REF):
        for nome in res_ref:
            d = res_ref[nome][c]
            cor = COR.get(nome)
            axs[0, c].plot(d['t'], d['xD'], color=cor, label=nome)
            axs[1, c].plot(d['t'], d['xB'], color=cor, label=nome)
            axs[2, c].plot(d['t'], d['L'], color=cor, label=nome)
            axs[3, c].plot(d['t'], d['V'], color=cor, label=nome)
            axs[4, c].plot(d['t'], d['uL'], color=cor, label=f'uL {nome}')
            axs[4, c].plot(d['t'], d['uV'], color=cor, ls='--', label=f'uV {nome}')
        axs[0, c].plot(d['t'], d['xD_ref'], 'k:', label='ref')
        axs[1, c].plot(d['t'], d['xB_ref'], 'k:', label='ref')
        axs[0, c].set_title(f'xD,r->{xDf:.2f} | xB,r->{xBf:.2f}')
        axs[2, c].axhline(1.2, color='gray', ls=':')
        axs[2, c].axhline(1.8, color='gray', ls=':')
        axs[3, c].axhline(1.7, color='gray', ls=':')
        axs[3, c].axhline(2.3, color='gray', ls=':')
        axs[4, c].axhline(0.3, color='gray', ls=':')
        axs[4, c].axhline(0.7, color='gray', ls=':')
        axs[4, c].set_xlabel('Tempo [min]')
    for r, lab in enumerate(['xD', 'xB', 'L', 'V', 'u']):
        axs[r, 0].set_ylabel(lab)
    for ax in axs.flat:
        ax.grid(True, ls='--')
        ax.legend(loc='lower right', fontsize=7)
    plt.tight_layout()
    fig.savefig('teste_referencia.pdf', bbox_inches='tight')

if res_pert:
    fase_plot = FASES[-1]
    per = 2 * np.pi / W_PERT
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle(f'Perturbacao periodica (phi={fase_plot:.2f}, w={W_PERT} rad/min)', fontweight='bold')
    for nome in CONFIGURACOES:
        d = res_pert[(nome, fase_plot)]
        cor = COR.get(nome)
        k = int(per / PASSO)
        nper = len(d['t']) // k
        for j, (y, ref, lab) in enumerate([(d['xD'], XD_NOM, 'xD'), (d['xB'], XB_NOM, 'xB')]):
            axs[0, j].plot(d['t'], y - ref, color=cor, label=nome)
            env = [
                np.max(np.abs((y[p * k:(p + 1) * k] - ref) - np.mean(y[p * k:(p + 1) * k] - ref)))
                for p in range(nper)
            ]
            axs[1, j].semilogy(
                (np.arange(nper) + 0.5) * per,
                np.maximum(env, 1e-16),
                color=cor,
                marker='o',
                ms=3,
                label=nome,
            )
            axs[0, j].set_ylabel(f'{lab} - ref')
            axs[1, j].set_ylabel(f'envelope {lab} (log)')
            axs[1, j].set_xlabel('Tempo [min]')
    for ax in axs.flat:
        ax.grid(True, ls='--')
        ax.legend(loc='lower right')
    plt.tight_layout()
    fig.savefig('teste_perturbacao.pdf', bbox_inches='tight')

plt.show()