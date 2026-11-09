import numpy as np
import matplotlib.pyplot as plt

from modelo_torre_destilacao import ColunaDestilacao

# =============================================================================
# ENSAIO EM MALHA ABERTA (item 2): degraus separados em uL e uV
# Tempo em minutos. Cada ensaio parte do equilibrio nominal (zF=0.5, dL=dV=0).
# =============================================================================
PASSO = 0.005
T_TOTAL = 60.0
T_DEGRAU = 2.0
UL0 = UV0 = 0.5
DEGRAUS_PEQUENOS = {
    'uL': [-(0.5 - 0.450), 0.545 - 0.5],   # -0.050, +0.045
    'uV': [-(0.5 - 0.465), 0.535 - 0.5],   # -0.035, +0.035
}      # "pequenos degraus" para analise local
# uL (a outra fixa em 0.5): 0.450 <= uL <= 0.545
# uV (a outra fixa em 0.5): 0.465 <= uV <= 0.535

DEGRAUS_PEQUENOS = {
    'uL': [-0.02, 0.02],
    'uV': [-0.02, 0.02],
}

U_MIN, U_MAX = 0.3, 0.7 # saturacao das valvulas


def simular(delta_uL, delta_uV):
    col = ColunaDestilacao(abertura_inicial_refluxo=UL0, abertura_inicial_vapor=UV0)
    n = int(T_TOTAL / PASSO)
    t = np.zeros(n)
    y = {k: np.zeros(n) for k in ['uL', 'uV', 'L', 'V', 'D', 'B', 'xD', 'xB']}
    ok = np.zeros(n, dtype=bool)
    for i in range(n):
        ti = i * PASSO
        uL = UL0 + (delta_uL if ti >= T_DEGRAU else 0.0)
        uV = UV0 + (delta_uV if ti >= T_DEGRAU else 0.0)
        col.executar_passo_simulacao(uL, uV, PASSO)
        t[i] = ti
        y['uL'][i], y['uV'][i] = col.get_abertura_refluxo(), col.get_abertura_vapor()
        y['L'][i], y['V'][i] = col.get_vazao_refluxo(), col.get_vazao_vapor()
        y['D'][i], y['B'][i] = col.get_vazao_destilado(), col.get_vazao_fundo()
        y['xD'][i], y['xB'][i] = col.get_composicao_destilado(), col.get_composicao_fundo()
        ok[i] = col.verificar_regiao_operacao()
    return t, y, ok


def tempo_resposta(t, sinal, fracao):
    """Tempo (apos o degrau) em que a saida atinge 'fracao' da variacao total."""
    s0, sf = sinal[t < T_DEGRAU][-1], sinal[-1]
    dv = sf - s0
    if abs(dv) < 1e-9:
        return np.nan
    alvo = s0 + fracao * dv
    idx = np.where((t >= T_DEGRAU) & ((sinal - alvo) * np.sign(dv) >= 0))[0]
    return t[idx[0]] - T_DEGRAU if len(idx) else np.nan


def tempo_acomodacao_5(t, sinal):
    s0, sf = sinal[t < T_DEGRAU][-1], sinal[-1]
    dv = abs(sf - s0)
    if dv < 1e-9:
        return np.nan
    fora = np.where(np.abs(sinal - sf) > 0.05 * dv)[0]
    return t[fora[-1]] - T_DEGRAU if len(fora) else 0.0


def relatorio(nome, t, y, ok):
    print(f"\n--- {nome} ---")
    print(f"  Regiao (8) respeitada o tempo todo: {ok.all()}")
    for k in ['uL', 'uV', 'L', 'V', 'D', 'B', 'xD', 'xB']:
        print(f"  {k:>2}: min={y[k].min():.4f} max={y[k].max():.4f} final={y[k][-1]:.4f}")
    print("  Tempos apos o degrau [min]:      t63%    ts5%   ganho_estatico (dSaida/dEntrada)")
    return


# -----------------------------------------------------------------------------
# 1) Degraus pequenos separados: quem afeta quem e escalas de tempo
# -----------------------------------------------------------------------------
resultados = {}
for entrada in ['uL', 'uV']:
    for d in DEGRAUS_PEQUENOS[entrada]:
        dL, dV = (d, 0.0) if entrada == 'uL' else (0.0, d)
        t, y, ok = simular(dL, dV)
        resultados[(entrada, d)] = (t, y, ok)
        relatorio(f"Degrau {d:+.3f} em {entrada}", t, y, ok)
        for k in ['L', 'V', 'xD', 'xB', 'D', 'B']:
            var = y[k][-1] - y[k][t < T_DEGRAU][-1]
            afeta = abs(var) > 1e-4
            t63 = tempo_resposta(t, y[k], 0.632)
            ts5 = tempo_acomodacao_5(t, y[k])
            ganho = var / d
            print(f"     {k:>2} {'afetada ' if afeta else 'NAO afetada'}   "
                  f"{t63:7.3f} {ts5:7.3f}   {ganho:+9.4f}")

# -----------------------------------------------------------------------------
# 2) Limites admissiveis de uL e uV (cada um variado separadamente)
#    Teste de varredura em regime permanente + dinamica completa
# -----------------------------------------------------------------------------
def varrer_limites(entrada):
    valores = np.round(np.arange(U_MIN, U_MAX + 1e-9, 0.005), 4)
    admissiveis = []
    for u in valores:
        dL, dV = (u - UL0, 0.0) if entrada == 'uL' else (0.0, u - UV0)
        try:
            ColunaDestilacao().calcular_ponto_equilibrio(UL0 + dL, UV0 + dV, 0.5)
        except ValueError:
            continue
        t, y, ok = simular(dL, dV)
        if ok.all():
            admissiveis.append(u)
    return (min(admissiveis), max(admissiveis)) if admissiveis else (np.nan, np.nan)


print("\n=== Faixa de cada entrada que mantem a operacao dentro de (8) ===")
faixas = {}
for entrada in ['uL', 'uV']:
    faixas[entrada] = varrer_limites(entrada)
    print(f"  {entrada} (a outra fixa em 0.5): {faixas[entrada][0]:.3f} <= {entrada} <= {faixas[entrada][1]:.3f}")
print("  Referencia analitica (regime permanente):")
print(f"    uL: sqrt(1.2/6)={np.sqrt(1.2/6):.4f} ate sqrt(1.8/6)={np.sqrt(1.8/6):.4f}")
print(f"    uV: sqrt(1.7/8)={np.sqrt(1.7/8):.4f} ate sqrt(2.3/8)={np.sqrt(2.3/8):.4f}")

# -----------------------------------------------------------------------------
# 3) Saturacao fisica 0.3 e 0.7 (o que acontece nos extremos das valvulas)
# -----------------------------------------------------------------------------
print("\n=== Degraus ate os limites de saturacao das valvulas (0.3 e 0.7) ===")
for entrada in ['uL', 'uV']:
    for alvo in [U_MIN, U_MAX]:
        dL, dV = (alvo - UL0, 0.0) if entrada == 'uL' else (0.0, alvo - UV0)
        try:
            t, y, ok = simular(dL, dV)
            print(f"  {entrada}={alvo}: L={y['L'][-1]:.3f} V={y['V'][-1]:.3f} D={y['D'][-1]:.3f} "
                  f"B={y['B'][-1]:.3f} xD={y['xD'][-1]:.3f} xB={y['xB'][-1]:.3f} | regiao (8) ok: {ok.all()}")
        except Exception as e:
            print(f"  {entrada}={alvo}: falhou ({e})")

# -----------------------------------------------------------------------------
# 4) Graficos
# -----------------------------------------------------------------------------
plt.style.use('default')
def cor_degrau(d):
    return 'firebrick' if d < 0 else 'dodgerblue'
for entrada in ['uL', 'uV']:
    fig, axs = plt.subplots(3, 2, sharex=True, figsize=(11, 8))
    fig.suptitle(f'Malha aberta: degrau em {entrada}', fontsize=14, fontweight='bold')
    graficos = [('L', 'L [kmol/min]', (1.2, 1.8)), ('V', 'V [kmol/min]', (1.7, 2.3)),
                ('D', 'D [kmol/min]', (0.2, 0.8)), ('B', 'B [kmol/min]', (0.0, None)),
                ('xD', 'xD [-]', None), ('xB', 'xB [-]', None)]
    for ax, (k, rot, lim) in zip(axs.flat, graficos):
        for d in DEGRAUS_PEQUENOS[entrada]:   # antes: DEGRAUS_PEQUENOS
            t, y, ok = resultados[(entrada, d)]
            ts5 = tempo_acomodacao_5(t, y[k])
            if np.isnan(ts5):
                rotulo = f'{d:+.3f} (sem variacao)'
            else:
                rotulo = f'{d:+.3f} (ts5% = {ts5:.2f} min)'
                ax.axvline(T_DEGRAU + ts5, color=cor_degrau(d), ls='--', lw=1)
            ax.plot(t, y[k], color=cor_degrau(d), lw=2, label=rotulo)
        if lim is not None:
            ax.axhline(lim[0], color='gray', ls=':')
            if lim[1] is not None: ax.axhline(lim[1], color='gray', ls=':')
        ax.set_ylabel(rot); ax.grid(True, ls='--'); ax.legend(loc='best')
    axs[2, 0].set_xlabel('Tempo [min]'); axs[2, 1].set_xlabel('Tempo [min]')
    plt.tight_layout()
    fig.savefig(f"malha_aberta_degrau_{entrada}.pdf", format='pdf', bbox_inches='tight')

plt.show()