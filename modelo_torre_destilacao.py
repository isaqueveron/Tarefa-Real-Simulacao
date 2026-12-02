import numpy as np


class ColunaDestilacao:
    """
    Modelo NAO linear reduzido da coluna de destilacao (DAS5120), mesma
    estrutura da classe TurbinaVirtual: parametros privados, getters,
    funcoes de derivada e integracao por Runge-Kutta de 4a ordem.

    Inclui opcionalmente os estados continuos dos controladores por
    Modelo Interno (C_D, C_B) e dos pre-filtros de referencia (F_D, F_B),
    integrados diretamente pelo mesmo RK4 da planta.

    Estados planta : xD, xB, L, V
    Entradas       : uL, uV (valvulas), zF, dL, dV (perturbacoes)
    Tempo em minutos, vazoes em kmol/min.
    """

    def __init__(self,
                 vazao_alimentacao = 1.0,            # F  [kmol/min]
                 vazao_alimentacao_nominal = 1.0,    # F* [kmol/min]
                 refluxo_nominal = 1.5,              # L* [kmol/min]
                 holdup_destilado = 5.0,             # MD [kmol]
                 holdup_fundo = 5.0,                 # MB [kmol]
                 beta = 4.0,
                 alfa_base = 81.0,
                 tau_refluxo = 0.5,                  # tauL [min]
                 tau_vapor = 0.8,                    # tauV [min]
                 ganho_valvula_refluxo = 6.0,        # kL [kmol/min]
                 ganho_valvula_vapor = 8.0,          # kV [kmol/min]
                 abertura_minima = 0.3,
                 abertura_maxima = 0.7,
                 abertura_inicial_refluxo = 0.5,
                 abertura_inicial_vapor = 0.5,
                 composicao_alimentacao_inicial = 0.5,
                 partir_do_equilibrio = True,
                 composicao_destilado_inicial = None,
                 composicao_fundo_inicial = None,
                 refluxo_inicial = None,
                 vapor_inicial = None):
        """
        Inicializa o modelo da coluna.
        Se partir_do_equilibrio=True, os estados iniciais sao o ponto de
        equilibrio fisicamente admissivel para (uL0, uV0, zF0, dL=dV=0).
        """

        self._vazao_alimentacao = vazao_alimentacao
        self._vazao_alimentacao_nominal = vazao_alimentacao_nominal
        self._refluxo_nominal = refluxo_nominal
        self._holdup_destilado = holdup_destilado
        self._holdup_fundo = holdup_fundo
        self._beta = beta
        self._alfa_base = alfa_base

        self._tau_refluxo = tau_refluxo
        self._tau_vapor = tau_vapor
        self._ganho_valvula_refluxo = ganho_valvula_refluxo
        self._ganho_valvula_vapor = ganho_valvula_vapor

        self._abertura_minima = abertura_minima
        self._abertura_maxima = abertura_maxima

        # Estados da planta
        if partir_do_equilibrio:
            eq = self.calcular_ponto_equilibrio(abertura_inicial_refluxo,
                                                abertura_inicial_vapor,
                                                composicao_alimentacao_inicial)
            self._composicao_destilado = eq['xD']
            self._composicao_fundo = eq['xB']
            self._vazao_refluxo = eq['L']
            self._vazao_vapor = eq['V']
        else:
            self._composicao_destilado = composicao_destilado_inicial
            self._composicao_fundo = composicao_fundo_inicial
            self._vazao_refluxo = refluxo_inicial
            self._vazao_vapor = vapor_inicial

        # Parametros e estados continuos do Modelo Interno + Pre-filtros
        self._mi_ativo = False
        self._usar_prefiltro = False
        self._mi_w0 = 0.2
        self._mi_kD = 0.0
        self._mi_bD = np.zeros(3)   # [b1, b2, b3] de N_D(s) = s^3 + b1 s^2 + b2 s + b3
        self._mi_kB = 0.0
        self._mi_bB = np.zeros(3)   # [b1, b2, b3] de N_B(s) = s^3 + b1 s^2 + b2 s + b3
        self._mi_lim_L = 0.3
        self._mi_lim_V = 0.3
        self._xD_nominal = 0.90
        self._xB_nominal = 0.10

        self._estados_mi_D = np.zeros(3)
        self._estados_mi_B = np.zeros(3)
        self._estados_pf_D = np.zeros(3)
        self._estados_pf_B = np.zeros(3)

        # Sinais auxiliares (saidas)
        self._abertura_refluxo = abertura_inicial_refluxo
        self._abertura_vapor = abertura_inicial_vapor
        self._vazao_destilado = 0.0
        self._vazao_fundo = 0.0
        self._coeficiente_separacao = 0.0
        self._fluxo_phi = 0.0

        self._derivada_xD = 0.0
        self._derivada_xB = 0.0
        self._erro_balanco_componente = 0.0

        self._atualizar_saidas(composicao_alimentacao_inicial)

    # ------------------------------------------------- configuracao Modelo Interno
    def configurar_modelo_interno(self,
                                  ganho_xD, num_xD,
                                  ganho_xB, num_xB,
                                  w0=0.2,
                                  limite_L=0.3, limite_V=0.3,
                                  usar_prefiltro=True,
                                  xD_nominal=0.90, xB_nominal=0.10):
        """Configura os controladores continuos com modelo interno e pre-filtros."""
        num_xD = np.asarray(num_xD, float) / num_xD[0]
        num_xB = np.asarray(num_xB, float) / num_xB[0]

        self._mi_ativo = True
        self._usar_prefiltro = bool(usar_prefiltro)
        self._mi_w0 = float(w0)
        self._mi_kD = float(ganho_xD)
        self._mi_bD = num_xD[1:4].copy()
        self._mi_kB = float(ganho_xB)
        self._mi_bB = num_xB[1:4].copy()
        self._mi_lim_L = float(limite_L)
        self._mi_lim_V = float(limite_V)
        self._xD_nominal = float(xD_nominal)
        self._xB_nominal = float(xB_nominal)

        self._estados_mi_D = np.zeros(3)
        self._estados_mi_B = np.zeros(3)
        self._estados_pf_D = np.zeros(3)
        self._estados_pf_B = np.zeros(3)

    def _avaliar_bloco_mi(self, ref, medido, ref_nom, k, b, xc, xf, lim):
        """
        Calcula a saida saturada e as derivadas continuas de um canal
        (pre-filtro + controlador com modelo interno) em um instante t.
        """
        b1, b2, b3 = b
        w0 = self._mi_w0

        # Pre-filtro: F(s) = b3 / (s^3 + b1 s^2 + b2 s + b3)
        if self._usar_prefiltro:
            dxf = np.array([
                xf[1],
                xf[2],
                -b3 * xf[0] - b2 * xf[1] - b1 * xf[2] + (ref - ref_nom),
            ])
            ref_filtrada = ref_nom + b3 * xf[0]
        else:
            dxf = np.zeros(3)
            ref_filtrada = ref

        # Controlador MI
        erro = ref_filtrada - medido
        u_unsat = k * (erro + b3 * xc[0] + (b2 - w0**2) * xc[1] + b1 * xc[2])

        if abs(u_unsat) < lim:
            dxc = np.array([
                xc[1],
                xc[2],
                -(w0**2) * xc[1] + erro,
            ])
        else:
            dxc = np.zeros(3)   # anti-windup: congela estados durante saturacao

        u_sat = float(np.clip(u_unsat, -lim, lim))
        return u_sat, dxc, dxf

    def calcular_acao_modelo_interno(self, ref_xD, ref_xB):
        """Retorna (dL, dV) atuais dos controladores continuos com modelo interno."""
        if not self._mi_ativo:
            return 0.0, 0.0
        dL, _, _ = self._avaliar_bloco_mi(
            ref_xD, self._composicao_destilado, self._xD_nominal,
            self._mi_kD, self._mi_bD, self._estados_mi_D, self._estados_pf_D, self._mi_lim_L
        )
        dV, _, _ = self._avaliar_bloco_mi(
            ref_xB, self._composicao_fundo, self._xB_nominal,
            self._mi_kB, self._mi_bB, self._estados_mi_B, self._estados_pf_B, self._mi_lim_V
        )
        return dL, dV

    # ------------------------------------------------------------------ getters
    def get_composicao_destilado(self):     return self._composicao_destilado
    def get_composicao_fundo(self):         return self._composicao_fundo
    def get_vazao_refluxo(self):            return self._vazao_refluxo
    def get_vazao_vapor(self):              return self._vazao_vapor
    def get_vazao_destilado(self):          return self._vazao_destilado
    def get_vazao_fundo(self):              return self._vazao_fundo

    def get_abertura_refluxo(self):         return self._abertura_refluxo
    def get_abertura_vapor(self):           return self._abertura_vapor

    def get_coeficiente_separacao(self):    return self._coeficiente_separacao
    def get_fluxo_phi(self):                return self._fluxo_phi

    def get_derivada_xD(self):              return self._derivada_xD
    def get_derivada_xB(self):              return self._derivada_xB
    def get_erro_balanco_componente(self):  return self._erro_balanco_componente

    def set_parametros_processo(self, holdup_destilado=None, holdup_fundo=None, beta=None):
        """Permite alterar MD, MB e beta no processo (item 8: erro de modelo)."""
        if holdup_destilado is not None: self._holdup_destilado = holdup_destilado
        if holdup_fundo is not None:     self._holdup_fundo = holdup_fundo
        if beta is not None:             self._beta = beta

    # ------------------------------------------------------------ equacoes (1)-(4)
    def calcular_alfa_efetivo(self, vazao_refluxo):
        # Eq. (4): alfa_e(L) = 81 * exp(beta * (L - L*) / F*)
        return self._alfa_base * np.exp(
            self._beta * (vazao_refluxo - self._refluxo_nominal) / self._vazao_alimentacao_nominal)

    def calcular_phi(self, composicao_fundo, vazao_refluxo):
        # Eq. (4): phi(xB, L) = alfa_e*xB / (1 + (alfa_e - 1)*xB)
        alfa = self.calcular_alfa_efetivo(vazao_refluxo)
        return (alfa * composicao_fundo) / (1.0 + (alfa - 1.0) * composicao_fundo)

    def calcular_vazao_destilado(self, vazao_refluxo, vazao_vapor):
        return vazao_vapor - vazao_refluxo                                   # Eq. (1)

    def calcular_vazao_fundo(self, vazao_refluxo, vazao_vapor):
        return self._vazao_alimentacao + vazao_refluxo - vazao_vapor         # Eq. (1)

    # -------------------------------------------------------- derivadas (2),(3),(5),(6)
    def calcular_derivada_composicao_destilado(self, xD, xB, L, V):
        D = self.calcular_vazao_destilado(L, V)
        phi = self.calcular_phi(xB, L)
        return (V * phi - (L + D) * xD) / self._holdup_destilado             # Eq. (2)

    def calcular_derivada_composicao_fundo(self, xD, xB, L, V, composicao_alimentacao):
        B = self.calcular_vazao_fundo(L, V)
        phi = self.calcular_phi(xB, L)
        return (self._vazao_alimentacao * composicao_alimentacao
                + L * xD - V * phi - B * xB) / self._holdup_fundo            # Eq. (3)

    def calcular_derivada_vazao_refluxo(self, L, abertura_refluxo, perturbacao_pressao_refluxo):
        alvo = self._ganho_valvula_refluxo * abertura_refluxo**2 * np.sqrt(max(0.0, 1.0 + perturbacao_pressao_refluxo))
        return (alvo - L) / self._tau_refluxo                                # Eq. (5)

    def calcular_derivada_vazao_vapor(self, V, abertura_vapor, perturbacao_pressao_vapor):
        alvo = self._ganho_valvula_vapor * abertura_vapor**2 * np.sqrt(max(0.0, 1.0 + perturbacao_pressao_vapor))
        return (alvo - V) / self._tau_vapor                                  # Eq. (6)

    def _derivadas(self, estado, uL, uV, zF, dL, dV, ref_xD, ref_xB):
        xD, xB, L, V = estado[:4]
        der_planta = np.array([
            self.calcular_derivada_composicao_destilado(xD, xB, L, V),
            self.calcular_derivada_composicao_fundo(xD, xB, L, V, zF),
            self.calcular_derivada_vazao_refluxo(L, uL, dL),
            self.calcular_derivada_vazao_vapor(V, uV, dV),
        ])

        if not self._mi_ativo:
            return np.concatenate([der_planta, np.zeros(12)])

        xcD, xcB = estado[4:7], estado[7:10]
        xfD, xfB = estado[10:13], estado[13:16]

        _, dxcD, dxfD = self._avaliar_bloco_mi(
            ref_xD, xD, self._xD_nominal, self._mi_kD, self._mi_bD, xcD, xfD, self._mi_lim_L
        )
        _, dxcB, dxfB = self._avaliar_bloco_mi(
            ref_xB, xB, self._xB_nominal, self._mi_kB, self._mi_bB, xcB, xfB, self._mi_lim_V
        )
        return np.concatenate([der_planta, dxcD, dxcB, dxfD, dxfB])

    # ---------------------------------------------------------- ponto de equilibrio
    def calcular_ponto_equilibrio(self, uL, uV, zF, dL=0.0, dV=0.0):
        """
        Regime permanente fisicamente admissivel (0 < xB < xD < 1, D>0, B>0).
        Em regime: xD = phi(xB, L) e F*zF = D*xD + B*xB.
        Reduz-se a uma equacao escalar em xB, resolvida por bissecao.
        """
        L = self._ganho_valvula_refluxo * uL**2 * np.sqrt(1.0 + dL)
        V = self._ganho_valvula_vapor * uV**2 * np.sqrt(1.0 + dV)
        D = V - L
        B = self._vazao_alimentacao + L - V

        def residuo(xB):
            xD = self.calcular_phi(xB, L)
            return D * xD + B * xB - self._vazao_alimentacao * zF

        a, b = 1e-9, 1.0 - 1e-9
        fa, fb = residuo(a), residuo(b)
        if fa * fb > 0:
            raise ValueError("Sem solucao fisicamente admissivel neste ponto de operacao.")
        for _ in range(200):
            m = 0.5 * (a + b)
            fm = residuo(m)
            if fa * fm <= 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        xB = 0.5 * (a + b)
        xD = self.calcular_phi(xB, L)

        if not (0.0 < xB < xD < 1.0) or D <= 0 or B <= 0:
            raise ValueError("Solucao encontrada nao e fisicamente admissivel.")

        return {'L': L, 'V': V, 'D': D, 'B': B, 'xD': xD, 'xB': xB}

    # ------------------------------------------------------------------ saidas
    def _atualizar_saidas(self, composicao_alimentacao):
        xD, xB = self._composicao_destilado, self._composicao_fundo
        L, V = self._vazao_refluxo, self._vazao_vapor

        self._vazao_destilado = self.calcular_vazao_destilado(L, V)
        self._vazao_fundo = self.calcular_vazao_fundo(L, V)
        self._coeficiente_separacao = self.calcular_alfa_efetivo(L)
        self._fluxo_phi = self.calcular_phi(xB, L)

        self._derivada_xD = self.calcular_derivada_composicao_destilado(xD, xB, L, V)
        self._derivada_xB = self.calcular_derivada_composicao_fundo(xD, xB, L, V, composicao_alimentacao)

        # Balanco global do componente volatil:
        # F*zF - D*xD - B*xB - MD*dxD/dt - MB*dxB/dt = 0
        self._erro_balanco_componente = (
            self._vazao_alimentacao * composicao_alimentacao
            - self._vazao_destilado * xD
            - self._vazao_fundo * xB
            - self._holdup_destilado * self._derivada_xD
            - self._holdup_fundo * self._derivada_xB)

    # -------------------------------------------------------------- simulacao
    def executar_passo_simulacao(self, abertura_refluxo, abertura_vapor, passo_tempo_segundos,
                                 composicao_alimentacao = 0.5,
                                 perturbacao_pressao_refluxo = 0.0,
                                 perturbacao_pressao_vapor = 0.0,
                                 ref_xD = None,
                                 ref_xB = None):
        """
        Um passo de RK4 (nome do argumento de tempo mantido da classe original;
        na coluna o tempo e em MINUTOS). Integra simultaneamente a planta e os
        estados continuos do Modelo Interno / Pre-filtros.
        """
        dt = passo_tempo_segundos
        if ref_xD is None:
            ref_xD = self._xD_nominal
        if ref_xB is None:
            ref_xB = self._xB_nominal

        uL = float(np.clip(abertura_refluxo, self._abertura_minima, self._abertura_maxima))
        uV = float(np.clip(abertura_vapor, self._abertura_minima, self._abertura_maxima))
        self._abertura_refluxo = uL
        self._abertura_vapor = uV

        estado = np.concatenate([
            [self._composicao_destilado, self._composicao_fundo,
             self._vazao_refluxo, self._vazao_vapor],
            self._estados_mi_D,
            self._estados_mi_B,
            self._estados_pf_D,
            self._estados_pf_B,
        ])
        args = (uL, uV, composicao_alimentacao, perturbacao_pressao_refluxo,
                perturbacao_pressao_vapor, ref_xD, ref_xB)

        k1 = dt * self._derivadas(estado, *args)
        k2 = dt * self._derivadas(estado + 0.5 * k1, *args)
        k3 = dt * self._derivadas(estado + 0.5 * k2, *args)
        k4 = dt * self._derivadas(estado + k3, *args)

        estado = estado + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

        # Limites fisicos das composicoes e vazoes
        self._composicao_destilado = float(np.clip(estado[0], 0.0, 1.0))
        self._composicao_fundo = float(np.clip(estado[1], 0.0, 1.0))
        self._vazao_refluxo = max(0.0, float(estado[2]))
        self._vazao_vapor = max(0.0, float(estado[3]))

        # Atualiza estados continuos do Modelo Interno e Pre-filtros
        self._estados_mi_D = estado[4:7]
        self._estados_mi_B = estado[7:10]
        self._estados_pf_D = estado[10:13]
        self._estados_pf_B = estado[13:16]

        self._atualizar_saidas(composicao_alimentacao)

    def verificar_regiao_operacao(self):
        """Verifica a regiao (8) do enunciado, incluindo B e 0 < xB < xD < 1."""
        L, V = self._vazao_refluxo, self._vazao_vapor
        D, B = self._vazao_destilado, self._vazao_fundo
        xD, xB = self._composicao_destilado, self._composicao_fundo
        return (1.2 <= L <= 1.8) and (1.7 <= V <= 2.3) and (0.2 <= D <= 0.8) and (B > 0.0) and (0.0 < xB < xD < 1.0)