import time
import numpy as np
import matplotlib.pyplot as plt
import game

# ==========================================
# ===== METHODES ===========================
# Table mat_q à 16 lignes et 4 colonnes (état s et action a).
# Contient l'estimation du gain futur actualisé obtenu en jouant l'action a dans l'état s.
def init_mat_q(lignes, colonnes):
    return np.zeros((lignes, colonnes), dtype=float)

# Convertir un état (position dans le plateau) en sa ligne dans mat_q
# (x, y) --> x * 4 + y
def state_to_mq(state) :
    return state[0] * 4 + state[1]

# Choisir une action à partir d'une position donnée
def choose_action(state, epsilon, mat_q) :
    if np.random.uniform(0, 1) < epsilon: # explorer (probabilité ε)
        return np.random.randint(4)
    q = mat_q[state_to_mq(state), :]      # exploiter (probabilité 1 − ε)
    best = np.flatnonzero(q == q.max())   # puis les égalités...
    return int(np.random.choice(best))    # ...sont tirées au hasard

# Une étape de la boucle d'apprentissage
def onestep(mat_q, state, epsilon, alpha, gamma, plateau) :
    a = choose_action(state, epsilon, mat_q)
    new_state, r, fin = game.application_action(a, state, plateau)

    s = state_to_mq(state)
    s_ = state_to_mq(new_state)
    cible = r + gamma * (1 - fin) * max(mat_q[s_, :])
    mat_q[s, a] += alpha * (cible - mat_q[s, a])

    return mat_q, new_state, r, fin

# Boucle d'apprentissage
def apprentissage(nb_parties, max_coups, epsilon_fct, alpha, gamma, plateau, epsilon_const=None):

    mat_q = init_mat_q(16, 4)
    historique = []

    # On répète l'apprentissage sur plusieurs parties
    for i in range(nb_parties):

        state = (0, 0)  # Départ
        coups = 0
        fin = False
        if epsilon_const is None:
            epsilon = epsilon_fct / (epsilon_fct + i)
        else: epsilon = epsilon_const

        # On joue jusqu'à la fin ou jusqu'au nombre maximum de coups
        while not fin and coups < max_coups:

            mat_q, state, r, fin = onestep(
                mat_q, state, epsilon, alpha, gamma, plateau
            )

            coups += 1

        # La partie est gagnée uniquement si on a atteint le trésor
        gagne = fin and plateau[state[0], state[1], 0] == game.TypeCase.TRESOR

        # On enregistre le résultat de cette partie
        historique.append((gagne, coups))

    return mat_q, historique

# Test de mat_q en jeu avec affichage
def jouer(mat_q, plateau, max_coups=10):

    state = (0, 0)
    coups = 0
    fin = False

    print("Départ :", state)

    while not fin and coups < max_coups:
        a = choose_action(state, 0, mat_q)
        state, r, fin = game.application_action(a, state, plateau)
        coups += 1

        print(f"Coup {coups} : {game.Action(a).name} → {state} (récompense : {r})")

    # Résultat de la partie
    if fin:
        if plateau[state[0], state[1], 0] == game.TypeCase.TRESOR:
            print("Victoire ! Trésor atteint.")
        else:
            print("Défaite ! Dragon rencontré.")
    else:
        print("Fin : nombre maximum de coups atteint.")

# Fonction d'affichage
def courbe_apprentissage(historique):
    # Récupération des victoires (True = 1, False = 0)
    victoires = [int(gagne) for gagne, coups in historique]

    # Calcul du taux de victoire sur les 50 dernières parties
    taux = [
        np.mean(victoires[i-50:i]) * 100
        for i in range(50, len(victoires) + 1)
    ]

    # Tracé de la courbe
    plt.plot(range(50, len(victoires) + 1), taux)

    plt.xlabel("Nombre de parties")
    plt.ylabel("Taux de victoire (%)")
    plt.title("Courbe d'apprentissage du Q-learning")
    plt.ylim(0, 100)
    plt.grid(True)

    # Première partie où le taux de victoire dépasse 50 %
    if any(t > 50 for t in taux):
        seuil = next(i for i, t in enumerate(taux, start=50) if t > 50)
        plt.axvline(seuil, color="red", linestyle="--", label=f"50 % dépassés : partie {seuil}")
    
    plt.legend()
    plt.show()

# Statistiques (utiles aux tests)
def print_stats(mat_q, historique, N, start_time):
    # Temps de calcul
    print("Temps de calcul: ", time.perf_counter() - start_time, " secondes")

    # Afficher le nombre de victoires :
    nb_victoires = sum(int(gagne) for gagne, _ in historique)
    print("Victoires pendant l'apprentissage :", nb_victoires, "/", N)

    # Affichage de la table Q 
    print("Table Q :")
    print("      UP        RIGHT         DOWN        LEFT")
    print(mat_q)

# ==========================================
# ===== PARAMETRES =========================

N = 1000            # Nombre de parties
max_coups = 10      # Nombre maximum de coups par partie
alpha = 0.81         # Pas d'apprentissage
gamma = 0.96        # Facteur d'actualisation
epsilon_fct = 200   # Epsilon = epsilon_fct / (epsilon_fct + i)

# Graine d'aléatoire 
graine = 42
np.random.seed(graine)

# Plateau et récompenses
r_vide = 0
r_dragon = -1
r_tresor = 1
plateau = game.creer_plateau(r_vide, r_dragon, r_tresor)

# Temps de départ
start_time = time.perf_counter()
# ==========================================

# AFFICHAGE
print("APPRENTISSAGE PAR RENFORCEMENT TABULAIRE")
print("N = ", N, ", max_coups = ", max_coups, ", alpha = ", alpha, ", gamma = ", gamma, ", graine = ", graine)
print("Plateau : r_case = ", r_vide, ", r_dragon = ", r_dragon, ", r_tresor = ", r_tresor)

# APPRENTISSAGE
mat_q, historique = apprentissage(N, max_coups, epsilon_fct, alpha, gamma, plateau)

# STATISTIQUES
print_stats(mat_q, historique, N, start_time)

# TEST DE PARTIE AVEC LE TABLEAU Q FINAL
jouer(mat_q, plateau)

# TRACER LA COURBE D'APPRENTISSAGE
courbe_apprentissage(historique)

# ==========================================
# ===== FONCTIONS SUPPLEMENTAIRES ==========
# ===== DE COMPARAISON =====================

def comparer_recompenses(nb_essais=1000):
    fenetre = 50
    plt.figure()

    for r_case in (0, -0.1):
        plateau_test = game.creer_plateau(r_case, -1, 1)
        somme_taux = np.zeros(N - fenetre + 1)
        seuils = []

        for graine in range(nb_essais):
            # Mêmes graines pour les deux réglages.
            np.random.seed(graine)

            _, historique = apprentissage(
                N, max_coups, epsilon_fct,
                alpha, gamma, plateau_test
            )

            victoires = [int(gagne) for gagne, _ in historique]

            # Taux de victoire sur 50 parties.
            taux = np.convolve(
                victoires,
                np.ones(fenetre, dtype=int),
                mode="valid"
            ) * 100 / fenetre

            somme_taux += taux

            depassements = np.flatnonzero(taux > 50)
            if depassements.size:
                seuils.append(int(depassements[0] + fenetre))

        moyenne = np.mean(seuils) if seuils else float("nan")
        print(
            f"R_case={r_case} : seuil moyen à {moyenne:.1f} parties "
            f"({len(seuils)}/{nb_essais} essais dépassent 50 %)"
        )

        plt.plot(
            range(fenetre, N + 1),
            somme_taux / nb_essais,
            label=f"R_case = {r_case}"
        )

    plt.axhline(50, color="grey", linestyle="--")
    plt.xlabel("Nombre de parties")
    plt.ylabel("Taux de victoire moyen (%)")
    plt.title(
        f"Récompenses — moyenne de {nb_essais} apprentissages\n"
        f"α={alpha}, γ={gamma}, exploration={epsilon_fct}/({epsilon_fct}+i)"
    )
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
def comparer_epsilon(graines=range(41, 47)):
    fenetre = 50
    plt.figure()

    # (label, epsilon_fct, epsilon_const)
    reglages = (
        ("ε = 1", None, 1),
        ("ε = 0", None, 0),
        ("ε = 100/(100+i)", 100, None),
        ("ε = 10/(10+i)", 10, None),
    )

    for label, fct, const in reglages:
        somme_taux = np.zeros(N - fenetre + 1)

        for g in graines:
            np.random.seed(g)  # mêmes graines pour tous les réglages

            _, historique = apprentissage(
                N, max_coups, fct, alpha, gamma, plateau,
                epsilon_const=const
            )

            victoires = [int(gagne) for gagne, _ in historique]

            # Taux de victoire sur les 50 dernières parties
            somme_taux += np.convolve(
                victoires, np.ones(fenetre), mode="valid"
            ) * 100 / fenetre

        plt.plot(range(fenetre, N + 1), somme_taux / len(graines), label=label)

    plt.xlabel("Nombre de parties")
    plt.ylabel("Taux de victoire moyen (%)")
    plt.title(f"Influence d'epsilon — moyenne sur {len(graines)} graines (42 à 46)")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.show()
def comparer_gamma(gamma1, gamma2):
    plt.figure()

    for g in (gamma1, gamma2):
        np.random.seed(graine)

        _, historique = apprentissage(
            N, max_coups, epsilon_fct, alpha, g, plateau
        )

        victoires = [int(gagne) for gagne, _ in historique]

        # Taux de victoire sur les 50 dernières parties
        taux = [
            np.mean(victoires[i-50:i]) * 100
            for i in range(50, len(victoires) + 1)
        ]

        plt.plot(range(50, len(victoires) + 1), taux, label=f"γ = {g}")

    plt.xlabel("Nombre de parties")
    plt.ylabel("Taux de victoire (%)")
    plt.title("Influence de gamma sur l'apprentissage")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.legend()
    plt.show()

# comparer_recompenses()
comparer_epsilon()
# comparer_gamma(1, 0)