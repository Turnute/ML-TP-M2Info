import time
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import game

# ==========================================
# ===== METHODES ===========================
def state_to_mq(state) :
    # Convertis un état (position dans le plateau) en sa ligne dans mat_q
    return state[0] * 4 + state[1]

def vecteur_etat(position):
    # Initialise le vecteur état : 16 valeurs à 0, sauf celle à l'indice de position à 1 (codage en one-hot)
    vec = np.zeros(16, dtype=np.float32)

    i = state_to_mq(position)
    vec[i] = 1.0

    return vec

# Exploration et choix parmi les meilleures actions
def choose_action(vec_etat, epsilon, model):
    if np.random.uniform(0, 1) < epsilon:
        return np.random.randint(4)
    q = model(np.array([vec_etat]))[0].numpy() # <- Différence avec Q-Learning : on calcule les quatres valeurs de Q avec le modèle.
    best = np.flatnonzero(q == q.max())
    return int(np.random.choice(best))

# Une étape de la boucle d'apprentissage : Choisir, jouer, observer la récompense et calculer une cible
def onestep(state, epsilon, gamma, plateau, model, optimizer, loss_fn, target=None) :
    vec_etat = vecteur_etat(state)
    a = choose_action(vec_etat, epsilon, model)
    new_state, r, fin = game.application_action(a, state, plateau)

    vecteur_etat_next = vecteur_etat(new_state)

    # q_next si le réseau cible est défini ou non
    if target is None:
        q_next = model(np.array([vecteur_etat_next]))[0]
    else:
        q_next = target(np.array([vecteur_etat_next]))[0]

    cible = r + gamma * (1 - fin) * np.max(q_next)

    # Pas de la descente de gradient
    with tf.GradientTape() as tape:
        sortie_q = model(np.array([vec_etat]))    # Recalcule les valeurs de q (avant déplacement)
        q = sortie_q[0, a]                      # Sélectionne uniquement l'action jouée
        loss = loss_fn([cible], [q])            # Mesure d'écart avec la cible (cible - q)^2

    grads = tape.gradient(loss, model.trainable_variables)  # Gradients
    optimizer.apply_gradients(zip(grads, model.trainable_variables)) # Correction

    return model, new_state, r, fin, float(loss.numpy()) # On rajoute la mesure de perte au résultat

# Boucle d'apprentissage
def apprentissage(nb_parties, max_coups, epsilon_fct, gamma, plateau, target_ntw=False):

    # Modèle : entrée (taille 16), une couche cachée à 16 neurones, sortie (4 actions)
    model = keras.Sequential([
        keras.layers.Input(shape=(16,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(4)
    ])

    # Réseau cible : copie du modèle actuel
    if target_ntw:
        target = keras.models.clone_model(model)
        target.set_weights(model.get_weights())

    optimizer = keras.optimizers.Adam(learning_rate=1e-2)
    loss_fn = keras.losses.MeanSquaredError()

    historique = []
    pertes = []

    # On répète l'apprentissage sur plusieurs parties
    cmpt = 0
    C = 10
    for i in range(nb_parties):

        state = (0, 0)  # Départ
        coups = 0
        fin = False
        epsilon = epsilon_fct / (epsilon_fct + i)

        # On joue jusqu'à la fin ou jusqu'au nombre maximum de coups
        while not fin and coups < max_coups:

            if target_ntw:
                model, state, r, fin, loss = onestep(
                    state, epsilon, gamma, plateau, model, optimizer, loss_fn , target
                )
            else:
                model, state, r, fin, loss = onestep(
                    state, epsilon, gamma, plateau, model, optimizer, loss_fn
                )

            coups += 1
            cmpt += 1
            pertes.append(loss)

            # On met à jour les poids de target tous les C coups (indépendamment de la partie)
            if cmpt % C == 0 and target_ntw:
                target.set_weights(model.get_weights())

        # La partie est gagnée uniquement si on a atteint le trésor
        gagne = fin and plateau[state[0], state[1], 0] == game.TypeCase.TRESOR

        # On enregistre le résultat de cette partie
        historique.append((gagne, coups))

    return model, historique, pertes

# Test du modèle en jeu avec affichage
def jouer(model, plateau, max_coups=10):

    state = (0, 0)
    coups = 0
    fin = False

    print("Départ :", state)

    while not fin and coups < max_coups:
        a = choose_action(vecteur_etat(state), 0, model)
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

# Fonction d'affichage (identique à q_learning)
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

# Statistiques
def print_stats(model, historique, pertes, N, start_time, pos_list=[]):
    # Temps de calcul
    print("Temps de calcul : ", time.perf_counter() - start_time, " secondes")

    # Afficher le nombre de victoires :
    nb_victoires = sum(int(gagne) for gagne, _ in historique)
    print("Victoires pendant l'apprentissage :", nb_victoires, "/", N)

    # Afficher les valeurs Q en positions (0,0), (1,1) et (2,1)
    for position in pos_list:
        q = model(np.array([vecteur_etat(position)]))[0].numpy()
        print(position, "UP RIGHT DOWN LEFT :", np.round(q, 4))

    # Afficher les pertes
    print("Perte moyenne, 500 premiers coups :", np.mean(pertes[:500]))
    print("Perte moyenne, 500 derniers coups :", np.mean(pertes[-500:]))

    # Affichage de la table Q 
    q_reseau = model(np.eye(16, dtype=np.float32)).numpy()
    print("Table Q du réseau :")
    print("      UP        RIGHT         DOWN        LEFT")
    print(q_reseau)

# ==========================================
# ===== PARAMETRES =========================

N = 1000            # Nombre de parties
max_coups = 10      # Nombre maximum de coups par partie
gamma = 0.96        # Facteur d'actualisation
epsilon_fct = 200   # Epsilon = epsilon_fct / (epsilon_fct + i)

# Graine d'aléatoire 
graine = 43         
keras.utils.set_random_seed(graine)

# Plateau et récompenses
r_vide = 0
r_dragon = -1
r_tresor = 1
plateau = game.creer_plateau(r_vide, r_dragon, r_tresor)

# Temps de départ
start_time = time.perf_counter()

# ==========================================

# AFFICHAGE
print("APPRENTISSAGE PAR RENFORCEMENT PROFOND")
print("N = ", N, ", max_coups = ", max_coups, ", gamma = ", gamma, ", graine = ", graine)
print("Plateau : r_case = ", r_vide, ", r_dragon = ", r_dragon, ", r_tresor = ", r_tresor)

# APPRENTISSAGE
model, historique, pertes = apprentissage(N, max_coups, epsilon_fct, gamma, plateau, target_ntw=False)

# STATISTIQUES
print_stats(model, historique, pertes, N, start_time)

# TEST DE PARTIE AVEC LE MODELE APPRIS
jouer(model, plateau)

# TRACER LA COURBE D'APPRENTISSAGE
courbe_apprentissage(historique)
