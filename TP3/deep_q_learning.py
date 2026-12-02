import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import game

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
def onestep(state, epsilon, gamma, plateau, model, optimizer, loss_fn) :
    vec_etat = vecteur_etat(state)
    a = choose_action(vec_etat, epsilon, model)
    new_state, r, fin = game.application_action(a, state, plateau)

    vecteur_etat_next = vecteur_etat(new_state)
    q_next = model(np.array([vecteur_etat_next]))[0]

    cible = r + gamma * (1 - fin) * np.max(q_next)

    # TODO : Recalculer la prédiction du réseau pour l'état courant, sélectionner la sortie de l'action, calculer l'erreur, calculer les gradients et opti

    return model, new_state, r, fin

# Boucle d'apprentissage
def apprentissage(nb_parties, max_coups, epsilon_fct, gamma, plateau):

    # Modèle : entrée (taille 16), une couche cachée à 16 neurones, sortie (4 actions)
    model = keras.Sequential([
        keras.layers.Input(shape=(16,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(4)
    ])
    optimizer = keras.optimizers.Adam(learning_rate=1e-2)
    loss_fn = keras.losses.MeanSquaredError()

    historique = []

    # On répète l'apprentissage sur plusieurs parties
    for i in range(nb_parties):

        state = (0, 0)  # Départ
        coups = 0
        fin = False
        epsilon = epsilon_fct / (epsilon_fct + i)

        # On joue jusqu'à la fin ou jusqu'au nombre maximum de coups
        while not fin and coups < max_coups:

            model, state, r, fin = onestep(
                state, epsilon, gamma, plateau, model, optimizer, loss_fn
            )

            coups += 1

        # La partie est gagnée uniquement si on a atteint le trésor
        gagne = fin and plateau[state[0], state[1], 0] == game.TypeCase.TRESOR

        # On enregistre le résultat de cette partie
        historique.append((gagne, coups))

    return model, historique

v = vecteur_etat((1, 1))

entree = np.array([v])
sortie_q = model(entree)

print(choose_action(v, 0, model))  # choisir selon les valeurs du réseau
print(choose_action(v, 1, model))  # choisir au hasard