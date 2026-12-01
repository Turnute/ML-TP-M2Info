import numpy as np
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

v = vecteur_etat((1, 1))

print(v)
print(v.shape)
print(np.array([v]).shape)