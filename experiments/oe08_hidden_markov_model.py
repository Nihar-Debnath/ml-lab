# pip install numpy scipy pandas matplotlib scikit-learn
import numpy as np

states = ["Rainy", "Sunny"]                 # hidden
obs_names = ["walk", "shop", "clean"]       # observed
start = np.array([0.6, 0.4])
trans = np.array([[0.7, 0.3],               # Rainy -> Rainy/Sunny
                  [0.4, 0.6]])              # Sunny -> Rainy/Sunny
emit = np.array([[0.1, 0.4, 0.5],           # Rainy -> walk/shop/clean
                 [0.6, 0.3, 0.1]])          # Sunny -> walk/shop/clean

obs = [0, 1, 2]                             # walk, shop, clean
n = len(obs)

# Forward algorithm: probability of the observation sequence
alpha = start * emit[:, obs[0]]
for t in range(1, n):
    alpha = (alpha @ trans) * emit[:, obs[t]]
print("P(observations):", alpha.sum())

# Viterbi algorithm: most likely hidden state sequence
v = np.zeros((n, 2)); back = np.zeros((n, 2), dtype=int)
v[0] = start * emit[:, obs[0]]
for t in range(1, n):
    for s in range(2):
        p = v[t - 1] * trans[:, s]
        back[t, s] = p.argmax()
        v[t, s] = p.max() * emit[s, obs[t]]
path = [v[-1].argmax()]
for t in range(n - 1, 0, -1):
    path.insert(0, back[t, path[0]])
print("Observations :", [obs_names[o] for o in obs])
print("Hidden states:", [states[s] for s in path])
