import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import TransferFunction, step

J, b, K, R, L = 0.01, 0.1, 0.01, 1, 0.5
numG = [K]
denG = [J*L, J*R + L*b, b*R, 0]
G = TransferFunction(numG, denG)

popSize = 20
nGen = 50
pc = 0.8
pm = 0.01
nBitsPerParam = 8
chromLen = nBitsPerParam * 3
ranges = np.array([[0, 100], [0, 0], [0, 20]])
t = np.linspace(0, 5, 501)

def decodeChrom(popBits, nBitsPerParam, ranges):
    params = np.zeros((popBits.shape[0], 3))
    for i in range(popBits.shape[0]):
        idx = slice(0, nBitsPerParam)
        dec = int("".join(str(int(b)) for b in popBits[i, idx]), 2)
        Kp = ranges[0, 0] + dec * (ranges[0, 1] - ranges[0, 0]) / (2**nBitsPerParam - 1)
        idx = slice(2*nBitsPerParam, 3*nBitsPerParam)
        dec = int("".join(str(int(b)) for b in popBits[i, idx]), 2)
        Kd = ranges[2, 0] + dec * (ranges[2, 1] - ranges[2, 0]) / (2**nBitsPerParam - 1)
        idx = slice(nBitsPerParam, 2*nBitsPerParam)
        dec = int("".join(str(int(b)) for b in popBits[i, idx]), 2)
        Ki_max = 0.5 * (12 + 2*Kd) * (20.02 + 2*Kp)
        Ki = dec / (2**nBitsPerParam - 1) * Ki_max
        params[i, :] = [Kp, Ki, Kd]
    return params

def simulate_pid(pidParams, G, t):
    Kp, Ki, Kd = pidParams
    numC = [Kd, Kp, Ki]
    denC = [1, 0]
    C = TransferFunction(numC, denC)
    numT = np.polymul(C.num, G.num)
    denT = np.polyadd(np.polymul(C.den, G.den), np.polymul(C.num, G.num))
    T = TransferFunction(numT, denT)
    tt, y = step(T, T=t)
    return tt, y

def evalIndices(pidParams, G, t):
    tt, y = simulate_pid(pidParams, G, t)
    e = 1 - y
    IAE = np.trapz(np.abs(e), tt)
    ITAE = np.trapz(tt * np.abs(e), tt)
    MSE = np.trapz(e**2, tt) / tt[-1]
    return IAE, ITAE, MSE

def runGA(fitnessMode):
    pop = np.random.randint(0, 2, (popSize, chromLen))
    bestHistory = np.zeros((nGen, 7))
    for gen in range(nGen):
        params = decodeChrom(pop, nBitsPerParam, ranges)
        fitness = np.zeros(popSize)
        values = np.full(popSize, np.inf)
        for i in range(popSize):
            Kp, Ki, Kd = params[i]
            if Ki <= 0:
                fitness[i] = 0
                continue
            IAE, ITAE, MSE = evalIndices([Kp, Ki, Kd], G, t)
            if fitnessMode == 1:
                values[i] = IAE
            elif fitnessMode == 2:
                values[i] = ITAE
            else:
                values[i] = MSE
            fitness[i] = 1 / (values[i] + 1e-6)
        idxBest = np.argmax(fitness)
        Kp, Ki, Kd = params[idxBest]
        IAE, ITAE, MSE = evalIndices([Kp, Ki, Kd], G, t)
        bestHistory[gen, :] = [gen+1, Kp, Ki, Kd, IAE, ITAE, MSE]
        print(f"[Mode {fitnessMode}] Gen {gen+1}: "
              f"Kp={Kp:.3f} Ki={Ki:.3f} Kd={Kd:.3f} | "
              f"IAE={IAE:.5f} ITAE={ITAE:.5f} MSE={MSE:.5f}")
        cumfit = np.cumsum(fitness)
        totalFit = cumfit[-1]
        if totalFit == 0:
            parentsIdx = np.random.randint(0, popSize, popSize)
        else:
            picks = np.random.rand(popSize) * totalFit
            parentsIdx = [np.searchsorted(cumfit, p) for p in picks]
        newPop = np.zeros_like(pop)
        for i in range(0, popSize, 2):
            p1 = pop[parentsIdx[i]]
            p2 = pop[parentsIdx[(i+1) % popSize]]
            if np.random.rand() < pc:
                cp = np.random.randint(1, chromLen)
                c1 = np.concatenate([p1[:cp], p2[cp:]])
                c2 = np.concatenate([p2[:cp], p1[cp:]])
            else:
                c1, c2 = p1.copy(), p2.copy()
            newPop[i] = c1
            if i+1 < popSize:
                newPop[i+1] = c2
        mutMask = np.random.rand(*newPop.shape) < pm
        newPop = np.logical_xor(newPop, mutMask).astype(int)
        pop = newPop
    if fitnessMode == 1:
        gi = np.argmin(bestHistory[:, 4])
    elif fitnessMode == 2:
        gi = np.argmin(bestHistory[:, 5])
    else:
        gi = np.argmin(bestHistory[:, 6])
    finalBest = bestHistory[gi, 1:4]
    print(f"\nFINAL BEST (Fitness Mode {fitnessMode}, Gen {int(bestHistory[gi,0])}): "
          f"Kp={finalBest[0]:.4f} Ki={finalBest[1]:.4f} Kd={finalBest[2]:.4f}")
    print(f"IAE={bestHistory[gi,4]:.6f}, ITAE={bestHistory[gi,5]:.6f}, MSE={bestHistory[gi,6]:.6f}\n")
    tt, y = simulate_pid(finalBest, G, t)
    plt.figure()
    plt.plot(tt, y)
    plt.title(f"Best PID (Mode={fitnessMode}): "
              f"Kp={finalBest[0]:.3f}, Ki={finalBest[1]:.3f}, Kd={finalBest[2]:.3f}")
    plt.xlabel("Time (s)")
    plt.ylabel("Response")
    plt.grid(True)
    return bestHistory

histories = {}
for mode in [1, 2, 3]:
    histories[mode] = runGA(mode)

plt.figure(figsize=(10,6))
plt.plot(histories[1][:,0], histories[1][:,4], 'r-', label="IAE (mode1)")
plt.plot(histories[2][:,0], histories[2][:,5], 'b-', label="ITAE (mode2)")
plt.plot(histories[3][:,0], histories[3][:,6], 'g-', label="MSE (mode3)")
plt.xlabel("Generation")
plt.ylabel("Index value")
plt.title("Evolution of indices (each optimized separately)")
plt.legend()
plt.grid(True)
plt.show()
