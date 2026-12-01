import random
from pathlib import Path
import pandas as pd
from functools import partial
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
from rapidfuzz.distance import Levenshtein
from deap import base, creator, tools, algorithms
import math
import numpy as np
from tqdm import tqdm


creator.create("FitnessMin", base.Fitness, weights=(1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)
toolbox = base.Toolbox()


REPO_ROOT = Path(__file__).resolve().parents[3]
df = pd.read_csv(REPO_ROOT / "Data" / "Sequence_Craft" / "SequenceCraft_dataset.csv")
if "sequence" not in df.columns:
    df = df.rename(columns={"e": "sequence"})
df.drop(index=[57, 123, 127], inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
df['len'] = list(map(lambda x: len(x), df['sequence']))
entr=[]
entr.append(list(map(lambda x: str(x).count("A") / len(x), df["sequence"])))
entr.append(list(map(lambda x: str(x).count("T") / len(x), df["sequence"])))
entr.append(list(map(lambda x: str(x).count("C") / len(x), df["sequence"])))
entr.append(list(map(lambda x: str(x).count("G") / len(x), df["sequence"])))
H = []
for i in range(len(df["sequence"])):
    sum = 0
    for j in range(4):
        if entr[j][i] == 0:
            sum += 0
        else:
            sum += entr[j][i] * math.log2(entr[j][i])  # calculation for Shennon entropy
    H.append(-sum)
df["Shennon_entropy"] = H
df["GC_content"] = list(map(lambda x: (str(x).count("G") + str(x).count("C")) / len(x), df["sequence"]))
l = []
for i in range(len(df)):
    t = df.loc[i, 'sequence']
    df_temp = df[df['sequence'] != t]
    dist = np.sum(list(map(lambda x: Levenshtein.distance(t, x), df_temp['sequence']))) / len(df_temp)
    l.append(dist)
df['Levenshtein'] = l
multiplier = 900
df1 = pd.concat([df] * multiplier, ignore_index=True)

import multiprocessing
from numba import njit


alphabet = 'AGCT'

# === ГЛОБАЛЬНЫЕ ФУНКЦИИ ===


@njit
def shannon_entropies_numba(strings):
    nucs = ['A', 'T', 'C', 'G']
    N = len(strings)
    arr = np.zeros((4, N))
    lens = np.zeros(N)
    for i in range(N):
        lens[i] = len(strings[i])
    for j in range(4):
        for i in range(N):
            arr[j, i] = strings[i].count(nucs[j])
    for j in range(4):
        for i in range(N):
            arr[j, i] /= lens[i]
            if arr[j, i] == 0:
                arr[j, i] = 1.0
    H = np.zeros(N)
    for i in range(N):
        H[i] = -np.sum(arr[:,i] * np.log2(arr[:,i]))
    return H

def mean_levenshtein_for_one(args):
    """Вычисляет среднее расстояние Левенштейна от seq до всех строк из original (кроме самой себя)."""
    seq, original = args
    return np.mean([Levenshtein.distance(seq, x) for x in original])

def levenshtein_arr(original, individual):
    # individual — список новых/сравниваемых строк
    jobs = [(t, original) for t in individual]
    # вызывает mean_levenshtein_for_one параллельно по всему списку!
    return list(toolbox.map(mean_levenshtein_for_one, jobs))

def fitness_func(individual, GC_orig, shennon_orig, levenshtein_orig, original):
    GC = [(x.count("G") + x.count("C")) / len(x) for x in individual]
    entropy_syn = shannon_entropies_numba(individual)
    lev_syn = levenshtein_arr(original, individual)
    ws_freq = wasserstein_distance(GC_orig, GC)
    ws_entropy = wasserstein_distance(shennon_orig, entropy_syn)
    ws_lev = wasserstein_distance(levenshtein_orig, lev_syn)
    total_score = ws_freq + ws_entropy + 2 * ws_lev
    return (total_score,)

def generate_random_string(alphabet, lengths):
    return ''.join(random.choices(alphabet, k=random.choice(lengths)))

# === ОСНОВНОЙ КОД ===

if __name__ == '__main__':
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)
    toolbox = base.Toolbox()
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)

    N = 600000
    ngen = 30
    
    lens, count = np.unique(df1['len'], return_counts=True)
    percent = [(count[i] / np.sum(count) * 10000) for i in range(len(count))]
    lengths = [[lens[i]] * round(percent[i]) for i in range(len(percent))]
    l = []
    for length_list in lengths:
        l.extend(length_list)
    
    original = df['sequence'].tolist()
    GC_orig = df1['GC_content'].tolist()
    shennon_orig = df1['Shennon_entropy'].tolist()
    levenshtein_orig = df1['Levenshtein'].tolist()
    
    fitness = partial(fitness_func, GC_orig=GC_orig, shennon_orig=shennon_orig,
                     levenshtein_orig=levenshtein_orig, original=original)
    
    n_cores = max(1, multiprocessing.cpu_count() - 8)
    
    with multiprocessing.Pool(processes=n_cores) as pool:
        toolbox.register("map", pool.map)
        toolbox.register("attr_string", generate_random_string, alphabet, l)
        toolbox.register("Individual", tools.initRepeat, creator.Individual, toolbox.attr_string, N)
        toolbox.register("population", tools.initRepeat, list, toolbox.Individual)
        
        pop = toolbox.population(n=100)
        hof = tools.HallOfFame(1)
        
        for ind in pop:
            ind.fitness.values = fitness(ind)
        
        for gen in tqdm(range(ngen), desc="Evolution"):
            hof.update(pop)
            offspring = toolbox.select(pop, round(0.9 * len(pop)))
            offspring = list(map(toolbox.clone, offspring))
            
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                toolbox.mate(child1, child2)
                del child1.fitness.values, child2.fitness.values
            
            for mutant in offspring:
                toolbox.mutate(mutant)
                del mutant.fitness.values
            
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = list(toolbox.map(fitness, invalid_ind))
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            
            pop[:] = offspring
        
        print(f"Best fitness: {hof[0].fitness.values[0]}")
    df3 = pd.DataFrame({'sequence': list(hof[0])})
    df3.drop_duplicates(inplace=True)
    df3.to_csv('result.csv', index=False)
