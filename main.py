import math

from algebraic_fair_rank_aggregation import exact_fair_rank_aggregation

parameters = input().rstrip().split(" ")

NUM_RANKINGS = int(parameters[0])
K = int(parameters[1])
NUM_GROUPS = int(parameters[2])

ALPHA = []
BETA = []
rankings = []
group_count = [0] * NUM_GROUPS

for i in range(NUM_GROUPS):
    fairparams = input().rstrip().split(" ")
    ALPHA.append(int(fairparams[0]))
    BETA.append(int(fairparams[1]))

for i in range(NUM_RANKINGS):
    ranking = input().rstrip().split(" ")
    ranking = {int(j): idx for idx, j in enumerate(ranking)}
    rankings.append(ranking)

DIM = len(rankings[0])

#Read group mapping
item_to_group = {}
group_to_item = [[] for _ in range(NUM_GROUPS)]
for i in range(DIM):
    inline = input().rstrip().split(" ")
    inline = [int(j) for j in inline]
    item_to_group[inline[0]] = inline[1]
    group_to_item[inline[1]].append(inline[0])
    group_count[inline[1]] += 1


#This sets alpha/beta to proportion of input
for g in range(NUM_GROUPS):
    ALPHA[g] = int(group_count[g] / DIM * K)
    BETA[g] = math.ceil(group_count[g] / DIM * K)

result = exact_fair_rank_aggregation(
    rankings, K, ALPHA, BETA, item_to_group,
    delta=1e-2,
    seed=0,
)

aggregate = result.ranking   # item -> position
ordered_items = result.order
objective = result.objective
#print(aggregate)
print(ordered_items)
print(objective)
print(result.stats)