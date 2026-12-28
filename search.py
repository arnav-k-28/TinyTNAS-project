import argparse
import numpy as np
from datetime import datetime
import csv
import json

from TinyTNAS import EARLY_PRUNING_MARGIN, TinyTNAS
from ModelBank import BuildModelwithSpecs, ModelTraning


parser = argparse.ArgumentParser(description="Run TinyTNAS on MIT-BIH.")
pruning = parser.add_mutually_exclusive_group()
pruning.add_argument("--prune-early", action="store_true", help="Stop clearly trailing candidates after two epochs.")
pruning.add_argument("--prune-growth", action="store_true",
                     help="Give rapidly improving candidates a third epoch before reassessing them.")
parser.add_argument("--prune-margin", type=float,
                    help="Allowed accuracy gap as a fraction (default 0.05, aggressive 0.03 or 0.02).")
parser.add_argument("--mac-prefilter", action="store_true",
                    help="Skip models estimated to exceed the MAC budget by more than 5%%.")
args = parser.parse_args()
if args.prune_margin is not None:
    if not (args.prune_early or args.prune_growth):
        parser.error("--prune-margin requires --prune-early or --prune-growth")
    if not 0 <= args.prune_margin <= 1:
        parser.error("--prune-margin must be between 0 and 1")
else:
    args.prune_margin = EARLY_PRUNING_MARGIN


# DATASET ##############################################################################################

# Load train data
train_data = np.load('all_datasets/train_data_mitbih.npz')
X = train_data['features']
Y = train_data['labels']

# Time bound Hardware Aware Neural Architecture Serach ################################################## 

# Creating a instance of TinyTNAS and Neural Architecture Searching ---

# -  `train_ds` : training dataset as (X,Y)
# -  `val_ds`   : validation dataset as (X,Y)
# - `input_shape` : input shape of the features
# - `num_class`   : number of classes
# - `learning_rate` : learning rate for the optimization
# - `constraints_specs` : hardware constarins for  ram, flash and mac


input_shape = (X.shape[1:])
learning_rate = 0.001

train_ds = (X,Y)

num_class = 5
# Set `lossf` based on the format of your target labels:
# - If your target labels are one-hot encoded, use `lossf = 1` for categorical crossentropy.
# - If your target labels are integers (i.e., class indices), use `lossf = 0` for sparse categorical crossentropy.
lossf = 0


constraints_specs= {"ram"   : 1024*20,    # 'ram' in bytes
                    "flash" : 1024*64,    # 'flash' in bytes
                    "macc"  : 60*1000 }


algo = TinyTNAS(train_ds=train_ds,val_ds=None,input_shape = input_shape,
                num_class = num_class,learning_rate = learning_rate, constraints_specs= constraints_specs)

start_time_sec = datetime.now()

# Perform Neural Architecture Search ---
# The `algo.search` method explores various neural network architectures with the following parameters and suggest the best among them:
# - `epochs`: Number of epochs to train each candidate architecture. More epochs generally lead to better-trained models.
# - `search_time_minute`: The maximum duration (in minutes) allowed for the search process. The algorithm will attempt to find the best architecture within this time frame.


results = algo.search(epochs=4, lossf=lossf, search_time_minute=10,
                      early_pruning=args.prune_early, growth_aware=args.prune_growth,
                      pruning_margin=args.prune_margin, mac_prefilter=args.mac_prefilter)
end_time_sec = datetime.now()
elapsed_seconds = (end_time_sec - start_time_sec).total_seconds()
print(f"Elapsed time (minutes): {elapsed_seconds / 60:.3f}")



best_k = results[0]
best_c = results[1]
best_acc = results[2]
best_ram = results[3]
best_flash = results[4]
best_macc = results[5]
architecure_explored_count = algo.explored_model_count
architecture_search_path = algo.feasible_solutions
architecure_explored = algo.explored_model_configs
infeasible_architectures = algo.infeasible_configarations



data  = {
    "best_k" : best_k,
    "best_c" : best_c,
    "best_acc" : best_acc,
    "best_ram" : best_ram,
    "best_flash" : best_flash,
    "best_macc" : best_macc,
    "architecure_explored_count" : architecure_explored_count,
    "architecture_search_path" : architecture_search_path,
    "architecure_explored" : architecure_explored,
    "infeasible_architectures" : infeasible_architectures,
    "unavailable_profiles": algo.unavailable_profiles,

}

print(data)

timing_report = {
    "mac_prefilter": args.mac_prefilter,
    "pruning_mode": "growth" if args.prune_growth else "fixed" if args.prune_early else "baseline",
    "pruning_margin": args.prune_margin,
    "search_seconds": elapsed_seconds,
    "winner": [int(best_k), int(best_c)] if best_acc >= 0 else None,
    "peak_validation_accuracy": float(best_acc) if best_acc >= 0 else None,
    "phase_seconds": algo.timings,
    "trained_attempts": algo.explored_model_count,
    "unique_trained_architectures": len({(row[0], row[1]) for row in architecure_explored}),
    "mac_rejections_k_c_estimated_macs": algo.mac_rejections,
}
timing_filename = f"search_timing_{start_time_sec:%Y%m%d_%H%M%S_%f}.json"
with open(timing_filename, "x", encoding="utf-8") as timing_file:
    json.dump(timing_report, timing_file, indent=2)
print(f"Search timing saved to {timing_filename}")

history_filename = f"candidate_validation_{start_time_sec:%Y%m%d_%H%M%S_%f}.csv"
with open(history_filename, "x", newline="", encoding="utf-8") as history_file:
    writer = csv.writer(history_file)
    writer.writerow(["attempt", "k", "c", "epoch", "val_accuracy"])
    for attempt, (k, c, history) in enumerate(algo.candidate_validation_histories, start=1):
        for epoch, accuracy in enumerate(history, start=1):
            writer.writerow([attempt, k, c, epoch, accuracy])
print(f"Candidate validation history saved to {history_filename}")




#Full Training with the Best Architecture #########################################################

# After executing the algorithm, the best model identified will be trained with sufficient epochs
# to maximize its generalization capabilities.

full_training_epochs = 0
if full_training_epochs > 0 and best_acc >= 0:
    with np.load('all_datasets/test_data_mitbih.npz') as test_data:
        val_ds = (test_data['features'], test_data['labels'])
    best_model,_,_,_ = BuildModelwithSpecs(k=best_k,c=best_c,num_class = num_class , ds = train_ds ,  input_shape = input_shape,learning_rate = learning_rate , lossf=lossf)
    print(best_model)
    max_val_Acc = ModelTraning(best_model, train_ds, val_ds, epochs=full_training_epochs)
    print(max_val_Acc)

print("\nCandidate results")
print(f"{'k':>4} {'c':>4} {'Peak val accuracy':>18}  Status")
best_marked = False
for config, (_, _, history) in zip(architecure_explored, algo.candidate_validation_histories):
    k, c, accuracy, *_ = config
    status = ""
    if accuracy < 0:
        accuracy = round(max(history), 3)
        status = f"Pruned after {len(history)} epochs"
    elif not best_marked and (k, c, accuracy) == (best_k, best_c, best_acc):
        status = "BEST"
        best_marked = True
    print(f"{k:>4} {c:>4} {accuracy:>18.2%}  {status}")

for candidate in infeasible_architectures:
    # The main search loop wraps its entries in an extra list.
    k, c, *_ = candidate[0] if len(candidate) == 1 else candidate
    print(f"{k:>4} {c:>4} {'N/A':>18}  Infeasible")

for k, c in algo.unavailable_profiles:
    print(f"{k:>4} {c:>4} {'N/A':>18}  Profile unavailable")

for k, c, macs in algo.mac_rejections:
    print(f"{k:>4} {c:>4} {'N/A':>18}  Infeasible (estimated {macs} MACs)")
