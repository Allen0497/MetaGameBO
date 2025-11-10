# Copyright (c) 2024 Robert Bosch GmbH
# SPDX-License-Identifier: AGPL-3.0

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmarks.hpob import HPOBBench
from malibo import MALIBO

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run HPOB benchmarks with MALIBO, DRO and k-DPP.")
    
    with open("benchmarks/HPO-B/hpob-data/meta-test-tasks-per-space.json", "r") as f:
        search_spaces = json.load(f)
    
    # Original basic parameters - all using basic definitions
    parser.add_argument(
        "--search_space_id", choices=search_spaces.keys(), nargs="+", required=True
    )
    parser.add_argument("--dataset_id", nargs="+")
    parser.add_argument("--test_seed", type=str, required=True)
    # Use store_true instead of BooleanOptionalAction
    parser.add_argument("--continuous", action='store_true', help='Use continuous search space')
    parser.add_argument("--evaluations", type=int, required=True)
    parser.add_argument("--output", type=str, default="./results/hpob/")
    parser.add_argument("--seed", type=int, default=44, help='Random seed')
    
    # Add training parameters
    parser.add_argument("--num_epochs", type=int, default=500, help='Number of meta-learning training epochs')
    parser.add_argument("--batch_size", type=int, default=10, help='Batch size')
    
    # Add classifier parameters
    parser.add_argument("--num_layers", type=int, default=5, help='Number of neural network layers')
    parser.add_argument("--num_features", type=int, default=50, help='Feature dimension')
    parser.add_argument("--num_hidden_units", type=int, default=64, help='Number of hidden units')
    
    # DRO related parameters - simple store_true
    parser.add_argument("--use_dro", action='store_true', help='Use distributionally robust optimization for training')
    parser.add_argument("--alpha", type=float, default=0.8, 
                      help='Confidence level for DRO (0.8 means training on the worst performing 20% tasks)')

    # k-DPP related parameters - simple store_true
    parser.add_argument("--use_kdpp", action='store_true', help='Use k-DPP adaptive sampling')
    parser.add_argument("--kdpp_alpha", type=float, default=0.4, 
                      help='Alpha parameter for k-DPP, controls subset size k=alpha*N, default is 0.4')
    parser.add_argument("--kdpp_lr", type=float, default=0.1, 
                      help='Learning rate for k-DPP, controls weight update speed')
    
    # GPU related parameters
    parser.add_argument("--gpu_id", type=int, default=0, help='GPU ID to use')
    
    return parser.parse_args()

def get_device(args):
    """Determine the device to use"""
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu_id}' if args.gpu_id < torch.cuda.device_count() else 'cuda:0'
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        print("Warning: CUDA not available, falling back to CPU")
        device = 'cpu'
    
    return device

def get_configurations(args, device):
    """Create configuration dictionaries"""
    # Classifier configuration
    classifier_config = {
        "num_layers": args.num_layers,
        "num_features": args.num_features,
        "num_hidden_units": args.num_hidden_units,
        "device": device,
        "dtype": torch.float64,
        "seed": args.seed
    }
    
    # Training configuration
    train_config = {
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "use_dro": args.use_dro,
        "alpha": args.alpha,
        "seed": args.seed
    }
    
    # Add k-DPP related parameters
    if args.use_kdpp:
        classifier_config["use_kdpp"] = True
        classifier_config["alpha"] = args.kdpp_alpha
        classifier_config["kdpp_lr"] = args.kdpp_lr
        
        train_config["use_kdpp"] = True
        train_config["kdpp_alpha"] = args.kdpp_alpha
        train_config["kdpp_lr"] = args.kdpp_lr
    
    return classifier_config, train_config

def get_method_dir_name(args):
    """Create concise method directory name"""
    if args.use_dro and args.use_kdpp:
        return "MALIBO-DRO-KDPP"
    elif args.use_dro:
        return "MALIBO-DRO"
    elif args.use_kdpp:
        return "MALIBO-KDPP"
    else:
        return "MALIBO"

def get_checkpoint_dir_name(args):
    """Create checkpoint directory name with detailed parameters (to avoid overwriting different parameter settings)"""
    method_parts = ["MALIBO"]
    
    if args.use_dro:
        method_parts.append(f"dro{args.alpha}")
    
    if args.use_kdpp:
        method_parts.append(f"kdpp{args.kdpp_alpha}_lr{args.kdpp_lr}")
    
    # Add network architecture information
    arch_info = f"l{args.num_layers}_f{args.num_features}_h{args.num_hidden_units}"
    method_parts.append(arch_info)
    
    # Add training parameter information
    train_info = f"e{args.num_epochs}_b{args.batch_size}"
    method_parts.append(train_info)
    
    return "_".join(method_parts)

def run_optimization_loop(
    benchmark,
    test_seed,
    optimizer,
    max_evaluations: int,
):
    X = np.asarray(benchmark.benchmark_data["X"])
    y = np.asarray(benchmark.benchmark_data["y"])
    y = benchmark.normalize(-y)

    data_size = len(X)
    # indices of pending evaluations
    pending_evaluations = list(range(data_size))
    current_evaluations = []

    init_ids = benchmark.bo_initializations[test_seed]
    for i in range(len(init_ids)):
        idx = init_ids[i]
        pending_evaluations.remove(idx)
        current_evaluations.append(idx)

    # NOTE: change max to min
    min_regret_history = [np.min(y[current_evaluations])]
    opt_time = []
    for i in range(max_evaluations):
        # take the acquistion values from the pending evaluations
        start_time = time.time()
        idx = optimizer.observe_and_suggest(
            X[current_evaluations], y[current_evaluations], X[pending_evaluations]
        )
        end_time = time.time()
        opt_time.append(end_time - start_time)
        idx = pending_evaluations[idx]
        pending_evaluations.remove(idx)
        current_evaluations.append(idx)
        min_regret_history.append(np.min(y[current_evaluations]))

        if min(y) in min_regret_history:
            break

    # negate to recover accuracy
    min_regret_history += [min(y).item()] * (max_evaluations - i - 1)

    return min_regret_history, opt_time

if __name__ == "__main__":
    # Parse arguments
    args = parse_arguments()
    
    # Set device
    device = get_device(args)
    
    # Set random seed for reproducibility
    torch.manual_seed(args.seed)
    if device != 'cpu':
        torch.cuda.manual_seed(args.seed)
    
    # Get configurations
    classifier_config, train_config = get_configurations(args, device)
    
    # Get method directory name (simplified version for result saving)
    method_dir_name = get_method_dir_name(args)
    
    # Get checkpoint directory name (detailed version to distinguish different parameter settings)
    checkpoint_dir_name = get_checkpoint_dir_name(args)
    
    # Set output directory
    root_dir = Path(args.output)
    is_continuous = args.continuous
    test_seed = args.test_seed

    # Print experiment configuration
    print(f"\nRunning HPOB benchmark - Method: {method_dir_name}")
    print(f"Device: {device}")
    print(f"Continuous search space: {is_continuous}")
    print(f"Model configuration: layers={args.num_layers}, features={args.num_features}, hidden_units={args.num_hidden_units}")
    print(f"Training parameters: epochs={args.num_epochs}, batch_size={args.batch_size}")
    if args.use_dro:
        print(f"DRO alpha={args.alpha}")
    if args.use_kdpp:
        print(f"k-DPP alpha={args.kdpp_alpha}, learning rate={args.kdpp_lr}")
    print("=" * 50)

    with open("benchmarks/HPO-B/hpob-data/meta-test-tasks-per-space.json", "r") as f:
        search_spaces = json.load(f)

    for search_space_id in args.search_space_id:
        print(f"\nProcessing search space: {search_space_id}")
        
        if args.dataset_id is not None:
            datasets = args.dataset_id
        else:
            datasets = search_spaces[search_space_id]

        for dataset_id in datasets:
            print(f"  Processing dataset: {dataset_id}")
            
            benchmark = HPOBBench(
                search_space_id=search_space_id, dataset_id=dataset_id
            )

            optimizer = MALIBO(benchmark.search_space, **classifier_config)
            
            # Create meta-learning checkpoint directory (using detailed name to avoid parameter conflicts)
            meta_dir = Path("./checkpoints_hpob") / checkpoint_dir_name / f"{search_space_id}"
            optimizer.save_dir = meta_dir
            
            if meta_dir.exists():
                print(f"  Loading pre-trained model: {meta_dir}")
                optimizer = optimizer.load(meta_dir)
                optimizer.classifier.meta_model.initialize(
                    0,
                    dtype=classifier_config["dtype"],
                    device=classifier_config["device"],
                )
            else:
                print(f"  No pre-trained model found, starting meta-learning...")
                meta_data, validation_data = benchmark.get_meta_data()
                # MALIBO does not use the validation set
                # For training MALIBO, each task needs learn a task embedding
                # Testing on validation data without training on it is not possible
                optimizer.meta_fit(meta_data, meta_dir=meta_dir, **train_config)
                print(f"  Meta-learning completed, model saved to: {meta_dir}")

            # Run optimization loop
            print(f"  Starting optimization loop, max evaluations: {args.evaluations}")
            regret, opt_time = run_optimization_loop(
                benchmark=benchmark,
                test_seed=test_seed,
                optimizer=optimizer,
                max_evaluations=args.evaluations,
            )

            # Create output directory with method information (using simplified name)
            output_dir = root_dir / test_seed / method_dir_name / search_space_id
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save results
            pd.DataFrame({"regret": regret}).to_csv(output_dir / f"{dataset_id}.csv")
            pd.DataFrame({"time": opt_time}).to_csv(
                output_dir / f"{dataset_id}_opt_time.csv"
            )
            
            # Record experiment configuration (keeping all details)
            experiment_config = {
                "method": method_dir_name,
                "search_space_id": search_space_id,
                "dataset_id": dataset_id,
                "test_seed": test_seed,
                "evaluations": args.evaluations,
                "continuous": args.continuous,
                "model_config": {
                    "num_layers": args.num_layers,
                    "num_features": args.num_features,
                    "num_hidden_units": args.num_hidden_units
                },
                "train_config": {
                    "num_epochs": args.num_epochs,
                    "batch_size": args.batch_size
                },
                "dro": {
                    "enabled": args.use_dro,
                    "alpha": args.alpha if args.use_dro else None
                },
                "kdpp": {
                    "enabled": args.use_kdpp,
                    "alpha": args.kdpp_alpha if args.use_kdpp else None,
                    "lr": args.kdpp_lr if args.use_kdpp else None
                },
                "device": str(device),
                "seed": args.seed
            }
            
            # Save configuration
            with open(output_dir / f"{dataset_id}_config.json", "w") as f:
                json.dump(experiment_config, f, indent=2)
                
            print(f"  Results and configuration saved to: {output_dir}")
            
    print("\nAll experiments completed!")