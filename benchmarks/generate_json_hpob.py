# This is a modification of the original code to visualize the results of HPO-B benchmark
# Modified to handle multiple experiments: MALIBO, MALIBO-DRO, and MALIBO-DRO-KDPP

import json
import pandas as pd
import os
from pathlib import Path

# Define the list of experiments to be processed
experiments = ["MALIBO", "MALIBO-DRO", "MALIBO-DRO-KDPP"]
seeds = ["test0", "test1", "test2", "test3", "test4"]

# Use absolute paths to ensure finding the correct directory
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_path = os.path.join(base_dir, "results", "hpob")
output_path = os.path.join(base_dir, "benchmarks", "HPO-B", "results")

# Print actual paths to help with debugging
print(f"Base directory: {base_dir}")
print(f"Results directory: {results_path}")
print(f"Output directory: {output_path}")

# Ensure output directory exists
os.makedirs(output_path, exist_ok=True)

# Process each experiment
for experiment_id in experiments:
    print(f"Processing experiment: {experiment_id}")
    results = {}
    
    # List contents of results_path directory to help with debugging
    print(f"Contents in {results_path}:")
    if os.path.exists(results_path):
        print(os.listdir(results_path))
    else:
        print("Results directory does not exist!")
    
    for seed in seeds:
        seed_path = os.path.join(results_path, seed)
        
        # List contents of seed_path directory to help with debugging
        print(f"Contents in {seed_path}:")
        if os.path.exists(seed_path):
            print(os.listdir(seed_path))
        else:
            print(f"Seed directory {seed_path} does not exist!")
            continue
            
        exp_path = os.path.join(seed_path, experiment_id)
        
        # Check if the experiment directory under this seed exists
        if not os.path.exists(exp_path):
            print(f"Warning: Directory {exp_path} does not exist, skipping.")
            continue
            
        # Get the list of search spaces
        try:
            space_list = os.listdir(exp_path)
            print(f"Search spaces found in {exp_path}: {space_list}")
        except Exception as e:
            print(f"Error: Unable to list contents in {exp_path}: {e}")
            continue
        
        for space in space_list:
            # Skip non-directory files
            space_dir = os.path.join(exp_path, space)
            if not os.path.isdir(space_dir):
                continue
                
            if space not in results.keys():
                results[space] = {}
            
            try:
                files = os.listdir(space_dir)
            except Exception as e:
                print(f"Error: Unable to list contents in {space_dir}: {e}")
                continue
            
            for file in files:
                # Only process regret files, skip optimization time and configuration files
                if "_opt_time" in file or "_config" in file:
                    continue
                    
                # Ensure it's a CSV file
                if not file.endswith('.csv'):
                    continue
                    
                file_path = os.path.join(space_dir, file)
                try:
                    data = pd.read_csv(file_path)
                    task = file.split(".")[0]  # Remove .csv extension
                    
                    if task not in results[space].keys():
                        results[space][task] = {}
                    
                    # Extract regret values
                    temp_results = data.regret.values.tolist()
                    
                    # If length is less than 101, pad to 101
                    temp_results += [0] * (101 - len(temp_results))
                    
                    # Convert regret to accuracy (1-regret)
                    temp_results = [1-x for x in temp_results]
                    
                    # Store results
                    results[space][task][seed] = temp_results
                    print(f"  Processing: {space} - {task} - {seed} - Found {len(temp_results)} evaluation points")
                    
                except Exception as e:
                    print(f"Error: Error processing file {file_path}: {e}")
    
    # Save results as JSON file
    output_file = os.path.join(output_path, f"{experiment_id}.json")
    try:
        with open(output_file, "w") as f:
            json.dump(results, f)
        print(f"Saved results for experiment {experiment_id} to {output_file}")
    except Exception as e:
        print(f"Error: Unable to save results for {experiment_id}: {e}")
    
    print(f"Completed processing experiment: {experiment_id}")
    print("-" * 50)

print("All experiments processing completed!")