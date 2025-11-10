# Author: Sebastian Pineda Arango
#         Hadi S. Jomaa
#         Martin Wistuba
#         Josif Grabocka
# original code in: https://github.com/machinelearningnuremberg/HPO-B/blob/main/benchmark_plot.py
# License: MIT license

# This is a modification of the original code to visualize the results of HPO-B benchmark, with some bugs fixed

import sys
import os
import matplotlib.pyplot as plt
import json
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

# 修改导入路径 - 修正模块导入问题
current_dir = os.path.dirname(os.path.abspath(__file__))
hpo_b_dir = os.path.join(current_dir, "HPO-B")
sys.path.append(hpo_b_dir)  # 添加HPO-B目录到搜索路径

try:
    from hpob_handler import HPOBHandler
except ImportError:
    print(f"尝试从 {hpo_b_dir} 导入 hpob_handler 失败")
    print(f"目录内容: {os.listdir(hpo_b_dir) if os.path.exists(hpo_b_dir) else '目录不存在'}")
    
    # 尝试其他可能的位置
    for subdir in ["methods", "benchmarks", ""]:
        check_path = os.path.join(hpo_b_dir, subdir)
        if os.path.exists(check_path):
            print(f"检查 {check_path}: {os.listdir(check_path)}")
    
    raise


class BenchmarkPlotter:

    def __init__(self, experiments=None, seeds = None, draw_std=True, draw_per_space=True, n_trials = 100, 
                    name="benchmark_plot", output_path="plots/", 
                    results_path = "results/", data_path = "data/"):
        
        super(BenchmarkPlotter, self).__init__()

        assert experiments is not None, "Provide the name of the experiments to plot"
        assert n_trials<101,"The maximum value for max_bo_iters is 101" 

        self.experiments = experiments
        self.seeds = seeds if seeds is not None else ["test0", "test1", "test2", "test3", "test4"]
        self.draw_std = draw_std
        self.draw_per_space = draw_per_space
        self.path = output_path
        self.name = name
        self.results_path = results_path
        self.data_path = data_path
        self.n_trials = n_trials + 1

        # 确保输出目录存在
        os.makedirs(output_path, exist_ok=True)

        self.load_results()

        try:
            with open(data_path+"meta-test-tasks-per-space.json", "r") as f:
                self.task_list_per_space = json.load(f) 
        except FileNotFoundError:
            print(f"错误: 找不到文件 {data_path}meta-test-tasks-per-space.json")
            print(f"当前目录: {os.getcwd()}")
            print(f"data_path: {data_path}")
            raise

        self.search_spaces = list(self.task_list_per_space.keys())

    def plot(self):
        self.generate_rank_and_regret()
        self.generate_plots_per_search_space( name= self.name+"_per_space")
        self.generate_aggregated_plots(name= self.name+"_aggregated")

    def make_rank_and_regret_plot(self, rank_list, regret_list, axis_rank, axis_regret, title=""):
        rank = np.array(rank_list)
        regret = np.array(regret_list)
        sample_size, n_experiments, n_bo_iters = rank.shape

        rank_mean = np.nanmean(rank,axis=0)
        regret_mean = np.nanmean(regret,axis=0)
        rank_std = np.nanstd(rank,axis=0)
        regret_std = np.nanstd(regret,axis=0)
        ci_factor = 1.96/np.sqrt(sample_size)

        self.plots_on_axis(axis_rank, rank_mean, rank_std, ci_factor, title, "Average Rank", self.draw_std)
        self.plots_on_axis(axis_regret, regret_mean, regret_std, ci_factor, title, "Average Regret",  self.draw_std, scale="log")

    def load_results(self):
        self.results = {}

        for experiment in self.experiments:
            try:
                with open(self.results_path+experiment+".json") as f:
                    temp_data = json.load(f)
                self.results[experiment] =  temp_data
                print(f"成功加载 {experiment} 的结果")
            except FileNotFoundError:
                print(f"警告: 找不到文件 {self.results_path}{experiment}.json")
                # 创建空结果，避免后续出错
                self.results[experiment] = {}
            except json.JSONDecodeError:
                print(f"警告: 无法解析 {self.results_path}{experiment}.json，可能是空文件或格式错误")
                self.results[experiment] = {}
        
        return self.results

    def plots_on_axis(self, axis, mean, std, ci_factor, title="", y_label="Average Rank", draw_std=False, scale = "linear"):
        for k in range(mean.shape[0]):
            x = mean[k,:]
            axis.plot(x, linewidth=5, label=self.experiments[k])

            if draw_std:
                x_std = std[k,:]*ci_factor*0.5
                ci1 = x-x_std
                ci2 = x+x_std
                axis.fill_between( np.arange(x.shape[0]), ci1, ci2, alpha=.1)

        axis.set_yscale(scale)
        axis.set_title(title, fontsize=38)
        axis.set_xlabel("Number of trials", fontsize=38)
        axis.set_ylabel(y_label, fontsize=38)
        axis.tick_params(axis="x", labelsize=38)
        axis.tick_params(axis="y", labelsize=38)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))

    def generate_rank_and_regret(self):
        self.rank_per_space = {}
        self.regret_per_space = {}
        self.all_ranks = []
        self.all_regrets = []

        for _, search_space in enumerate(self.search_spaces):
            results_data = {}
            for experiment in self.experiments:
                results_data[experiment] = {}
            self.rank_per_space[search_space] = []
            self.regret_per_space[search_space] = []

            for task in self.task_list_per_space[search_space]:
                for seed in self.seeds:
                    task_seed_results = []
                    complete_results_task_seed =  True

                    for experiment in self.experiments:
                        try:
                            # 检查是否有此实验的结果
                            if (search_space not in self.results[experiment] or 
                                task not in self.results[experiment][search_space] or 
                                seed not in self.results[experiment][search_space][task]):
                                complete_results_task_seed = False
                                print(f"Missing data: {experiment}/{search_space}/{task}/{seed}")
                                break
                                
                            regret = [1-x for x in self.results[experiment][search_space][task][seed]]
                            
                            assert len(regret) >= self.n_trials, f"The task {task} should have length {self.n_trials} in experiment {experiment} for space {search_space} and seed {seed}"
                            regret = regret[:self.n_trials]
                            
                            task_seed_results.append(regret)
                        except Exception as e:
                            complete_results_task_seed = False
                            print(e)
                            print(f"The task {task} was probably not found for experiment {experiment}, search space {search_space} and seed {seed}")
                    
                    if complete_results_task_seed and task_seed_results:
                        rank_df = pd.DataFrame(1-np.array(task_seed_results).round(8)).rank(axis=0, ascending=False)
                        self.rank_per_space[search_space].append(rank_df.to_numpy().tolist())
                        self.regret_per_space[search_space].append(task_seed_results)
            
            if self.rank_per_space[search_space]:
                self.all_ranks.extend(self.rank_per_space[search_space])
                self.all_regrets.extend(self.regret_per_space[search_space])
            else:
                print(f"No valid results for search space {search_space}")

        return self.rank_per_space, self.regret_per_space, self.all_ranks, self.all_regrets

    def generate_plots_per_search_space(self, name = None, path = None):
        name = name if name is not None else self.name
        path = path if path is not None else self.path

        # 确定有数据的搜索空间数量
        valid_spaces = [s for s in self.search_spaces if len(self.rank_per_space.get(s, [])) > 0]
        n_spaces = len(valid_spaces)
        
        if n_spaces == 0:
            print("没有足够的数据来生成搜索空间图表")
            return
            
        # 计算行列数
        n_cols = min(4, n_spaces)
        n_rows = (n_spaces + n_cols - 1) // n_cols

        fig, axis_rank = plt.subplots(n_rows, n_cols, figsize=(10*n_cols, 8*n_rows))
        fig2, axis_regret = plt.subplots(n_rows, n_cols, figsize=(10*n_cols, 8*n_rows))
        
        # 确保axis_rank和axis_regret是二维数组
        if n_rows == 1 and n_cols == 1:
            axis_rank = np.array([[axis_rank]])
            axis_regret = np.array([[axis_regret]])
        elif n_rows == 1:
            axis_rank = np.array([axis_rank])
            axis_regret = np.array([axis_regret])
        elif n_cols == 1:
            axis_rank = np.array([[ax] for ax in axis_rank])
            axis_regret = np.array([[ax] for ax in axis_regret])

        # 绘制图表
        plot_idx = 0
        for search_space in valid_spaces:
            row_idx = plot_idx // n_cols
            col_idx = plot_idx % n_cols
            
            self.make_rank_and_regret_plot(
                self.rank_per_space[search_space], 
                self.regret_per_space[search_space], 
                axis_rank[row_idx, col_idx], 
                axis_regret[row_idx, col_idx], 
                title = "Search space No. " + search_space
            )
            plot_idx += 1

        # 添加图例
        handles, labels = axis_rank[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=min(5, len(self.experiments)), 
                  bbox_to_anchor=(0.55, -0.05), fontsize=24)

        handles, labels = axis_regret[0, 0].get_legend_handles_labels()
        fig2.legend(handles, labels, loc='lower center', ncol=min(5, len(self.experiments)), 
                   bbox_to_anchor=(0.55, -0.05), fontsize=24)

        fig.subplots_adjust(wspace=0.4, hspace=0.4)    
        fig2.subplots_adjust(wspace=0.4, hspace=0.4)

        plt.tight_layout()            
        
        # 保存图表
        fig.savefig(path+name+"_rank.png", bbox_inches="tight")
        fig2.savefig(path+name+"_regret.png", bbox_inches="tight")
        
        print(f"已保存搜索空间图表到 {path}{name}_rank.png 和 {path}{name}_regret.png")

    def generate_aggregated_plots(self, name = None, path = None):
        name = name if name is not None else self.name
        path = path if path is not None else self.path

        if not self.all_ranks or not self.all_regrets:
            print("没有足够的数据来生成聚合图表")
            return

        fig, ax = plt.subplots(1, 2, figsize=(20, 10))
        self.make_rank_and_regret_plot(self.all_ranks, self.all_regrets, ax[0], ax[1], title = "")

        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, -0.15), 
                  ncol=min(5, len(self.experiments)), fontsize=24)
        
        plt.tight_layout()
        fig.savefig(path+name+".png", bbox_inches="tight")
        print(f"已保存聚合图表到 {path}{name}.png")


# 不使用HPOBHandler类的部分
if __name__=="__main__":
    # 使用绝对路径确保找到文件
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    
    data_path = os.path.join(current_dir, "HPO-B/hpob-data/")
    results_path = os.path.join(current_dir, "HPO-B/results/")
    output_path = os.path.join(current_dir, "HPO-B/plots/")
    
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)
    
    # 打印路径信息，帮助调试
    print(f"当前目录: {os.getcwd()}")
    print(f"数据路径: {data_path}")
    print(f"结果路径: {results_path}")
    print(f"输出路径: {output_path}")
    
    # 检查目录和文件是否存在
    print(f"数据目录存在: {os.path.exists(data_path)}")
    if os.path.exists(data_path):
        print(f"数据目录内容: {os.listdir(data_path)}")
    
    print(f"结果目录存在: {os.path.exists(results_path)}")
    if os.path.exists(results_path):
        print(f"结果目录内容: {os.listdir(results_path)}")
    
    name = "malibo_comparison"
    # 只包含您实际生成的JSON文件的实验
    # 如果某些JSON不存在，可以从这个列表中移除
    experiments = ["MALIBO", "MALIBO-DRO", "MALIBO-DRO-KDPP"]
    
    try:
        benchmark_plotter = BenchmarkPlotter(
            experiments=experiments, 
            name=name,
            results_path=results_path, 
            output_path=output_path, 
            data_path=data_path,
            seeds=["test0"]  # 只使用test0种子简化比较
        )
        
        benchmark_plotter.plot()
        print("绘图完成!")
    except Exception as e:
        print(f"绘图过程中出错: {e}")