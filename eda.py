import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(show: bool = False):
    data_path = "real_training_data.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Please ensure the dataset is present.")
        return

    print(f"Loading dataset from {data_path} for EDA (this might take a moment)...")
    try:
        df = pd.read_csv(data_path)
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return

    print("Generating EDA visualizations...")
    output_dir = "eda_plots"
    if not show:
        os.makedirs(output_dir, exist_ok=True)

    # Basic summary
    summary = df.describe(include='all')
    if show:
        print("\nSummary statistics:\n", summary)
        print("\nColumn dtypes:\n", df.dtypes)
    else:
        summary.to_csv(os.path.join(output_dir, 'summary_stats.csv'))
        with open(os.path.join(output_dir, 'column_overview.txt'), 'w') as f:
            f.write(f"Rows: {len(df)}\nColumns: {len(df.columns)}\n\n")
            f.write("Column dtypes:\n")
            f.write(str(df.dtypes))

    # 1. Class Distribution
    if 'is_intrusion' in df.columns:
        print("Plotting Class Distribution...")
        plt.figure(figsize=(8, 6))
        sns.countplot(x='is_intrusion', data=df, palette='Set2')
        plt.title('Network Traffic Class Distribution\n(0: Normal, 1: Intrusion)')
        plt.xlabel('Class')
        plt.ylabel('Number of Connections')
        plt.tight_layout()
        if show:
            plt.show()
            plt.close()
        else:
            plt.savefig(os.path.join(output_dir, '1_class_distribution.png'))
            plt.close()

        # Correlations with target
        print("Computing correlations with target...")
        numeric_df = df.select_dtypes(include=[np.number]).copy()
        if 'is_intrusion' in numeric_df.columns:
            correlations = numeric_df.corr()['is_intrusion'].abs().sort_values(ascending=False)
            if show:
                print('\nTop feature correlations:\n', correlations.head(20))
            else:
                correlations.to_csv(os.path.join(output_dir, 'feature_correlations.csv'))
            top_features = correlations.index[1:16]

            # Heatmap for top features
            plt.figure(figsize=(14, 12))
            sns.heatmap(numeric_df[top_features].corr(), annot=True, fmt=".2f", cmap='coolwarm', linewidths=0.5)
            plt.title('Correlation Heatmap of Top 15 Features')
            plt.tight_layout()
            if show:
                plt.show()
                plt.close()
            else:
                plt.savefig(os.path.join(output_dir, '2_correlation_heatmap.png'))
                plt.close()

            # Boxplots for top 4 features vs Class
            print("Plotting Feature Boxplots...")
            top_4 = list(correlations.index[1:5])
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            axes = axes.flatten()
            for i, col in enumerate(top_4):
                sns.boxplot(x='is_intrusion', y=col, data=df, ax=axes[i], palette='Set2')
                axes[i].set_title(f'Distribution of {col} by Class')
            plt.tight_layout()
            if show:
                plt.show()
                plt.close()
            else:
                plt.savefig(os.path.join(output_dir, '3_feature_boxplots.png'))
                plt.close()

            # Histograms for top 10 numeric features
            print("Plotting histograms for top features...")
            top_hist = list(correlations.index[1:11])
            for col in top_hist:
                plt.figure(figsize=(8, 4))
                sns.histplot(data=df, x=col, kde=True)
                plt.title(f'Distribution of {col}')
                plt.tight_layout()
                safe_name = col.replace('/', '_').replace(' ', '_')
                if show:
                    plt.show()
                    plt.close()
                else:
                    plt.savefig(os.path.join(output_dir, f'hist_{safe_name}.png'))
                    plt.close()

            # Pairplot (small sample)
            sample_n = min(500, len(df))
            try:
                pair = sns.pairplot(df.sample(sample_n)[['is_intrusion'] + list(top_4)], hue='is_intrusion', plot_kws={'alpha': 0.6})
                if show:
                    plt.show()
                    plt.close()
                else:
                    pair.fig.savefig(os.path.join(output_dir, 'pairplot_top4.png'))
                    plt.close()
            except Exception:
                # Pairplot sometimes fails on mixed dtypes or small samples
                pass
        else:
            print("No numeric columns found to compute correlations.")
    else:
        print("Target column 'is_intrusion' not found. Running generic EDA...")
        # Generic histograms for numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        for col in numeric_df.columns[:12]:
            plt.figure(figsize=(8, 4))
            sns.histplot(numeric_df[col].dropna(), kde=True)
            plt.title(f'Distribution of {col}')
            plt.tight_layout()
            if show:
                plt.show()
                plt.close()
            else:
                plt.savefig(os.path.join(output_dir, f'hist_{col}.png'))
                plt.close()

    if show:
        print("\nEDA Complete! Plots were displayed interactively.")
    else:
        print("\nEDA Complete! Graphs and summaries are in the 'eda_plots' folder.")


def _parse_args():
    p = argparse.ArgumentParser(description='Run EDA for the CIC-IDS dataset')
    p.add_argument('--show', action='store_true', help='Display plots interactively instead of saving them')
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_eda(show=args.show)
