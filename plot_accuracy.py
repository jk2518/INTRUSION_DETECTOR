import matplotlib.pyplot as plt
import seaborn as sns
import os

def plot_accuracies():
    models = ['Random Forest', 'Linear SVM', 'LSTM']
    accuracies = [99.998, 99.518, 99.437]

    plt.figure(figsize=(8, 6))
    
    # Create the bar chart
    sns.set_theme(style="whitegrid")
    ax = sns.barplot(x=models, y=accuracies, palette=["#2ca02c", "#ff7f0e", "#1f77b4"])
    
    # Add titles and labels
    plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
    plt.ylim(98.5, 100.5)  # Zoom in to make differences visible
    plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    plt.xlabel('Model', fontsize=12, fontweight='bold')
    
    # Add values on top of bars
    for i, v in enumerate(accuracies):
        ax.text(i, v + 0.05, f"{v}%", ha='center', fontweight='bold', fontsize=12)

    output_dir = "eda_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    save_path = os.path.join(output_dir, "model_comparison.png")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Graph saved to {save_path}")

if __name__ == "__main__":
    plot_accuracies()
