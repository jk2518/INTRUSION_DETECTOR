import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def main():
    # Metrics
    models = ['IEEE Paper (ACLR)', 'Our Model (LSTM)']
    accuracy = [99.10, 99.43]
    f1_score = [99.40, 99.40]

    x = np.arange(len(models))
    width = 0.35

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))

    rects1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)', color='#ff7f0e')
    rects2 = ax.bar(x + width/2, f1_score, width, label='F1-Score (%)', color='#1f77b4')

    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Performance Comparison: IEEE ACLR vs Our LSTM', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=12, fontweight='bold')
    ax.legend()
    ax.set_ylim(95, 100) # Zoom in to see the difference

    # Add text labels on bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.2f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    plt.tight_layout()
    output_path = r"C:\Users\DELL\.gemini\antigravity\brain\593883b7-49d2-4af1-985b-bb2a7b384436\ieee_comparison.png"
    plt.savefig(output_path, dpi=300)
    print(f"Graph saved to {output_path}")

if __name__ == '__main__':
    main()
