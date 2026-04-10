import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def main():
    # Create output directory
    if not os.path.exists('outputs/metrics'):
        os.makedirs('outputs/metrics')
        print("📁 Created 'outputs/metrics' directory.")

    # Your exact logged data
    models = ['Baseline (LR)', 'SMOTE (LR)', 'Class Weights (RF)', 'Tuned Threshold (0.4)']
    
    metrics_data = {
        'Accuracy': [0.9401, 0.7479, 0.9300, 0.9155],
        'Precision': [0.0000, 0.1280, 0.1690, 0.1798],
        'Recall': [0.0000, 0.5523, 0.0433, 0.1155],
        'F1-Score': [0.0000, 0.2079, 0.0690, 0.1407],
        'ROC-AUC': [0.7675, 0.7593, 0.7636, 0.7636]
    }

    # Color palette for consistency
    colors = ['#e63946', '#2a9d8f', '#457b9d', '#1d3557']

    # Generate a separate plot for each metric
    for metric_name, values in metrics_data.items():
        plt.figure(figsize=(8, 5))
        
        # Create barplot
        bars = plt.bar(models, values, color=colors, edgecolor='black', alpha=0.8)
        
        # Add values on top of bars
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, 
                     f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')

        plt.title(f'Model Comparison: {metric_name}', fontsize=14, fontweight='bold')
        plt.ylabel(f'{metric_name} Score', fontsize=12)
        plt.ylim(0, 1.05) # Keep scale consistent from 0 to 1
        
        # Clean up x-axis labels
        plt.xticks(rotation=15, ha='right', fontsize=11)
        
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # Save plot
        filename = f"outputs/metrics/comparison_{metric_name.lower().replace('-', '_')}.png"
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"✅ Saved {filename}")

    print("🎉 All 5 metric comparison plots generated successfully!")

if __name__ == "__main__":
    main()