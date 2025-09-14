# -*- coding: utf-8 -*-
"""
Simple comparison between Pure ANN and PINN models for VLE prediction.
"""

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def load_and_compare_results():
    """Load both models and compare their performance."""
    
    print("🔍 Loading Models and Comparing Results...")
    
    # Check if model files exist
    try:
        # Load ANN checkpoint info
        ann_checkpoint = torch.load('best_vle_nn.pth', weights_only=False)
        print("✓ Found Pure ANN checkpoint")
        
        # Load PINN checkpoint info  
        pinn_checkpoint = torch.load('best_vle_pinn_corrected.pth', weights_only=False)
        print("✓ Found PINN checkpoint")
        
    except Exception as e:
        print(f"❌ Error loading checkpoints: {e}")
        return
    
    # Extract metrics from checkpoints
    print("\n📊 TRAINING METRICS COMPARISON:")
    print("="*50)
    
    # Get training information
    ann_train_loss = ann_checkpoint.get('train_loss', 'N/A')
    ann_val_loss = ann_checkpoint.get('val_loss', 'N/A')
    ann_epoch = ann_checkpoint.get('epoch', 'N/A')
    
    pinn_train_loss = pinn_checkpoint.get('train_loss', 'N/A') 
    pinn_val_loss = pinn_checkpoint.get('val_loss', 'N/A')
    pinn_epoch = pinn_checkpoint.get('epoch', 'N/A')
    
    print(f"{'Metric':<20} {'Pure ANN':<15} {'PINN':<15}")
    print("-" * 50)
    print(f"{'Final Train Loss':<20} {ann_train_loss:<15} {pinn_train_loss:<15}")
    print(f"{'Final Val Loss':<20} {ann_val_loss:<15} {pinn_val_loss:<15}")
    print(f"{'Training Epochs':<20} {ann_epoch:<15} {pinn_epoch:<15}")
    
    # Load dataset for evaluation
    print("\n📈 LOADING TEST DATA FOR EVALUATION...")
    
    df = pd.read_csv('dataset2.csv')
    df_clean = df.iloc[:, [0, 1, 4, 6]].copy()
    df_clean.columns = ['x1', 'T_C', 'P_bar', 'y1']
    
    # Clean data
    df_clean = df_clean.dropna().drop_duplicates().astype(np.float32)
    df_clean = df_clean[
        (df_clean['x1'] >= 0) & (df_clean['x1'] <= 1) &
        (df_clean['y1'] >= 0) & (df_clean['y1'] <= 1) &
        (df_clean['T_C'] > 75) & (df_clean['T_C'] < 105) &
        (df_clean['P_bar'] > 0)
    ]
    
    print(f"✓ Loaded {len(df_clean)} data points")
    print(f"✓ Temperature range: {df_clean['T_C'].min():.1f}°C to {df_clean['T_C'].max():.1f}°C")
    print(f"✓ Pressure range: {df_clean['P_bar'].min():.3f} to {df_clean['P_bar'].max():.3f} bar")
    
    # Summary comparison
    print("\n🏆 QUICK PERFORMANCE COMPARISON:")
    print("="*50)
    
    if isinstance(ann_val_loss, (int, float)) and isinstance(pinn_val_loss, (int, float)):
        if ann_val_loss < pinn_val_loss:
            winner = "Pure ANN"
            improvement = ((pinn_val_loss - ann_val_loss) / pinn_val_loss) * 100
            print(f"🥇 WINNER: {winner}")
            print(f"📈 Pure ANN performs {improvement:.2f}% better than PINN")
        else:
            winner = "PINN" 
            improvement = ((ann_val_loss - pinn_val_loss) / ann_val_loss) * 100
            print(f"🥇 WINNER: {winner}")
            print(f"📈 PINN performs {improvement:.2f}% better than Pure ANN")
    else:
        print("⚠️  Cannot determine winner - incomplete training metrics")
    
    print(f"\n💡 ANALYSIS:")
    print(f"• Pure ANN: Data-driven approach, faster training")
    print(f"• PINN: Physics-informed, incorporates thermodynamic laws")
    print(f"• Both models use dataset2.csv with {len(df_clean)} VLE data points")
    
    # Dataset statistics
    print(f"\n📊 DATASET STATISTICS:")
    print(f"• Mean temperature: {df_clean['T_C'].mean():.1f}°C")
    print(f"• Mean pressure: {df_clean['P_bar'].mean():.3f} bar") 
    print(f"• Mean liquid composition (x1): {df_clean['x1'].mean():.3f}")
    print(f"• Mean vapor composition (y1): {df_clean['y1'].mean():.3f}")
    
    return {
        'ann_metrics': {'val_loss': ann_val_loss, 'train_loss': ann_train_loss, 'epochs': ann_epoch},
        'pinn_metrics': {'val_loss': pinn_val_loss, 'train_loss': pinn_train_loss, 'epochs': pinn_epoch},
        'dataset_size': len(df_clean),
        'winner': winner if 'winner' in locals() else 'Unknown'
    }

def create_simple_comparison_plot():
    """Create a simple comparison visualization."""
    try:
        # Load checkpoint data
        ann_checkpoint = torch.load('best_vle_nn.pth', weights_only=False)
        pinn_checkpoint = torch.load('best_vle_pinn_corrected.pth', weights_only=False)
        
        # Extract metrics
        ann_val = ann_checkpoint.get('val_loss', 0)
        pinn_val = pinn_checkpoint.get('val_loss', 0)
        ann_train = ann_checkpoint.get('train_loss', 0)
        pinn_train = pinn_checkpoint.get('train_loss', 0)
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Loss comparison
        models = ['Pure ANN', 'PINN']
        train_losses = [ann_train, pinn_train]
        val_losses = [ann_val, pinn_val]
        
        x = np.arange(len(models))
        width = 0.35
        
        ax1.bar(x - width/2, train_losses, width, label='Training Loss', alpha=0.8, color='skyblue')
        ax1.bar(x + width/2, val_losses, width, label='Validation Loss', alpha=0.8, color='orange')
        ax1.set_xlabel('Model Type')
        ax1.set_ylabel('Loss Value')
        ax1.set_title('Training vs Validation Loss')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models)
        ax1.legend()
        ax1.set_yscale('log')
        
        # Model comparison pie chart
        if ann_val < pinn_val:
            sizes = [1, 0]
            colors = ['lightblue', 'lightcoral']
            labels = ['Pure ANN (Winner)', 'PINN']
        else:
            sizes = [0, 1] 
            colors = ['lightblue', 'lightcoral']
            labels = ['Pure ANN', 'PINN (Winner)']
            
        ax2.pie([1, 1], labels=labels, colors=colors, autopct='', startangle=90)
        ax2.set_title('Performance Winner\n(Based on Validation Loss)')
        
        plt.tight_layout()
        plt.show()
        
        return True
        
    except Exception as e:
        print(f"⚠️  Could not create plots: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Starting Simple Model Comparison...")
    
    # Load and compare
    results = load_and_compare_results()
    
    # Create visualization
    print("\n📊 Creating comparison visualization...")
    plot_success = create_simple_comparison_plot()
    
    if plot_success:
        print("✅ Comparison completed with visualization!")
    else:
        print("✅ Comparison completed (text-based only)!")
    
    print(f"\n🎯 FINAL SUMMARY:")
    if results:
        print(f"Winner: {results.get('winner', 'Unknown')}")
        print(f"Dataset: {results.get('dataset_size', 'Unknown')} VLE data points")
        print(f"Both models successfully trained and saved!")
    else:
        print("Check training logs for more details.")