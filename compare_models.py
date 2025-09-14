# -*- coding: utf-8 -*-
"""
Comprehensive comparison between Pure ANN and Physics-Informed Neural Network (PINN)
for Vapor-Liquid Equilibrium (VLE) prediction.
"""

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time

# Import model classes (we'll recreate them here for standalone execution)
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

class VLE_NN(nn.Module):
    """Pure Neural Network for VLE prediction."""
    def __init__(self, input_dim=3, hidden_dims=[64, 64, 64], output_dim=1):
        super(VLE_NN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        output = self.network(x)
        y1 = torch.sigmoid(output)
        return y1

class VLE_PINN(nn.Module):
    """Physics-Informed Neural Network for VLE prediction."""
    def __init__(self, scaler_X):
        super(VLE_PINN, self).__init__()
        
        self.scaler_X = scaler_X
        
        self.layers = nn.Sequential(
            nn.Linear(3, 64),  
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)  
        )
    
    def forward(self, x_normalized):
        output = self.layers(x_normalized)
        y1 = torch.sigmoid(output)
        return y1
    
    def denormalize_inputs(self, x_normalized):
        x_numpy = x_normalized.detach().cpu().numpy()
        x_physical = self.scaler_X.inverse_transform(x_numpy)
        x_physical_tensor = torch.FloatTensor(x_physical).to(x_normalized.device)
        return x_physical_tensor
    
    def antoine_ethanol(self, T_celsius):
        A, B, C = 8.20417, 1642.89, 230.30
        log_P = A - B / (T_celsius + C)
        return torch.exp(log_P * np.log(10)) / 1000
    
    def antoine_water(self, T_celsius):
        A, B, C = 8.07131, 1730.63, 233.426
        log_P = A - B / (T_celsius + C)
        return torch.exp(log_P * np.log(10)) / 1000

def prepare_data():
    """Load and prepare the dataset."""
    df = pd.read_csv('dataset2.csv')
    df_clean = df.iloc[:, [0, 1, 4, 6]].copy()
    df_clean.columns = ['x1', 'T_C', 'P_bar', 'y1']
    
    df_clean = df_clean.dropna()
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.astype(np.float32)
    df_clean = df_clean[
        (df_clean['x1'] >= 0) & (df_clean['x1'] <= 1) &
        (df_clean['y1'] >= 0) & (df_clean['y1'] <= 1) &
        (df_clean['T_C'] > 75) & (df_clean['T_C'] < 105) &
        (df_clean['P_bar'] > 0)
    ]
    
    X = df_clean[['x1', 'T_C', 'P_bar']].values
    y = df_clean[['y1']].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    scaler_X = StandardScaler()
    X_train_norm = scaler_X.fit_transform(X_train)
    X_val_norm = scaler_X.transform(X_val)
    X_test_norm = scaler_X.transform(X_test)
    
    X_train_tensor = torch.FloatTensor(X_train_norm).to(device)
    X_val_tensor = torch.FloatTensor(X_val_norm).to(device)
    X_test_tensor = torch.FloatTensor(X_test_norm).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    y_val_tensor = torch.FloatTensor(y_val).to(device)
    y_test_tensor = torch.FloatTensor(y_test).to(device)
    
    return (X_train_tensor, X_val_tensor, X_test_tensor, 
            y_train_tensor, y_val_tensor, y_test_tensor, 
            scaler_X, X_test, y_test)

def load_trained_models():
    """Load the trained models from saved checkpoints."""
    # Prepare data to get scaler
    _, _, _, _, _, _, scaler_X, _, _ = prepare_data()
    
    # Load Pure ANN
    try:
        ann_checkpoint = torch.load('best_vle_nn.pth', weights_only=False)
        ann_model = VLE_NN().to(device)
        ann_model.load_state_dict(ann_checkpoint['model_state_dict'])
        ann_model.eval()
        print("✓ Loaded Pure ANN model")
        ann_scaler = ann_checkpoint.get('scaler_X', scaler_X)  # Use saved scaler if available
    except Exception as e:
        print(f"✗ Failed to load Pure ANN model: {e}")
        return None, None, None, None
    
    # Load PINN
    try:
        pinn_checkpoint = torch.load('best_vle_pinn_corrected.pth', weights_only=False)
        pinn_scaler = pinn_checkpoint.get('scaler', scaler_X)  # Use saved scaler
        pinn_model = VLE_PINN(pinn_scaler).to(device)
        pinn_model.load_state_dict(pinn_checkpoint['model_state_dict'])
        pinn_model.eval()
        print("✓ Loaded PINN model")
    except Exception as e:
        print(f"✗ Failed to load PINN model: {e}")
        return None, None, None, None
    
    return ann_model, pinn_model, ann_scaler, pinn_scaler

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate a single model and return metrics."""
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test)
        
        # Convert to numpy for sklearn metrics
        y_test_np = y_test.cpu().numpy().flatten()
        y_pred_np = y_pred.cpu().numpy().flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_test_np, y_pred_np)
        mae = mean_absolute_error(y_test_np, y_pred_np)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test_np, y_pred_np)
        
        # Additional metrics
        max_error = np.max(np.abs(y_pred_np - y_test_np))
        mean_relative_error = np.mean(np.abs((y_pred_np - y_test_np) / (y_test_np + 1e-8))) * 100
        
        metrics = {
            'model': model_name,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'max_error': max_error,
            'mean_relative_error': mean_relative_error,
            'predictions': y_pred_np,
            'targets': y_test_np
        }
        
        return metrics

def physics_validation(model, scaler_X, X_test_orig):
    """Validate physics consistency for PINN model."""
    if not hasattr(model, 'antoine_ethanol'):
        return None
    
    # Test Antoine equations at different temperatures
    T_range = np.linspace(78, 100, 10)
    physics_errors = []
    
    for T in T_range:
        T_tensor = torch.tensor([[T]]).to(device)
        P_eth = model.antoine_ethanol(T_tensor).item()
        P_wat = model.antoine_water(T_tensor).item()
        
        # Physics check: ethanol should have higher vapor pressure
        if P_eth <= P_wat:
            physics_errors.append(T)
    
    # Test VLE consistency on sample points
    sample_size = min(50, len(X_test_orig))
    sample_indices = np.random.choice(len(X_test_orig), sample_size, replace=False)
    X_sample = X_test_orig[sample_indices]
    
    vle_errors = []
    for i in range(sample_size):
        x1, T, P = X_sample[i]
        
        # Normalize input
        X_norm = scaler_X.transform([[x1, T, P]])
        X_tensor = torch.FloatTensor(X_norm).to(device)
        
        # Get prediction
        with torch.no_grad():
            y1_pred = model(X_tensor).item()
        
        # Physics check: y1 should be between 0 and 1
        if y1_pred < 0 or y1_pred > 1:
            vle_errors.append(i)
    
    return {
        'antoine_violations': len(physics_errors),
        'vle_violations': len(vle_errors),
        'physics_score': 1.0 - (len(physics_errors) + len(vle_errors)) / (len(T_range) + sample_size)
    }

def create_comparison_plots(ann_metrics, pinn_metrics):
    """Create comprehensive comparison plots."""
    fig = plt.figure(figsize=(15, 12))
    
    # 1. Performance Metrics Comparison
    plt.subplot(2, 3, 1)
    metrics_names = ['MSE', 'MAE', 'RMSE', 'Max Error']
    ann_values = [ann_metrics['mse'], ann_metrics['mae'], ann_metrics['rmse'], ann_metrics['max_error']]
    pinn_values = [pinn_metrics['mse'], pinn_metrics['mae'], pinn_metrics['rmse'], pinn_metrics['max_error']]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    plt.bar(x - width/2, ann_values, width, label='Pure ANN', alpha=0.8, color='blue')
    plt.bar(x + width/2, pinn_values, width, label='PINN', alpha=0.8, color='red')
    plt.xlabel('Metrics')
    plt.ylabel('Error Values')
    plt.title('Performance Metrics Comparison')
    plt.xticks(x, metrics_names, rotation=45)
    plt.legend()
    plt.yscale('log')
    
    # 2. R² Comparison
    plt.subplot(2, 3, 2)
    r2_values = [ann_metrics['r2'], pinn_metrics['r2']]
    colors = ['blue', 'red']
    bars = plt.bar(['Pure ANN', 'PINN'], r2_values, color=colors, alpha=0.8)
    plt.ylabel('R² Score')
    plt.title('R² Score Comparison')
    plt.ylim(0.95, 1.0)
    
    # Add value labels on bars
    for bar, value in zip(bars, r2_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{value:.6f}', ha='center', va='bottom')
    
    # 3. Parity Plot - ANN
    plt.subplot(2, 3, 3)
    plt.scatter(ann_metrics['targets'], ann_metrics['predictions'], alpha=0.6, s=20, color='blue')
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    plt.xlabel('True y1')
    plt.ylabel('Predicted y1')
    plt.title('Parity Plot: Pure ANN')
    plt.legend()
    plt.axis('equal')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # 4. Parity Plot - PINN
    plt.subplot(2, 3, 4)
    plt.scatter(pinn_metrics['targets'], pinn_metrics['predictions'], alpha=0.6, s=20, color='red')
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    plt.xlabel('True y1')
    plt.ylabel('Predicted y1')
    plt.title('Parity Plot: PINN')
    plt.legend()
    plt.axis('equal')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # 5. Residual Analysis
    plt.subplot(2, 3, 5)
    ann_residuals = ann_metrics['predictions'] - ann_metrics['targets']
    pinn_residuals = pinn_metrics['predictions'] - pinn_metrics['targets']
    
    plt.scatter(ann_metrics['predictions'], ann_residuals, alpha=0.6, s=15, color='blue', label='Pure ANN')
    plt.scatter(pinn_metrics['predictions'], pinn_residuals, alpha=0.6, s=15, color='red', label='PINN')
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.8)
    plt.xlabel('Predicted y1')
    plt.ylabel('Residuals (Pred - True)')
    plt.title('Residual Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. Error Distribution
    plt.subplot(2, 3, 6)
    plt.hist(np.abs(ann_residuals), bins=30, alpha=0.7, color='blue', label='Pure ANN', density=True)
    plt.hist(np.abs(pinn_residuals), bins=30, alpha=0.7, color='red', label='PINN', density=True)
    plt.xlabel('Absolute Error')
    plt.ylabel('Density')
    plt.title('Error Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def print_detailed_comparison(ann_metrics, pinn_metrics, ann_physics=None, pinn_physics=None):
    """Print detailed comparison results."""
    print("\n" + "="*60)
    print("COMPREHENSIVE MODEL COMPARISON REPORT")
    print("="*60)
    
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"{'Metric':<20} {'Pure ANN':<15} {'PINN':<15} {'Winner':<10}")
    print("-" * 60)
    
    metrics_to_compare = [
        ('MSE', 'mse', 'lower'),
        ('MAE', 'mae', 'lower'),
        ('RMSE', 'rmse', 'lower'),
        ('R²', 'r2', 'higher'),
        ('Max Error', 'max_error', 'lower'),
        ('Mean Rel Error (%)', 'mean_relative_error', 'lower')
    ]
    
    ann_wins = 0
    pinn_wins = 0
    
    for name, key, direction in metrics_to_compare:
        ann_val = ann_metrics[key]
        pinn_val = pinn_metrics[key]
        
        if direction == 'lower':
            winner = 'ANN' if ann_val < pinn_val else 'PINN'
            if ann_val < pinn_val:
                ann_wins += 1
            else:
                pinn_wins += 1
        else:  # higher is better
            winner = 'ANN' if ann_val > pinn_val else 'PINN'
            if ann_val > pinn_val:
                ann_wins += 1
            else:
                pinn_wins += 1
        
        print(f"{name:<20} {ann_val:<15.6f} {pinn_val:<15.6f} {winner:<10}")
    
    print(f"\n🏆 OVERALL WINNER: {'Pure ANN' if ann_wins > pinn_wins else 'PINN'}")
    print(f"   ANN wins: {ann_wins}/{len(metrics_to_compare)}")
    print(f"   PINN wins: {pinn_wins}/{len(metrics_to_compare)}")
    
    if pinn_physics:
        print(f"\n🔬 PHYSICS VALIDATION (PINN only):")
        print(f"   Antoine violations: {pinn_physics['antoine_violations']}/10")
        print(f"   VLE violations: {pinn_physics['vle_violations']}/50")
        print(f"   Physics score: {pinn_physics['physics_score']:.3f}")
    
    print(f"\n💾 MODEL COMPLEXITY:")
    print(f"   Pure ANN: Standard neural network (data-driven only)")
    print(f"   PINN: Physics-informed network (data + thermodynamic constraints)")
    
    # Improvement analysis
    mse_improvement = (ann_metrics['mse'] - pinn_metrics['mse']) / ann_metrics['mse'] * 100
    mae_improvement = (ann_metrics['mae'] - pinn_metrics['mae']) / ann_metrics['mae'] * 100
    
    print(f"\n📈 PINN vs ANN IMPROVEMENTS:")
    print(f"   MSE improvement: {mse_improvement:+.2f}%")
    print(f"   MAE improvement: {mae_improvement:+.2f}%")

def main():
    """Main comparison function."""
    print("🚀 Starting Comprehensive Model Comparison...")
    print(f"Using device: {device}")
    
    # Load data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler_X, X_test_orig, y_test_orig = prepare_data()
    print(f"✓ Loaded dataset: {len(X_test)} test samples")
    
    # Load trained models
    models_result = load_trained_models()
    if len(models_result) != 4 or models_result[0] is None:
        print("❌ Failed to load models. Please train them first.")
        return
    
    ann_model, pinn_model, ann_scaler, pinn_scaler = models_result
    
    # Evaluate models
    print("\n📊 Evaluating models...")
    ann_metrics = evaluate_model(ann_model, X_test, y_test, "Pure ANN")
    pinn_metrics = evaluate_model(pinn_model, X_test, y_test, "PINN")
    
    # Physics validation for PINN
    print("🔬 Validating physics constraints...")
    pinn_physics = physics_validation(pinn_model, pinn_scaler, X_test_orig)
    
    # Create comparison plots
    print("📈 Creating comparison plots...")
    create_comparison_plots(ann_metrics, pinn_metrics)
    
    # Print detailed results
    print_detailed_comparison(ann_metrics, pinn_metrics, None, pinn_physics)
    
    print("\n✅ Comparison completed successfully!")

if __name__ == "__main__":
    main()