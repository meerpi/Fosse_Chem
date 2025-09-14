# -*- coding: utf-8 -*-
"""
Corrected Physics-Informed Neural Network for Vapor-Liquid Equilibrium (VLE).
Key Fix: Physics equations now use original physical units, not normalized values.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Check for CUDA device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class VLE_PINN(nn.Module):
    """
    Physics-Informed Neural Network for Vapor-Liquid Equilibrium (VLE).
    CORRECTED: Physics equations use original units, NN uses normalized inputs.
    """
    def __init__(self, scaler_X):
        super(VLE_PINN, self).__init__()
        
        # Store scaler to denormalize inputs for physics calculations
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
        """Forward pass using normalized inputs for the neural network."""
        output = self.layers(x_normalized)
        y1 = torch.sigmoid(output)  # Enforce mole fraction bounds (0, 1)
        return y1
    
    def denormalize_inputs(self, x_normalized):
        """Convert normalized inputs back to physical units for physics calculations."""
        # Convert to numpy for sklearn scaler, then back to tensor
        x_numpy = x_normalized.detach().cpu().numpy()
        x_physical = self.scaler_X.inverse_transform(x_numpy)
        x_physical_tensor = torch.FloatTensor(x_physical).to(x_normalized.device)
        return x_physical_tensor
    
    def antoine_ethanol(self, T_celsius):
        """Antoine equation for ethanol saturation pressure (input: °C, output: bar)"""
        A, B, C = 8.20417, 1642.89, 230.30
        log_P = A - B / (T_celsius + C)
        return torch.exp(log_P * np.log(10)) / 1000  # Convert from Pa to bar
    
    def antoine_water(self, T_celsius):
        """Antoine equation for water saturation pressure (input: °C, output: bar)"""
        A, B, C = 8.07131, 1730.63, 233.426
        log_P = A - B / (T_celsius + C)
        return torch.exp(log_P * np.log(10)) / 1000  # Convert from Pa to bar
    
    def physics_loss(self, x_normalized, y1_data=None, compute_gradients=True):
        """
        Compute physics-informed loss using ORIGINAL physical units.
        
        Args:
            x_normalized: Normalized inputs [x1_norm, T_norm, P_norm]
            y1_data: Target y1 values (if available)
            compute_gradients: Whether to compute gradients for azeotrope constraint
        """
        # ============ CRITICAL FIX ============
        # Denormalize inputs to get physical values for thermodynamic equations
        x_physical = self.denormalize_inputs(x_normalized)
        
        # Extract physical values (original units)
        x1_phys = x_physical[:, 0:1]  # Mole fraction (dimensionless)
        T_phys = x_physical[:, 1:2]   # Temperature in °C
        P_phys = x_physical[:, 2:3]   # Pressure in bar
        
        # Ensure gradients are enabled if needed
        if compute_gradients:
            x1_phys = x1_phys.clone().detach().requires_grad_(True)
            # Re-normalize x1 for gradient computation
            x1_norm_for_grad = (x1_phys - self.scaler_X.mean_[0]) / self.scaler_X.scale_[0]
            T_norm_for_grad = (T_phys - self.scaler_X.mean_[1]) / self.scaler_X.scale_[1]
            P_norm_for_grad = (P_phys - self.scaler_X.mean_[2]) / self.scaler_X.scale_[2]
            x_normalized_for_grad = torch.cat([x1_norm_for_grad, T_norm_for_grad, P_norm_for_grad], dim=1)
            y1_pred = self.forward(x_normalized_for_grad)
        else:
            y1_pred = self.forward(x_normalized)
        
        x2_phys = 1.0 - x1_phys
        y2_pred = 1.0 - y1_pred
        
        # ============ PHYSICS EQUATIONS (using physical units) ============
        
        # 1. VLE Equilibrium (Modified Raoult's Law with physical units)
        P1_sat = self.antoine_ethanol(T_phys)  # bar
        P2_sat = self.antoine_water(T_phys)    # bar
        
        # Ideal VLE relationships (assuming activity coefficients = 1)
        y1_ideal = x1_phys * P1_sat / P_phys
        y2_ideal = x2_phys * P2_sat / P_phys
        
        # VLE residuals
        vle_residual_1 = torch.abs(y1_pred - y1_ideal)
        vle_residual_2 = torch.abs(y2_pred - y2_ideal)
        
        # 2. Azeotrope Constraint: dy1/dx1 ≈ 1 at azeotrope
        if compute_gradients and torch.is_grad_enabled():
            # Compute gradient of y1 with respect to physical x1
            dy1_dx1 = torch.autograd.grad(
                outputs=y1_pred, 
                inputs=x1_phys,
                grad_outputs=torch.ones_like(y1_pred),
                create_graph=True,
                retain_graph=True,
                allow_unused=True
            )[0]
            
            if dy1_dx1 is None:
                dy1_dx1 = torch.zeros_like(x1_phys)
            
            # Azeotrope occurs where dy1/dx1 = 1
            azeotrope_residual = torch.abs(dy1_dx1 - 1.0)
        else:
            azeotrope_residual = torch.zeros_like(x1_phys)
        
        # ============ COMBINE PHYSICS LOSSES ============
        physics_loss = (
            vle_residual_1.mean() + 
            vle_residual_2.mean() + 
            0.1 * azeotrope_residual.mean()  # Weight azeotrope constraint less
        )
        
        # ============ DATA FITTING LOSS ============
        if y1_data is not None:
            data_loss = nn.MSELoss()(y1_pred, y1_data)
            total_loss = data_loss + 0.01 * physics_loss  # Physics as regularization
        else:
            total_loss = physics_loss
            
        return total_loss, {
            'vle_loss': vle_residual_1.mean().item(),
            'azeotrope_loss': azeotrope_residual.mean().item(),
            'physics_loss': physics_loss.item()
        }

def prepare_data():
    """
    Loads, cleans, splits, and preprocesses the VLE dataset.
    Updated for dataset2.csv format.
    """
    # Load and select columns for dataset2.csv
    df = pd.read_csv('dataset2.csv')
    df_clean = df.iloc[:, [0, 1, 4, 6]].copy()  # x1, T_bub, P_bub, y1
    df_clean.columns = ['x1', 'T_C', 'P_bar', 'y1']
    
    # Clean data
    df_clean = df_clean.dropna()
    df_clean = df_clean.drop_duplicates()
    df_clean = df_clean.astype(np.float32)
    df_clean = df_clean[
        (df_clean['x1'] >= 0) & (df_clean['x1'] <= 1) &
        (df_clean['y1'] >= 0) & (df_clean['y1'] <= 1) &
        (df_clean['T_C'] > 75) & (df_clean['T_C'] < 105) &  # Updated for dataset2 range
        (df_clean['P_bar'] > 0)
    ]
    print(f"Final dataset size: {len(df_clean)} rows")
    
    # Convert to numpy
    X = df_clean[['x1', 'T_C', 'P_bar']].values
    y = df_clean[['y1']].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    # Normalize features (for neural network input only)
    scaler_X = StandardScaler()
    X_train_norm = scaler_X.fit_transform(X_train)
    X_val_norm = scaler_X.transform(X_val)
    X_test_norm = scaler_X.transform(X_test)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_norm)
    X_val_tensor = torch.FloatTensor(X_val_norm)
    X_test_tensor = torch.FloatTensor(X_test_norm)
    y_train_tensor = torch.FloatTensor(y_train)
    y_val_tensor = torch.FloatTensor(y_val)
    y_test_tensor = torch.FloatTensor(y_test)
    
    return X_train_tensor, X_val_tensor, X_test_tensor, y_train_tensor, y_val_tensor, y_test_tensor, scaler_X

def train_pinn():
    """
    Main training loop for the PINN model.
    """
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_data()
    
    # Initialize model with scaler (CRITICAL: Pass scaler to model)
    model = VLE_PINN(scaler)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)
    
    # Training parameters
    epochs = 1000
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 100
    
    # Training history
    train_losses = []
    val_losses = []
    
    print("Starting CORRECTED PINN training...")
    print("Physics equations now use original physical units!")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        optimizer.zero_grad()
        
        # Use normalized inputs for model, but physics equations use physical units
        total_loss, metrics = model.physics_loss(X_train, y_train, compute_gradients=True)
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            val_loss, val_metrics = model.physics_loss(X_val, y_val, compute_gradients=False)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Store losses
        train_losses.append(total_loss.item())
        val_losses.append(val_loss.item())
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'scaler': scaler  # Save scaler with model
            }, 'best_vle_pinn_corrected.pth')
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 100 == 0:
            print(f'Epoch {epoch:4d} | Train Loss: {total_loss.item():.6f} | Val Loss: {val_loss.item():.6f}')
            print(f'         | VLE Loss: {metrics["vle_loss"]:.6f} | Azeotrope Loss: {metrics["azeotrope_loss"]:.6f}')
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Load best model
    checkpoint = torch.load('best_vle_pinn_corrected.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test)
        test_mse = nn.MSELoss()(y_pred, y_test)
        test_mae = torch.mean(torch.abs(y_pred - y_test))
        
    print(f"\nFinal Results (CORRECTED PINN):")
    print(f"Test MSE: {test_mse.item():.6f}")
    print(f"Test MAE: {test_mae.item():.6f}")
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    
    return model, train_losses, val_losses

def validate_physics_calculations():
    """
    Validate that physics calculations are using correct units with actual dataset.
    """
    print("\n=== VALIDATING PHYSICS CALCULATIONS WITH REAL DATA ===")
    
    # Load actual dataset
    df = pd.read_csv('dataset2.csv')
    df_clean = df.iloc[:, [0, 1, 4, 6]].copy()  # x1, T_bub, P_bub, y1
    df_clean.columns = ['x1', 'T_C', 'P_bar', 'y1']
    df_clean = df_clean.dropna().drop_duplicates().astype(np.float32)
    
    # Take first few rows for validation
    X_sample = df_clean[['x1', 'T_C', 'P_bar']].head(5).values
    y_sample = df_clean[['y1']].head(5).values
    
    print("Sample from actual dataset:")
    print("x1\tT(°C)\tP(bar)\ty1_true")
    for i in range(len(X_sample)):
        print(f"{X_sample[i,0]:.3f}\t{X_sample[i,1]:.1f}\t{X_sample[i,2]:.3f}\t{y_sample[i,0]:.3f}")
    
    # Fit scaler on sample data
    scaler = StandardScaler()
    X_sample_norm = scaler.fit_transform(X_sample)
    
    # Create model
    model = VLE_PINN(scaler)
    X_tensor = torch.FloatTensor(X_sample_norm)
    
    # Check denormalization accuracy
    X_physical = model.denormalize_inputs(X_tensor)
    denorm_error = np.abs(X_sample - X_physical.numpy()).max()
    print(f"\nDenormalization error: {denorm_error:.8f}")
    
    # Validate Antoine equations with actual dataset temperatures
    print(f"\nAntoine equation validation with dataset temperatures:")
    for i in range(min(5, len(X_sample))):  # Test more samples from dataset
        T = X_sample[i, 1]  # Actual temperature from dataset
        P_ethanol = model.antoine_ethanol(torch.tensor([[T]]))
        P_water = model.antoine_water(torch.tensor([[T]]))
        
        print(f"T={T:.1f}°C: P_sat_ethanol={P_ethanol.item():.4f} bar, P_sat_water={P_water.item():.4f} bar")
        
        # Check if ethanol has higher vapor pressure (as expected)
        if P_ethanol.item() > P_water.item():
            status = "✓ Physical"
        else:
            status = "✗ Unphysical"
        print(f"         Ethanol > Water pressure: {status}")
    
    # Summary statistics from dataset temperature range
    T_min, T_max = X_sample[:, 1].min(), X_sample[:, 1].max()
    T_range = torch.tensor([[T_min], [T_max]])
    P_eth_range = model.antoine_ethanol(T_range)
    P_wat_range = model.antoine_water(T_range)
    
    print(f"\nDataset temperature range: {T_min:.1f}°C to {T_max:.1f}°C")
    print(f"Ethanol P_sat range: {P_eth_range[0].item():.3f} to {P_eth_range[1].item():.3f} bar")
    print(f"Water P_sat range: {P_wat_range[0].item():.3f} to {P_wat_range[1].item():.3f} bar")

if __name__ == "__main__":
    # Validate physics calculations first
    validate_physics_calculations()
    
    # Run training
    model, train_losses, val_losses = train_pinn()
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History (Corrected)')
    plt.yscale('log')
    
    # Plot parity plot
    model.eval()
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_data()
    
    with torch.no_grad():
        y_pred_test = model(X_test)
    
    plt.subplot(1, 3, 2)
    plt.scatter(y_test.numpy(), y_pred_test.numpy(), alpha=0.6)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    plt.xlabel('True y1')
    plt.ylabel('Predicted y1')
    plt.title('Parity Plot')
    plt.legend()
    
    # Plot VLE curve at constant pressure using dataset statistics
    plt.subplot(1, 3, 3)
    
    # Get representative temperature and pressure from the dataset
    X_train_np, X_val_np, X_test_np, _, _, _, _ = prepare_data()
    X_all = torch.cat([X_train, X_val, X_test], dim=0)
    X_all_phys = model.denormalize_inputs(X_all)
    
    T_mean = X_all_phys[:, 1].mean().item()  # Mean temperature from dataset
    P_mean = X_all_phys[:, 2].mean().item()  # Mean pressure from dataset
    
    x1_range = torch.linspace(0.01, 0.99, 100).unsqueeze(1)
    T_const = torch.full_like(x1_range, T_mean)  # Use dataset mean temperature
    P_const = torch.full_like(x1_range, P_mean)   # Use dataset mean pressure
    
    # Create physical inputs and normalize them
    X_phys = torch.cat([x1_range, T_const, P_const], dim=1)
    X_phys_np = X_phys.numpy()
    X_norm = scaler.transform(X_phys_np)
    X_norm_tensor = torch.FloatTensor(X_norm)
    
    with torch.no_grad():
        y1_curve = model(X_norm_tensor)
    
    plt.plot(x1_range.numpy(), y1_curve.numpy(), 'b-', label='PINN Prediction')
    plt.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='y=x line')
    plt.xlabel('x1 (liquid mole fraction)')
    plt.ylabel('y1 (vapor mole fraction)')
    plt.title(f'VLE Curve at {T_mean:.1f}°C, {P_mean:.2f} bar')
    plt.legend()
    
    plt.tight_layout()
    plt.show()