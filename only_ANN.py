# -*- coding: utf-8 -*-
"""
Standard Neural Network for Vapor-Liquid Equilibrium (VLE) prediction.
Pure data-driven approach without physics constraints.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Check for CUDA device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class VLE_NN(nn.Module):
    """
    Standard Neural Network for Vapor-Liquid Equilibrium (VLE) prediction.
    Pure data-driven approach.
    """
    def __init__(self, input_dim=3, hidden_dims=[64, 64, 64], output_dim=1):
        super(VLE_NN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        """Forward pass through the network."""
        output = self.network(x)
        y1 = torch.sigmoid(output)  # Enforce mole fraction bounds (0, 1)
        return y1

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
    
    # Display dataset statistics
    print("\nDataset Statistics:")
    print(df_clean.describe())
    
    # Convert to numpy
    X = df_clean[['x1', 'T_C', 'P_bar']].values
    y = df_clean[['y1']].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Normalize features
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train_norm = scaler_X.fit_transform(X_train)
    X_val_norm = scaler_X.transform(X_val)
    X_test_norm = scaler_X.transform(X_test)
    
    # Note: We don't normalize y since it's already bounded [0,1] and sigmoid handles this
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train_norm).to(device)
    X_val_tensor = torch.FloatTensor(X_val_norm).to(device)
    X_test_tensor = torch.FloatTensor(X_test_norm).to(device)
    y_train_tensor = torch.FloatTensor(y_train).to(device)
    y_val_tensor = torch.FloatTensor(y_val).to(device)
    y_test_tensor = torch.FloatTensor(y_test).to(device)
    
    return (X_train_tensor, X_val_tensor, X_test_tensor, 
            y_train_tensor, y_val_tensor, y_test_tensor, 
            scaler_X, X_test, y_test)  # Return original test data for metrics

def train_nn():
    """
    Main training loop for the NN model.
    """
    # Prepare data
    (X_train, X_val, X_test, y_train, y_val, y_test, 
     scaler_X, X_test_orig, y_test_orig) = prepare_data()
    
    # Initialize model
    model = VLE_NN(input_dim=3, hidden_dims=[64, 64, 64], output_dim=1).to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=50, factor=0.5
    )
    
    # Training parameters
    epochs = 1000
    best_val_loss = float('inf')
    patience_counter = 0
    max_patience = 100
    
    # Training history
    train_losses = []
    val_losses = []
    train_maes = []
    val_maes = []
    
    print("\nStarting Neural Network training...")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        optimizer.zero_grad()
        
        # Forward pass
        y_pred_train = model(X_train)
        train_loss = criterion(y_pred_train, y_train)
        
        # Backward pass
        train_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Calculate training MAE
        train_mae = torch.mean(torch.abs(y_pred_train - y_train))
        
        # Validation phase
        model.eval()
        with torch.no_grad():
            y_pred_val = model(X_val)
            val_loss = criterion(y_pred_val, y_val)
            val_mae = torch.mean(torch.abs(y_pred_val - y_val))
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Store metrics
        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())
        train_maes.append(train_mae.item())
        val_maes.append(val_mae.item())
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'scaler_X': scaler_X,
                'train_loss': train_loss.item(),
                'val_loss': val_loss.item(),
                'epoch': epoch
            }, 'best_vle_nn.pth')
        else:
            patience_counter += 1
        
        # Print progress
        if epoch % 100 == 0:
            print(f'Epoch {epoch:4d} | Train Loss: {train_loss.item():.6f} | Val Loss: {val_loss.item():.6f}')
            print(f'         | Train MAE: {train_mae.item():.6f} | Val MAE: {val_mae.item():.6f}')
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    # Load best model
    checkpoint = torch.load('best_vle_nn.pth', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation on test set
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test)
        test_mse = criterion(y_pred_test, y_test)
        test_mae = torch.mean(torch.abs(y_pred_test - y_test))
        
        # Convert to numpy for sklearn metrics
        y_test_np = y_test.cpu().numpy()
        y_pred_test_np = y_pred_test.cpu().numpy()
        
        test_r2 = r2_score(y_test_np, y_pred_test_np)
        test_rmse = np.sqrt(mean_squared_error(y_test_np, y_pred_test_np))
    
    print(f"\n=== FINAL RESULTS ===")
    print(f"Test MSE:  {test_mse.item():.6f}")
    print(f"Test MAE:  {test_mae.item():.6f}")
    print(f"Test RMSE: {test_rmse:.6f}")
    print(f"Test R²:   {test_r2:.6f}")
    print(f"Best Validation Loss: {best_val_loss:.6f}")
    
    return model, {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_maes': train_maes,
        'val_maes': val_maes,
        'test_metrics': {
            'mse': test_mse.item(),
            'mae': test_mae.item(),
            'rmse': test_rmse,
            'r2': test_r2
        }
    }, scaler_X

def plot_results(model, history, scaler_X):
    """
    Create essential plots of the results.
    """
    # Prepare test data
    (X_train, X_val, X_test, y_train, y_val, y_test, 
     _, X_test_orig, y_test_orig) = prepare_data()
    
    # Model predictions
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test).cpu().numpy()
    
    # Create plots
    fig = plt.figure(figsize=(12, 8))
    
    # 1. Training curves
    plt.subplot(2, 2, 1)
    plt.plot(history['train_losses'], label='Training Loss', alpha=0.7)
    plt.plot(history['val_losses'], label='Validation Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.title('Training History')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # 2. MAE curves
    plt.subplot(2, 2, 2)
    plt.plot(history['train_maes'], label='Training MAE', alpha=0.7)
    plt.plot(history['val_maes'], label='Validation MAE', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.title('Mean Absolute Error')
    plt.grid(True, alpha=0.3)
    
    # 3. Parity plot
    plt.subplot(2, 2, 3)
    y_test_np = y_test.cpu().numpy()
    plt.scatter(y_test_np, y_pred_test, alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('True y1')
    plt.ylabel('Predicted y1')
    plt.title('Parity Plot: Neural Network')
    plt.legend()
    plt.axis('equal')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    
    # 4. Residuals plot
    plt.subplot(2, 2, 4)
    residuals = y_pred_test.flatten() - y_test_np.flatten()
    plt.scatter(y_pred_test.flatten(), residuals, alpha=0.6, s=30, edgecolors='black', linewidth=0.5)
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Predicted y1')
    plt.ylabel('Residuals (Pred - True)')
    plt.title('Residual Analysis')
    plt.grid(True, alpha=0.3)
    
    # Add statistics text
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals**2))
    plt.text(0.05, 0.95, f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Train the neural network
    model, history, scaler = train_nn()
    
    # Create plots
    plot_results(model, history, scaler)
    
    print("\n=== TRAINING COMPLETED ===")
    print("Model saved as 'best_vle_nn.pth'")