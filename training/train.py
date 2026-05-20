import sys
import os
import json
import random
import time
import csv
import argparse
from pathlib import Path

# Add src directory to path to allow imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.config import DEVICE, EPOCHS, BATCH_SIZE, LEARNING_RATE, MODELS_DIR, SEED, PATIENCE
from training.dataset_loader import get_dataloaders, get_class_counts
from src.recognition.cnn import SymbolCNN

def set_seed(seed):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def plot_curves(train_losses, val_losses, val_accuracies, model_dir):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'bo-', label='Training Loss')
    plt.plot(epochs, val_losses, 'ro-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_accuracies, 'go-', label='Validation Accuracy')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    
    plt.tight_layout()
    plot_path = model_dir / "training_curves.png"
    plt.savefig(plot_path)
    print(f"\n--> Saved training curves to {plot_path}", flush=True)
    plt.close()

def print_gpu_info():
    print("-" * 50)
    if torch.cuda.is_available():
        print(f"GPU Available: True")
        print(f"Device Name:   {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version:  {torch.version.cuda}")
        props = torch.cuda.get_device_properties(0)
        vram = props.total_memory / (1024 ** 3)
        print(f"Total VRAM:    {vram:.2f} GB")
    else:
        print("GPU Available: False (Using CPU)")
    print("-" * 50, flush=True)

def train_model(args):
    print(f"Setting random seed to {SEED} for reproducibility...", flush=True)
    set_seed(SEED)
    
    print_gpu_info()
    print(f"Using device: {DEVICE}", flush=True)
    
    save_dir = Path(args.model_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    import src.config as cfg
    cfg.BATCH_SIZE = args.batch_size
    
    train_loader, val_loader, _, train_dataset = get_dataloaders(
        cache_ram=args.cache_ram,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=args.prefetch_factor
    )
    
    classes = train_dataset.classes
    num_classes = len(classes)
    
    print("-" * 50)
    print(f"Detected {num_classes} classes mapping.")
    class_mapping = {classes[i]: i for i in range(num_classes)}
    with open(save_dir / "class_to_idx.json", 'w') as f:
        json.dump(class_mapping, f, indent=4)
        
    counts = get_class_counts(train_dataset)
    total_samples = sum(counts.values())
    class_weights = [total_samples / (num_classes * counts[classes[i]]) for i in range(num_classes)]
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    model = SymbolCNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
    
    best_val_loss = float('inf')
    best_model_path = save_dir / "best_symbol_cnn.pth"
    latest_model_path = save_dir / "latest_symbol_cnn.pth"
    csv_path = save_dir / "training_metrics.csv"
    
    if not args.benchmark:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'learning_rate'])
    
    history_train_loss, history_val_loss, history_val_acc = [], [], []
    epochs_no_improve = 0
    start_train_time = time.time()
    
    if args.benchmark:
        print("\n" + "="*50)
        print("[BENCHMARK] RUNNING BENCHMARK MODE (100 Batches)")
        print("="*50, flush=True)
        args.epochs = 1
        
    print("\nStarting Training...", flush=True)
    
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        # Timing metrics
        total_data_time = 0.0
        total_compute_time = 0.0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1:02d}/{args.epochs:02d}] Train", leave=False, dynamic_ncols=True)
        
        data_start_time = time.time()
        for batch_idx, (images, labels) in enumerate(train_pbar):
            total_data_time += time.time() - data_start_time
            compute_start_time = time.time()
            
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            
            if scaler:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            total_compute_time += time.time() - compute_start_time
            
            train_pbar.set_postfix({'loss': f"{loss.item():.4f}", 'lr': f"{optimizer.param_groups[0]['lr']:.6f}"})
            
            if args.benchmark and batch_idx >= 100:
                break
                
            data_start_time = time.time()
            
        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        
        if args.benchmark:
            total_benchmark_time = time.time() - epoch_start_time
            images_processed = 100 * args.batch_size
            throughput = images_processed / total_benchmark_time
            print("\n" + "="*50)
            print(f"[RESULTS] BENCHMARK RESULTS")
            print(f"Data Loading Time: {total_data_time:.2f}s")
            print(f"GPU Compute Time:  {total_compute_time:.2f}s")
            print(f"Total Time:        {total_benchmark_time:.2f}s")
            print(f"Throughput:        {throughput:.2f} images/sec")
            print("="*50, flush=True)
            sys.exit(0)
            
        # Validation Loop
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch+1:02d}/{args.epochs:02d}] Val  ", leave=False, dynamic_ncols=True)
        
        with torch.no_grad():
            for images, labels in val_pbar:
                images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                if scaler:
                    with torch.amp.autocast('cuda'):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                val_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                
        val_epoch_loss = val_loss / val_total
        val_epoch_acc = 100 * val_correct / val_total
        
        scheduler.step(val_epoch_loss)
        
        history_train_loss.append(epoch_loss)
        history_val_loss.append(val_epoch_loss)
        history_val_acc.append(val_epoch_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch+1, epoch_loss, epoch_acc, val_epoch_loss, val_epoch_acc, current_lr])
        
        epoch_time = time.time() - epoch_start_time
        
        avg_time_per_epoch = (time.time() - start_train_time) / (epoch + 1)
        eta_seconds = avg_time_per_epoch * (args.epochs - (epoch + 1))
        eta_str = f"{int(eta_seconds//60)}m {int(eta_seconds%60)}s"
        
        print(f"Epoch {epoch+1:02d}/{args.epochs:02d} | "
              f"Time: {epoch_time:.0f}s (Data: {total_data_time:.0f}s, Compute: {total_compute_time:.0f}s) | "
              f"ETA: {eta_str} | "
              f"LR: {current_lr:.6f} | "
              f"Train Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.2f}% | "
              f"Val Loss: {val_epoch_loss:.4f} - Acc: {val_epoch_acc:.2f}%", flush=True)
        
        torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_epoch_loss, 'classes': classes}, latest_model_path)
        
        if val_epoch_loss < best_val_loss:
            best_val_loss = val_epoch_loss
            epochs_no_improve = 0
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'val_loss': best_val_loss, 'classes': classes}, best_model_path)
            print(f"   [!] Validation Loss Improved! Saved best model.", flush=True)
        else:
            epochs_no_improve += 1
            print(f"   [-] No improvement for {epochs_no_improve} epoch(s).", flush=True)
            
        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping triggered after {epoch+1} epochs!", flush=True)
            break

    print("\nTraining Complete!", flush=True)
    plot_curves(history_train_loss, history_val_loss, history_val_acc, save_dir)

if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    
    parser = argparse.ArgumentParser(description="Train the MathGPT Symbol CNN.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--model_path", type=str, default=str(MODELS_DIR), help="Path to save models and logs")
    
    # Optimization arguments
    parser.add_argument("--num_workers", type=int, default=4, help="Number of dataloader workers")
    parser.add_argument("--prefetch_factor", type=int, default=2, help="Prefetch factor for dataloaders")
    parser.add_argument("--cache_ram", action="store_true", help="Preload entire dataset into RAM (requires 2GB+ memory)")
    parser.add_argument("--benchmark", action="store_true", help="Run 100 batches to calculate throughput and timings")
    
    args = parser.parse_args()
    
    train_model(args)
