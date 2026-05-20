import sys
import os
import json
import random
import time
import csv
from pathlib import Path

# Add src directory to path to allow imports
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.config import DEVICE, MODELS_DIR, SEED, PATIENCE, LEARNING_RATE, TRAIN_DIR, VAL_DIR
from training.dataset_loader import RAMCachedDataset, get_class_counts
from torchvision import datasets, transforms
from src.recognition.cnn import SymbolCNN

# Attempt to load NVML for real GPU utilization tracking
try:
    import pynvml
    pynvml.nvmlInit()
    nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    has_nvml = True
except Exception:
    has_nvml = False

def get_gpu_metrics():
    """Returns VRAM usage (GB) and GPU Utilization (%)."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    vram_gb = torch.cuda.memory_reserved(0) / (1024**3)
    util = 0.0
    if has_nvml:
        try:
            res = pynvml.nvmlDeviceGetUtilizationRates(nvml_handle)
            util = res.gpu
        except Exception:
            pass
    return vram_gb, util

def run_experiment(batch_size, train_dataset, classes, class_weights):
    print(f"\n" + "="*50)
    print(f"[EXPERIMENT] TESTING BATCH SIZE: {batch_size}")
    print("="*50, flush=True)
    
    num_classes = len(classes)
    
    # We use 0 workers because data is already in RAM!
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=0, pin_memory=True
    )
    
    model = SymbolCNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
    
    model.train()
    running_loss = 0.0
    start_time = time.time()
    
    # Run a subset of batches for the benchmark to keep it quick
    batch_limit = 100
    actual_batches = min(batch_limit, len(train_loader))
    pbar = tqdm(train_loader, total=actual_batches, desc=f"BS {batch_size} Test", leave=False, dynamic_ncols=True)
    
    oom_error = False
    
    try:
        for batch_idx, (images, labels) in enumerate(pbar):
            if batch_idx >= actual_batches:
                break
                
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
                
            running_loss += loss.item()
            
            vram, util = get_gpu_metrics()
            elapsed = time.time() - start_time
            imgs_sec = ((batch_idx + 1) * batch_size) / elapsed if elapsed > 0 else 0
            
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}", 
                'vram': f"{vram:.1f}GB", 
                'util': f"{util}%",
                'img/s': f"{imgs_sec:.0f}"
            })
            
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            oom_error = True
            print(f"\n[!] Out of Memory (OOM) detected at batch size {batch_size}.")
            torch.cuda.empty_cache()
        else:
            raise e
            
    total_time = time.time() - start_time
    imgs_processed = actual_batches * batch_size
    throughput = imgs_processed / total_time if total_time > 0 else 0
    final_loss = running_loss / actual_batches if actual_batches > 0 else float('inf')
    
    print(f"Results for BS {batch_size}: Throughput = {throughput:.0f} img/s | Final Loss = {final_loss:.4f} | OOM = {oom_error}")
    
    return {
        'batch_size': batch_size,
        'throughput': throughput,
        'loss': final_loss,
        'oom': oom_error,
        'vram_peak': torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
    }

def run_full_training(best_bs, epochs, train_dataset, val_dataset, classes, class_weights):
    print(f"\n" + "="*50)
    print(f"[FINAL] STARTING FULL MULTI-EPOCH RUN (BS: {best_bs})")
    print("="*50, flush=True)
    
    num_classes = len(classes)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=best_bs, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=best_bs, shuffle=False, num_workers=0, pin_memory=True)
    
    model = SymbolCNN(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    scaler = torch.amp.GradScaler('cuda') if torch.cuda.is_available() else None
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    start_train_time = time.time()
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_symbol_cnn.pth"
    latest_model_path = MODELS_DIR / "latest_symbol_cnn.pth"
    csv_path = MODELS_DIR / "training_metrics.csv"
    
    with open(csv_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'learning_rate'])
        
    for epoch in range(epochs):
        epoch_start_time = time.time()
        model.train()
        running_loss = 0.0
        correct, total = 0, 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1:02d}/{epochs:02d}] Train", leave=False, dynamic_ncols=True)
        
        for batch_idx, (images, labels) in enumerate(train_pbar):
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
            
            vram, util = get_gpu_metrics()
            elapsed = time.time() - epoch_start_time
            imgs_sec = ((batch_idx + 1) * best_bs) / elapsed if elapsed > 0 else 0
            
            train_pbar.set_postfix({
                'loss': f"{loss.item():.4f}", 
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
                'vram': f"{vram:.1f}GB", 
                'util': f"{util}%",
                'img/s': f"{imgs_sec:.0f}"
            })
            
        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        
        # Validation Loop
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch+1:02d}/{epochs:02d}] Val  ", leave=False, dynamic_ncols=True)
        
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
        current_lr = optimizer.param_groups[0]['lr']
        
        with open(csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch+1, epoch_loss, epoch_acc, val_epoch_loss, val_epoch_acc, current_lr])
            
        epoch_time = time.time() - epoch_start_time
        avg_time = (time.time() - start_train_time) / (epoch + 1)
        eta_sec = avg_time * (epochs - (epoch + 1))
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | Time: {epoch_time:.0f}s | ETA: {int(eta_sec//60)}m {int(eta_sec%60)}s | "
              f"LR: {current_lr:.6f} | Train Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.2f}% | "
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
            
    print("\nTraining Complete! Run evaluate.py to see the final confusion matrix.", flush=True)


def main():
    sys.stdout.reconfigure(line_buffering=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    
    # Very basic transform since we are RAM caching
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    raw_train = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
    raw_val = datasets.ImageFolder(root=VAL_DIR, transform=transform)
    
    print("\n[Global] Caching datasets to RAM (This takes a moment, but is only done ONCE)...", flush=True)
    train_dataset = RAMCachedDataset(raw_train)
    val_dataset = RAMCachedDataset(raw_val)
    
    classes = raw_train.classes
    counts = get_class_counts(train_dataset)
    total_samples = sum(counts.values())
    class_weights = [total_samples / (len(classes) * counts[classes[i]]) for i in range(len(classes))]
    weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    
    # 1. Run Experiments
    batch_sizes = [256, 512, 1024]
    results = []
    
    for bs in batch_sizes:
        res = run_experiment(bs, train_dataset, classes, weights_tensor)
        results.append(res)
        if res['oom']:
            print("Stopping experiments early due to OOM.")
            break
            
    # 2. Select Best Configuration
    valid_results = [r for r in results if not r['oom'] and r['loss'] < 10.0]
    if not valid_results:
        best_bs = 64
        print("\nAll tested batch sizes failed or were unstable. Defaulting to BS 64.")
    else:
        # Select the batch size that yielded the highest throughput
        best_result = max(valid_results, key=lambda x: x['throughput'])
        best_bs = best_result['batch_size']
        print(f"\n[WINNER] AUTO-SELECTED CONFIGURATION: Batch Size {best_bs}")
        print(f" -> Throughput: {best_result['throughput']:.0f} images/sec")
        print(f" -> Peak VRAM:  {best_result['vram_peak']:.1f} GB")
        
    # 3. Start Proper Run
    run_full_training(best_bs, epochs=10, train_dataset=train_dataset, val_dataset=val_dataset, classes=classes, class_weights=weights_tensor)

if __name__ == "__main__":
    main()
