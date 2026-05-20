import torch
try:
    checkpoint = torch.load('training/saved_models/best_symbol_cnn.pth', map_location='cpu', weights_only=False)
    print("Epoch:", checkpoint.get('epoch'))
    print("Val Loss:", checkpoint.get('val_loss'))
except Exception as e:
    print(e)
