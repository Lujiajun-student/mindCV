"""
Training script for ResNet on Tiny ImageNet dataset using PyTorch with GPU (RTX 4070).
Optimized for better accuracy.
"""

import os
import sys
import argparse
import logging
import time
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from torchvision.transforms import autoaugment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.resnet18 import resnet18, resnet34, resnet50
from tiny_imagenet_200.dataset_loader import create_tiny_imagenet_dataloader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        if batch_idx % 100 == 0:
            logger.info(f"Epoch: {epoch} | Batch: {batch_idx}/{len(train_loader)} | "
                       f"Loss: {loss.item():.4f} | Acc: {100.*correct/total:.2f}%")
    
    return running_loss / len(train_loader), 100. * correct / total


def validate(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(val_loader), 100. * correct / total


def get_model(model_name, num_classes, pretrained, dropout):
    model_funcs = {
        "resnet18": resnet18,
        "resnet34": resnet34,
        "resnet50": resnet50,
    }
    
    if model_name not in model_funcs:
        raise ValueError(f"model_name must be one of {list(model_funcs.keys())}")
    
    return model_funcs[model_name](num_classes=num_classes, pretrained=pretrained, dropout=dropout)


def train(args):
    set_seed(args.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    logger.info(f"Creating {args.model} model...")
    model = get_model(args.model, args.num_classes, args.pretrained, args.dropout)
    model = model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,}")
    logger.info(f"Using pretrained weights: {args.pretrained}")
    
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(64, scale=(0.08, 1.0), ratio=(0.75, 1.333)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(72),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    logger.info("Loading Tiny ImageNet dataset...")
    train_loader = create_tiny_imagenet_dataloader(
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        transform=train_transform
    )
    
    val_loader = create_tiny_imagenet_dataloader(
        split="valid",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        transform=val_transform
    )
    
    logger.info(f"Training batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    
    if args.optimizer == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.999)
        )
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            nesterov=True
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay
        )
    
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    
    scaler = torch.cuda.amp.GradScaler() if args.amp else None
    
    os.makedirs(args.ckpt_dir, exist_ok=True)
    
    best_acc = 0.0
    start_epoch = 1
    
    if args.resume:
        if os.path.isfile(args.resume):
            checkpoint = torch.load(args.resume)
            start_epoch = checkpoint['epoch'] + 1
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            best_acc = checkpoint.get('best_acc', 0.0)
            logger.info(f"Resumed from epoch {start_epoch}, best acc: {best_acc:.2f}%")
    
    logger.info("Starting training...")
    logger.info(f"Model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Optimizer: {args.optimizer}")
    logger.info(f"Label smoothing: {args.label_smoothing}")
    
    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        logger.info(f"Epoch {epoch}/{args.epochs} | Time: {epoch_time:.1f}s | "
                   f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                   f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | LR: {current_lr:.6f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, os.path.join(args.ckpt_dir, 'best_model.pth'))
            logger.info(f"Saved best model with accuracy: {best_acc:.2f}%")
        
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, os.path.join(args.ckpt_dir, f'checkpoint_epoch_{epoch}.pth'))
    
    logger.info("Training completed!")
    logger.info(f"Best validation accuracy: {best_acc:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Train ResNet on Tiny ImageNet with PyTorch")
    
    parser.add_argument("--model", type=str, default="resnet50", choices=["resnet18", "resnet34", "resnet50"],
                       help="Model to use")
    parser.add_argument("--epochs", type=int, default=80, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1, help="Learning rate (use 0.1 for SGD, 0.001 for AdamW)")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum learning rate")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGD")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--num_classes", type=int, default=200, help="Number of classes")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of data loading workers")
    parser.add_argument("--ckpt_dir", type=str, default="./ckpt", help="Checkpoint directory")
    parser.add_argument("--save_every", type=int, default=10, help="Save checkpoint every N epochs")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use pretrained weights")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing factor")
    parser.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw", "adam"], help="Optimizer")
    parser.add_argument("--amp", action="store_true", default=True, help="Use mixed precision training")
    parser.add_argument("--dropout", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default="", help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    train(args)


if __name__ == "__main__":
    main()
