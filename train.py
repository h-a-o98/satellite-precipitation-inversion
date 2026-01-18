"""
降水反演模型训练脚本
支持双时刻卫星数据、DEM数据和元数据的多任务学习（二分类+多分类）
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = script_dir
sys.path.insert(0, project_root)

from tools.metrics import cal_metrics, cal_multiclass_metrics
from tools.losses import (
    FocalBCEWithLogits, WeightedBCEWithLogits,
    loss_five_class, total_loss
)
import torch.nn as nn
from dataloder.dataloder import create_dataloader
from tools.logger import setup_logger
from model.DPTNet_model import DualTimePrecipNetV2


def setup_seed(seed=42):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='降水反演模型训练配置系统',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    data_group = parser.add_argument_group('Data Configuration')
    
    data_group.add_argument('--train_data', type=str, default='训练集数据路径', help='训练数据路径：可以是单个文件(.npy)')
    data_group.add_argument('--val_data', type=str, default='验证集数据路径', help='验证数据路径：可以是单个文件(.npy)')
    data_group.add_argument('--bin_ratio', type=str, default='2,1',
                            help='bin_class 正负样本比例，格式: "neg,pos"，例如 "2,1"')
    data_group.add_argument('--cls_ratios', type=str, default='100,40,25,20,15',
                            help='cls_class 各类别比例 (0-4)，格式: "r0,r1,r2,r3,r4"，例如 "100,40,25,20,15"')

    model_group = parser.add_argument_group('Model Configuration')
    model_group.add_argument('--num_classes', type=int, default=5, help='多分类类别数 (5类: 0-4)')
    model_group.add_argument('--pretrained', action='store_true', help='加载预训练权重')

    train_group = parser.add_argument_group('Training Configuration')
    train_group.add_argument('--epochs', type=int, default=100, help='训练总轮次')
    train_group.add_argument('--batch_size', type=int, default=128, help='每个GPU的批次大小')
    train_group.add_argument('--num_workers', type=int, default=2, help='数据加载的线程数（Windows建议用0，Linux可用4-8）')
    train_group.add_argument('--lr', type=float, default=0.00005, help='初始学习率')
    train_group.add_argument('--weight_decay', type=float, default=0.005, help='L2正则化系数')
    train_group.add_argument('--optim', type=str, default='adamw',
                             choices=['sgd', 'sgdm', 'adam', 'adamw'], help='优化器选择')
    train_group.add_argument('--scheduler', type=str, default='cosine',
                             choices=['step', 'cosine', 'plateau'], help='学习率调度策略')
    
    train_group.add_argument('--loss_alpha', type=float, default=2.0, help='二分类损失权重')
    train_group.add_argument('--loss_beta', type=float, default=2.0, help='多分类损失权重')

    exp_group = parser.add_argument_group('Experiment Management')
    exp_group.add_argument('--exp_name', type=str, default='precipitation_retrieval', help='实验唯一标识名称')
    exp_group.add_argument('--exp_notes', type=str, default='双时刻卫星数据降水反演', help='实验的备注')
    exp_group.add_argument('--timestamp', type=str, default='', help='实验进行的时间，保存数据的区分标识')
    exp_group.add_argument('--log_dir', type=str, default='./logs', help='日志根目录')
    exp_group.add_argument('--ckpt_dir', type=str, default='./checkpoint', help='模型检查点根目录')
    exp_group.add_argument('--save_interval', type=int, default=10, help='模型保存间隔（epoch数）')

    resource_group = parser.add_argument_group('Resource Configuration')
    resource_group.add_argument('--device', type=str,
                                default='cuda:0' if torch.cuda.is_available() else 'cpu',
                                help='训练设备选择')

    resume_group = parser.add_argument_group('Resume Training')
    resume_group.add_argument('--resume', type=bool, default=False, help='是否从指定检查点恢复训练')
    resume_group.add_argument('--ckpt_path', type=str, default='', help='恢复训练的检查点路径')
    resume_group.add_argument('--pretrained_weights', type=str, help='仅加载模型权重（不恢复优化器等状态）')

    args = parser.parse_args()

    args.bin_ratio = tuple(map(int, args.bin_ratio.split(',')))
    args.cls_ratios = tuple(map(int, args.cls_ratios.split(',')))

    args.device = torch.device(args.device)

    if not args.timestamp:
        args.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    args.log_dir = os.path.join(args.log_dir, args.exp_name)
    os.makedirs(args.log_dir, exist_ok=True)
    args.ckpt_dir = os.path.join(args.ckpt_dir, args.exp_name)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    args.logger_console_file = setup_logger('console_file_logger', args.log_dir, args.timestamp, console_output=True)
    args.logger_file_only = setup_logger('file_only_logger', args.log_dir, args.timestamp, console_output=False)

    return args


def model_train(net, loss_fn, train_data, val_data, args):
    """训练函数"""
    
    if args.optim == 'adam':
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim == 'adamw':
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim == 'sgd':
        optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    elif args.optim == 'sgdm':
        optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9,
                                    nesterov=True)

    if args.scheduler == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    elif args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, verbose=True)
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)

    net.to(args.device)
    best_loss = float('inf')
    best_epoch = 0
    start_epoch = 0

    if args.resume and os.path.exists(args.ckpt_path):
        args.logger_console_file.info(f'✅加载预训练模型{args.ckpt_path}')
        checkpoint = torch.load(args.ckpt_path, map_location=args.device)
        net.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint.get('epoch', 0)
        best_loss = checkpoint.get('best_loss', float('inf'))
        best_epoch = checkpoint.get('epoch', 0)
    elif args.pretrained_weights and os.path.exists(args.pretrained_weights):
        args.logger_console_file.info(f'✅加载预训练权重{args.pretrained_weights}')
        checkpoint = torch.load(args.pretrained_weights, map_location=args.device)
        if 'model_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['model_state_dict'])
        else:
            net.load_state_dict(checkpoint)
    else:
        args.logger_console_file.debug('从零开始训练')
    
    args.logger_console_file.debug('开始训练...')

    train_losses = []
    val_losses = []

    for epoch in range(start_epoch, args.epochs):
        args.logger_console_file.warning(
            f'\n训练epoch:[{epoch + 1}/{args.epochs}]  ⏰ {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} ⏰')
        net.train()
        running_loss = 0.0
        running_loss_bin = 0.0
        running_loss_cls = 0.0

        all_bin_obs = []
        all_bin_pred = []
        all_cls_obs = []
        all_cls_pred = []

        for i, batch in enumerate(tqdm(train_data, desc="Training", ncols=100)):
            x0_9 = batch['x0_9'].to(args.device)
            x1_9 = batch['x1_9'].to(args.device)
            x0_15 = batch['x0_15'].to(args.device)
            x1_15 = batch['x1_15'].to(args.device)
            x0_21 = batch['x0_21'].to(args.device)
            x1_21 = batch['x1_21'].to(args.device)
            dem_9 = batch['dem_9'].to(args.device)
            dem_15 = batch['dem_15'].to(args.device)
            dem_21 = batch['dem_21'].to(args.device)
            meta_raw = batch['meta_raw'].to(args.device)
            
            bin_target = batch['bin_class'].to(args.device).float()
            cls_target = batch['cls_class'].to(args.device).long()

            outputs = net(x0_9, x1_9, x0_15, x1_15, x0_21, x1_21,
                         dem_9, dem_15, dem_21, meta_raw)
            
            bin_logit = outputs['bin_logit'].squeeze(-1)
            cls_logits = outputs['cls_logits']
            
            loss_bin = loss_fn['bin'](bin_logit, bin_target)
            loss_cls = loss_fn['cls'](cls_logits, cls_target)
            loss = total_loss(loss_bin, loss_cls, 
                              alpha=args.loss_alpha, beta=args.loss_beta, gamma=0.0,
                              bin_logit=bin_logit, bin_target=bin_target, cls_logits=cls_logits)

            if torch.isnan(loss) or torch.isinf(loss):
                args.logger_console_file.error("训练过程中发现无效的损失值")
                continue

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_loss_bin += loss_bin.item()
            running_loss_cls += loss_cls.item()

            bin_pred = (torch.sigmoid(bin_logit) > 0.5).long().cpu().numpy()
            cls_pred = torch.argmax(cls_logits, dim=1).cpu().numpy()
            
            all_bin_obs.extend(batch['bin_class'].cpu().numpy())
            all_bin_pred.extend(bin_pred)
            all_cls_obs.extend(batch['cls_class'].cpu().numpy())
            all_cls_pred.extend(cls_pred)

        epoch_loss = running_loss / len(train_data)
        epoch_loss_bin = running_loss_bin / len(train_data)
        epoch_loss_cls = running_loss_cls / len(train_data)
        train_losses.append(epoch_loss)

        all_bin_obs = np.array(all_bin_obs).flatten()
        all_bin_pred = np.array(all_bin_pred).flatten()
        all_cls_obs = np.array(all_cls_obs).flatten()
        all_cls_pred = np.array(all_cls_pred).flatten()
        
        a, b, c, d, POD, FAR, ar, TS, ACC, FNR, BIAS_abs, CC = cal_metrics(all_bin_obs, all_bin_pred)
        
        cls_acc, cls_per_class_acc, cls_confusion, cls_report, macro_f1 = cal_multiclass_metrics(
            all_cls_obs, all_cls_pred, num_classes=5
        )
        
        precision_list = [cls_report.get(i, {}).get('precision', float('nan')) for i in range(5)]
        recall_list = [cls_report.get(i, {}).get('recall', float('nan')) for i in range(5)]
        precision_array = np.array(precision_list, dtype=float)
        recall_array = np.array(recall_list, dtype=float)
        valid_precision_mask = np.isfinite(precision_array)
        valid_recall_mask = np.isfinite(recall_array)
        macro_precision = np.mean(precision_array[valid_precision_mask]) if np.any(valid_precision_mask) else float('nan')
        macro_recall = np.mean(recall_array[valid_recall_mask]) if np.any(valid_recall_mask) else float('nan')

        args.logger_console_file.info(
            f"Epoch [{epoch + 1}/{args.epochs}] Train Loss: {epoch_loss:.4f} "
            f"(Bin: {epoch_loss_bin:.4f}, Cls: {epoch_loss_cls:.4f})"
        )
        args.logger_console_file.info(
            f"  二分类 - ACC: {ACC:.4f}, POD: {POD:.4f}, FAR: {FAR:.4f}, TS: {TS:.4f}, "
            f"混淆矩阵: TP={a}, FP={b}, FN={c}, TN={d}"
        )
        args.logger_console_file.info(
            f"  多分类 - 总体ACC: {cls_acc:.4f}, Macro-Precision: {macro_precision:.4f}, "
            f"Macro-Recall: {macro_recall:.4f}, Macro-F1: {macro_f1:.4f}"
        )
        
        class_ranges = {
            0: "<0.1mm",
            1: "0.1-3mm",
            2: "3-8mm",
            3: "8-20mm",
            4: ">20mm"
        }
        
        args.logger_console_file.info("  多分类 - 每类指标如下:")
        for cls_id in range(5):
            m = cls_report.get(cls_id, {})
            cls_acc_val = cls_per_class_acc[cls_id] if cls_id < len(cls_per_class_acc) else float('nan')
            precision_val = m.get('precision', float('nan'))
            recall_val = m.get('recall', float('nan'))
            f1_val = m.get('f1', float('nan'))
            range_str = class_ranges.get(cls_id, "未知")
            range_str_padded = f"{range_str:8s}"
            args.logger_console_file.info(
                f"    class {cls_id} ({range_str_padded}): "
                f"ACC={cls_acc_val:6.3f}, "
                f"Precision={precision_val:6.3f}, "
                f"Recall={recall_val:6.3f}, "
                f"F1={f1_val:6.3f}"
            )

        val_loss = model_val(net, loss_fn, val_data, args, epoch)
        val_losses.append(val_loss)

        if args.scheduler == 'plateau':
            scheduler.step(val_loss)
        else:
            scheduler.step()

        if (epoch + 1) % args.save_interval == 0:
            save_path = os.path.join(args.ckpt_dir, f'model_{epoch + 1}_weight.pth')
            torch.save({
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': epoch,
                'best_loss': best_loss,
            }, save_path)
            args.logger_console_file.info(f'保存模型至 {save_path}')

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1
            best_path = os.path.join(args.ckpt_dir, f'best_model_{args.timestamp}.pth')
            torch.save({
                'model_state_dict': net.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch': best_epoch,
                'best_loss': best_loss,
            }, best_path)
            args.logger_console_file.debug(f'保存最佳模型至 {best_path}')

    args.logger_console_file.info('-' * 50)
    args.logger_console_file.info(f'✅训练结束，最佳Epoch: {best_epoch}, 最优Loss: {best_loss:.4f}✅')

    return train_losses, val_losses


def model_val(net, loss_fn, val_data, args, epoch):
    """验证函数"""
    net.eval()
    val_loss = 0.0
    val_loss_bin = 0.0
    val_loss_cls = 0.0

    all_bin_obs = []
    all_bin_pred = []
    all_cls_obs = []
    all_cls_pred = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(val_data, desc="Validation", ncols=100)):
            x0_9 = batch['x0_9'].to(args.device)
            x1_9 = batch['x1_9'].to(args.device)
            x0_15 = batch['x0_15'].to(args.device)
            x1_15 = batch['x1_15'].to(args.device)
            x0_21 = batch['x0_21'].to(args.device)
            x1_21 = batch['x1_21'].to(args.device)
            dem_9 = batch['dem_9'].to(args.device)
            dem_15 = batch['dem_15'].to(args.device)
            dem_21 = batch['dem_21'].to(args.device)
            meta_raw = batch['meta_raw'].to(args.device)
            
            bin_target = batch['bin_class'].to(args.device).float()
            cls_target = batch['cls_class'].to(args.device).long()

            outputs = net(x0_9, x1_9, x0_15, x1_15, x0_21, x1_21,
                         dem_9, dem_15, dem_21, meta_raw)
            
            bin_logit = outputs['bin_logit'].squeeze(-1)
            cls_logits = outputs['cls_logits']
            
            loss_bin = loss_fn['bin'](bin_logit, bin_target)
            loss_cls = loss_fn['cls'](cls_logits, cls_target)
            loss = total_loss(loss_bin, loss_cls,
                              alpha=args.loss_alpha, beta=args.loss_beta, gamma=0.0,
                              bin_logit=bin_logit, bin_target=bin_target, cls_logits=cls_logits)

            if torch.isnan(loss) or torch.isinf(loss):
                args.logger_console_file.error("验证过程中发现无效的损失值")
                continue

            val_loss += loss.item()
            val_loss_bin += loss_bin.item()
            val_loss_cls += loss_cls.item()

            bin_pred = (torch.sigmoid(bin_logit) > 0.5).long().cpu().numpy()
            cls_pred = torch.argmax(cls_logits, dim=1).cpu().numpy()
            
            all_bin_obs.extend(batch['bin_class'].cpu().numpy())
            all_bin_pred.extend(bin_pred)
            all_cls_obs.extend(batch['cls_class'].cpu().numpy())
            all_cls_pred.extend(cls_pred)

    val_loss /= len(val_data)
    val_loss_bin /= len(val_data)
    val_loss_cls /= len(val_data)

    all_bin_obs = np.array(all_bin_obs).flatten()
    all_bin_pred = np.array(all_bin_pred).flatten()
    all_cls_obs = np.array(all_cls_obs).flatten()
    all_cls_pred = np.array(all_cls_pred).flatten()

    a, b, c, d, POD, FAR, ar, TS, ACC, FNR, BIAS_abs, CC = cal_metrics(all_bin_obs, all_bin_pred)
    
    cls_acc, cls_per_class_acc, cls_confusion, cls_report, macro_f1 = cal_multiclass_metrics(
        all_cls_obs, all_cls_pred, num_classes=5
    )
    
    precision_list = [cls_report.get(i, {}).get('precision', float('nan')) for i in range(5)]
    recall_list = [cls_report.get(i, {}).get('recall', float('nan')) for i in range(5)]
    precision_array = np.array(precision_list, dtype=float)
    recall_array = np.array(recall_list, dtype=float)
    valid_precision_mask = np.isfinite(precision_array)
    valid_recall_mask = np.isfinite(recall_array)
    macro_precision = np.mean(precision_array[valid_precision_mask]) if np.any(valid_precision_mask) else float('nan')
    macro_recall = np.mean(recall_array[valid_recall_mask]) if np.any(valid_recall_mask) else float('nan')

    args.logger_console_file.info(
        f"Epoch [{epoch + 1}/{args.epochs}] Val Loss: {val_loss:.4f} "
        f"(Bin: {val_loss_bin:.4f}, Cls: {val_loss_cls:.4f})"
    )
    args.logger_console_file.info(
        f"  二分类 - ACC: {ACC:.4f}, POD: {POD:.4f}, FAR: {FAR:.4f}, TS: {TS:.4f}, "
        f"混淆矩阵: TP={a}, FP={b}, FN={c}, TN={d}"
    )
    args.logger_console_file.info(
        f"  多分类 - 总体ACC: {cls_acc:.4f}, Macro-Precision: {macro_precision:.4f}, "
        f"Macro-Recall: {macro_recall:.4f}, Macro-F1: {macro_f1:.4f}"
    )
    
    class_ranges = {
        0: "<0.1mm",
        1: "0.1-3mm",
        2: "3-8mm",
        3: "8-20mm",
        4: ">20mm"
    }
    
    args.logger_console_file.info("  多分类 - 每类指标如下:")
    for cls_id in range(5):
        m = cls_report.get(cls_id, {})
        cls_acc_val = cls_per_class_acc[cls_id] if cls_id < len(cls_per_class_acc) else float('nan')
        precision_val = m.get('precision', float('nan'))
        recall_val = m.get('recall', float('nan'))
        f1_val = m.get('f1', float('nan'))
        range_str = class_ranges.get(cls_id, "未知")
        range_str_padded = f"{range_str:8s}"
        args.logger_console_file.info(
            f"    class {cls_id} ({range_str_padded}): "
            f"ACC={cls_acc_val:6.3f}, "
            f"Precision={precision_val:6.3f}, "
            f"Recall={recall_val:6.3f}, "
            f"F1={f1_val:6.3f}"
        )

    return val_loss


def main():
    """主函数"""
    args = parse_args()
    setup_seed(42)
    
    args.logger_console_file.info(f"log保存在{args.log_dir}")
    args.logger_file_only.info("记录实验的配置信息，信息如下:")
    for arg, value in vars(args).items():
        if arg not in ['logger_console_file', 'logger_file_only']:
            args.logger_file_only.info(f"{arg}: {value}")

    args.logger_console_file.info("正在加载数据...")
    train_loader = create_dataloader(
        data_file=args.train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        bin_ratio=args.bin_ratio,
        cls_ratios=args.cls_ratios,
        seed=42
    )
    
    val_loader = create_dataloader(
        data_file=args.val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        bin_ratio=(1, 1),
        cls_ratios=(100, 100, 100, 100, 100),
        seed=42
    )
    
    args.logger_console_file.info(
        f"数据加载完成，训练集大小: {len(train_loader.dataset)}，验证集大小: {len(val_loader.dataset)}"
    )

    net = DualTimePrecipNetV2(K=args.num_classes)
    args.logger_console_file.info(f"模型初始化完成，使用的模型: {net.__class__.__name__}")
    
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    args.logger_console_file.info(f"模型总参数量: {total_params:,}")
    args.logger_console_file.info(f"可训练参数量: {trainable_params:,}")
    
    cls_ratios_array = np.array(args.cls_ratios, dtype=np.float32)
    class_weights = 1.0 / (cls_ratios_array + 1e-6)
    class_weights = class_weights / class_weights[0]
    
    weight_multiplier = torch.tensor([1.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32) * weight_multiplier
    class_weights_tensor = class_weights_tensor / class_weights_tensor.mean()
    
    args.logger_console_file.info(f"类别权重计算完成:")
    args.logger_console_file.info(f"  类别比例: {args.cls_ratios}")
    args.logger_console_file.info(f"  基础权重: {class_weights}")
    args.logger_console_file.info(f"  最终权重: {class_weights_tensor.tolist()}")
    
    class MultiClassLoss(nn.Module):
        """多分类损失函数包装器，支持类别权重"""
        def __init__(self, weight=None):
            super().__init__()
            if weight is not None:
                self.register_buffer('weight', weight)
            else:
                self.weight = None
        
        def forward(self, logits, targets):
            weight = self.weight
            if weight is not None and weight.device != logits.device:
                weight = weight.to(logits.device)
            return loss_five_class(logits, targets, weight=weight)
    
    loss_fn = {
        'bin': FocalBCEWithLogits(alpha=0.5, gamma=2.0),
        'cls': MultiClassLoss(weight=class_weights_tensor),
    }
    args.logger_console_file.info(f"损失函数初始化完成")

    train_losses, val_losses = model_train(net, loss_fn, train_loader, val_loader, args)

    args.logger_console_file.info("训练完成！")


if __name__ == '__main__':
    main()
