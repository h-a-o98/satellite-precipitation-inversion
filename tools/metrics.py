import numpy as np
from sklearn.metrics import confusion_matrix, classification_report


def cal_metrics(obs_list, pred_list):
    """
    计算二分类指标（降水有无）
    
    参数：
    - obs_list: 真实标签 (0/1)
    - pred_list: 预测标签 (0/1)
    
    返回：
    - a, b, c, d: 混淆矩阵元素 (TP, FP, FN, TN)
    - POD, FAR, ar, TS, ACC, FNR, BIAS_abs, CC: 各种指标
    """
    a = np.sum((obs_list == 1) & (pred_list == 1))
    b = np.sum((obs_list == 0) & (pred_list == 1))
    c = np.sum((obs_list == 1) & (pred_list == 0))
    d = np.sum((obs_list == 0) & (pred_list == 0))

    POD = a / (a + c) if (a + c) != 0 else float('nan')
    FAR = b / (a + b) if (a + b) != 0 else float('nan')
    ar = (a + b) * (a + c) / (a + b + c + d) if (a + b + c + d) != 0 else float('nan')
    TS = a / (a + b + c) if (a + b + c) != 0 else float('nan')
    ACC = (a + d) / (a + b + c + d) if (a + b + c + d) != 0 else float('nan')
    FNR = c / (a + c) if (a + c) != 0 else float('nan')
    BIAS_abs = (a + b) / (a + c) if (a + c) != 0 else float('nan')

    CC = np.corrcoef(obs_list, pred_list)[0, 1] if len(obs_list) > 1 else float('nan')

    return a, b, c, d, POD, FAR, ar, TS, ACC, FNR, BIAS_abs, CC


def cal_multiclass_metrics(obs_list, pred_list, num_classes=5):
    """
    计算多分类指标（降水等级分类）
    
    参数：
    - obs_list: 真实标签 (0-4)
    - pred_list: 预测标签 (0-4)
    - num_classes: 类别数，默认5
    
    返回：
    - accuracy: 总体准确率
    - per_class_acc: 每个类别的准确率
    - confusion_mat: 混淆矩阵
    - report: 分类报告（字典格式）
    """
    obs_list = np.asarray(obs_list).flatten()
    pred_list = np.asarray(pred_list).flatten()
    
    # 总体准确率
    accuracy = np.mean(obs_list == pred_list)
    
    # 混淆矩阵
    confusion_mat = confusion_matrix(obs_list, pred_list, labels=list(range(num_classes)))
    
    # 每个类别的准确率
    per_class_acc = []
    for i in range(num_classes):
        mask = obs_list == i
        if np.sum(mask) > 0:
            acc = np.mean(pred_list[mask] == i)
        else:
            acc = float('nan')
        per_class_acc.append(acc)
    
    # 计算每个类别的精确率、召回率、F1
    report = {}
    f1_list = []
    for i in range(num_classes):
        tp = np.sum((obs_list == i) & (pred_list == i))
        fp = np.sum((obs_list != i) & (pred_list == i))
        fn = np.sum((obs_list == i) & (pred_list != i))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
        recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float('nan')
        
        report[i] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': int(tp + fn)
        }
        f1_list.append(f1)
    
    # 计算 Macro-F1（忽略 NaN）
    f1_array = np.array(f1_list, dtype=float)
    valid_mask = np.isfinite(f1_array)
    macro_f1 = np.mean(f1_array[valid_mask]) if np.any(valid_mask) else float('nan')
    
    return accuracy, per_class_acc, confusion_mat, report, macro_f1


def cal_regression_metrics(obs_list, pred_list):
    """
    计算回归指标（降水量预测）
    
    参数：
    - obs_list: 真实降水量值
    - pred_list: 预测降水量值
    
    返回：
    - mae: 平均绝对误差
    - mse: 均方误差
    - rmse: 均方根误差
    - mape: 平均绝对百分比误差
    - cc: 相关系数
    - bias: 偏差（平均误差）
    """
    obs_list = np.asarray(obs_list).flatten()
    pred_list = np.asarray(pred_list).flatten()
    
    # 过滤掉无效值
    valid_mask = np.isfinite(obs_list) & np.isfinite(pred_list)
    obs_valid = obs_list[valid_mask]
    pred_valid = pred_list[valid_mask]
    
    if len(obs_valid) == 0:
        return float('nan'), float('nan'), float('nan'), float('nan'), float('nan'), float('nan')
    
    # MAE
    mae = np.mean(np.abs(pred_valid - obs_valid))
    
    # MSE
    mse = np.mean((pred_valid - obs_valid) ** 2)
    
    # RMSE
    rmse = np.sqrt(mse)
    
    # MAPE (只对非零值计算)
    non_zero_mask = obs_valid != 0
    if np.sum(non_zero_mask) > 0:
        mape = np.mean(np.abs((pred_valid[non_zero_mask] - obs_valid[non_zero_mask]) / obs_valid[non_zero_mask])) * 100
    else:
        mape = float('nan')
    
    # 相关系数
    if len(obs_valid) > 1:
        cc = np.corrcoef(obs_valid, pred_valid)[0, 1]
    else:
        cc = float('nan')
    
    # 偏差
    bias = np.mean(pred_valid - obs_valid)
    
    return mae, mse, rmse, mape, cc, bias