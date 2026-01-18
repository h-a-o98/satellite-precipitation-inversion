import torch
import torch.nn as nn
import torch.nn.functional as F

class WeightedBCEWithLogits(nn.Module):
    """
    加权BCE损失函数，支持 logits 输入，适用于类别不平衡。
    """
    def __init__(self, pos_weight=10):
        """
        二分类的加权BCE损失函数
        pos_weight: 用于对正类样本加权，值越大模型越重视正类（减少漏报），建议设置为负类样本数 / 正类样本数
        """
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        """
        logits: 模型的原始输出 (B,)
        targets: 真实标签 (B,)
        """
        if targets.dtype != torch.float:
            targets = targets.float()
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(self.pos_weight, device=logits.device))
        return criterion(logits, targets)



class FocalBCEWithLogits02(nn.Module):
    """
    Focal Loss 变种：用于二分类任务，支持 logits 输入，适用于类别不平衡。
    """
    def __init__(self, alpha=0.6, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # 正样本权重（类似于 pos_weight）,荐 0.25 ~ 0.75 之间
        self.gamma = gamma  # 调整难样本关注度,常用值：2.0（越大越关注难例，减弱易例影响）

    def forward(self, logits, targets):
        if targets.dtype != torch.float:
            targets = targets.float()

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1 - probs) * (1 - targets)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()




# 使用Focal Loss的BCE损失函数
class FocalBCEWithLogits(nn.Module):
    """支持样本加权的Focal Loss"""
    def __init__(self, alpha=0.5, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # 正样本权重系数
        self.gamma = gamma

    def forward(self, logits, targets):
        # 确保 targets 是浮点型
        if targets.dtype != torch.float:
            targets = targets.float()

        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-bce_loss)  # p_t = 1 - BCE
        focal_loss = (self.alpha * (1 - pt)**self.gamma * bce_loss).mean()
        return focal_loss



# 基于TS设计的loss，TverskyLoss = 1 − TP / (TP + α * FN + β * FP)
# 其中α和β是调节参数,α = β = 1 时，Tversky Loss 就是 TS（Threat Score / CSI），α = β = 0.5 时，Tversky Loss 就是 Dice Loss；
# 若α>β 可强调 FN（漏报）问题，若α<β 可强调 FP（误报）问题
class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        tp = (probs * targets).sum()
        fn = ((1 - probs) * targets).sum()
        fp = (probs * (1 - targets)).sum()
        tversky = tp / (tp + self.alpha * fn + self.beta * fp + self.eps)
        return 1 - tversky



# 组合Tversky Loss和BCE Loss
class ComboTSLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.5, weight_bce=0.3, eps=1e-6):
        super().__init__()
        self.tversky = TverskyLoss(alpha, beta, eps)
        self.bce = nn.BCEWithLogitsLoss()
        self.weight_bce = weight_bce

    def forward(self, logits, targets):
        # 确保 targets 是浮点型
        if targets.dtype != torch.float:
            targets = targets.float()
        loss1 = self.tversky(logits, targets)
        loss2 = self.bce(logits, targets)
        return (1 - self.weight_bce) * loss1 + self.weight_bce * loss2



class FocalCrossEntropyLoss(nn.Module):
    """多分类版Focal Loss，支持类别加权"""
    def __init__(self, alpha=0.7, gamma=2.0, weight=None):
        """
        alpha: 正样本权重（可选，如果设置weight则不需要alpha）
        gamma: 调制因子
        weight: Tensor，形如 [类别数]，用于对每一类进行加权（可选）
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight  # 通常是手动设定好的 tensor，例如 tensor([0.3, 0.7])

    def forward(self, logits, targets):
        """
        logits: [B, 2] 未归一化的输出
        targets: [B] 真实标签，整数型（0或1）
        """

        # 确保标签数据类型正确
        if targets.dtype != torch.long:
            targets = targets.long()

        # 计算损失
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction='none')

        pt = torch.exp(-ce_loss)  # 取 exp(-loss)，pt越接近1说明越容易分类，接近0说明分类错误
        focal_loss = (self.alpha * (1 - pt) ** self.gamma * ce_loss).mean()

        return focal_loss



def loss_five_class(pred_logits, target_class5, weight=None):
    """
    pred_logits: (B, 5) raw logits from model
    target_class5: (B,) int64 tensor in [0,4]
    weight: optional class weights, e.g., torch.tensor([1., 1., 1.5, 2., 3.])
    """
    return F.cross_entropy(pred_logits, target_class5, weight=weight)



def loss_regression(pred_rain, target_rain):
    """
    已不再用于当前训练脚本，保留函数以兼容旧代码。
    """
    return F.smooth_l1_loss(pred_rain, target_rain)



def total_loss(loss_bin, loss_5cls, loss_reg=None, alpha=50, beta=0.7, gamma=0.0, 
               bin_logit=None, bin_target=None, cls_logits=None, delta=0.8):
    """
    综合损失函数，包含一致性约束
    
    参数:
    - loss_bin: 二分类损失
    - loss_5cls: 五分类损失
    - loss_reg: 回归损失
    - alpha, beta, gamma: 分别控制二分类、五分类、回归任务的权重
    - bin_logit: 二分类logits (B,)，用于一致性约束（可选）
    - bin_target: 二分类标签 (B,)，用于一致性约束（可选）
    - cls_logits: 多分类logits (B, 5)，用于一致性约束（可选）
    - delta: 一致性损失的权重（默认0.8，已提高以增强约束）
    
    一致性约束：
    1. 当 bin_class=0 时，cls_class 应该也是 0（因为都是 [0, 0.1) 区间）
    2. 当 bin_class=1 时，cls_class 应该 > 0（有降水时，多分类不应该预测为0）
    """
    # 二分类 + 多分类损失
    total = alpha * loss_bin + beta * loss_5cls

    # 如需要，可选地加入回归损失（当前训练脚本不再使用）
    if loss_reg is not None and gamma != 0.0:
        total = total + gamma * loss_reg
    
    # 添加一致性约束损失（双向约束）
    if bin_logit is not None and bin_target is not None and cls_logits is not None:
        consistency_loss = 0.0
        
        # 约束1: bin_class=0 时，cls_class 应该也是 0
        mask_bin0 = (bin_target == 0)
        if mask_bin0.sum() > 0:
            cls_target_consistency_0 = torch.zeros(mask_bin0.sum(), dtype=torch.long, device=cls_logits.device)
            consistency_loss_0 = F.cross_entropy(cls_logits[mask_bin0], cls_target_consistency_0)
            consistency_loss = consistency_loss + consistency_loss_0
        
        # 约束2: bin_class=1 时，cls_class 应该 > 0（不应该预测为0）
        mask_bin1 = (bin_target == 1)
        if mask_bin1.sum() > 0:
            # 对于bin_class=1的样本，cls_logits的第0类（类别0）应该很小
            # 使用负对数似然：鼓励类别0的概率很小
            cls_probs = F.softmax(cls_logits[mask_bin1], dim=1)
            # 惩罚类别0的概率，鼓励其他类别（1-4）
            consistency_loss_1 = -torch.log(1.0 - cls_probs[:, 0] + 1e-8).mean()
            consistency_loss = consistency_loss + consistency_loss_1
        
        total = total + delta * consistency_loss
    
    return total
