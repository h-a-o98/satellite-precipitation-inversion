"""
训练数据加载器（优化版：索引在内存，样本按需加载）
功能：
1. 打平按站点存储的数据
2. 通过 bin_class 控制正负样本比例（1:1）
3. 通过 cls_class 控制各类别比例（100:40:25:20:15）
4. 对不够的类别进行过采样，确保训练比例达到
5. 内存优化：只加载索引信息，实际数据按需从文件读取
"""

import numpy as np
import torch
import h5py
import os
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict
import random
from glob import glob
from multiprocessing import Pool, cpu_count


class BalancedPrecipitationDataset(Dataset):
    """
    平衡的降水数据集（内存优化版）
    支持二分类和多分类的样本平衡
    只加载索引信息到内存，实际数据按需从文件读取
    """
    
    def __init__(self, data_file, 
                 bin_ratio=(1, 1),  # bin_class 正负样本比例
                 cls_ratios=(100, 40, 25, 20, 15),  # cls_class 各类别比例
                 seed=42,
                 scan_workers=None):  # 扫描文件时的进程数，None表示自动计算（25%资源限制）
        """
        参数：
        - data_file: 数据文件路径（.npy/.npz/.h5），也可以是目录（目录下包含多个上述文件）
        - bin_ratio: (负样本数, 正样本数) 的比例，例如 (1, 1) 表示 1:1
        - cls_ratios: cls_class 0-4 的比例，例如 (100, 40, 25, 20, 15)
        - seed: 随机种子
        - scan_workers: 扫描文件时的进程数。None表示自动计算（25%资源限制），建议值：4-6
        """
        self.bin_ratio = bin_ratio
        self.cls_ratios = cls_ratios
        self.seed = seed
        self.scan_workers = scan_workers
        
        # 设置随机种子
        random.seed(seed)
        np.random.seed(seed)
        
        # 存储文件路径和索引信息
        # self.sample_indices: List[dict] 每个元素包含 {file_path, station_id, sample_idx, bin_class, cls_class}
        self.sample_indices = []
        self.file_paths = []  # 所有文件路径列表
        
        # 文件缓存（用于加速文件加载，但要注意多进程环境下的线程安全）
        # 在多进程 DataLoader 中，每个进程有独立的缓存
        self.file_cache = {}  # {file_path: data_dict}
        self.file_cache_lock = None  # 如果需要线程安全，可以使用 threading.Lock
        
        # ------------------------------------------------------------------
        # 第一步：扫描所有文件，只加载索引信息（不加载实际数据）
        # ------------------------------------------------------------------
        print("=" * 60)
        print("开始扫描数据文件（只加载索引信息）...")
        print("=" * 60)
        
        if os.path.isdir(data_file):
            print(f"检测到目录输入: {data_file}")
            all_files = sorted([
                os.path.join(data_file, f)
                for f in os.listdir(data_file)
                if os.path.splitext(f)[1].lower() in ['.npz', '.npy', '.h5']
            ])
            print(f"  共发现 {len(all_files)} 个数据文件")
        else:
            print(f"单个文件输入: {data_file}")
            all_files = [data_file]
        
        self.file_paths = all_files
        
        # 扫描每个文件，只读取样本的元信息（bin_class, cls_class等）和索引
        total_files = len(all_files)
        
        # 使用多进程并行扫描（如果文件数量较多）
        if total_files > 4:
            # 计算合适的进程数
            if self.scan_workers is None:
                # 自动计算：25%资源限制（适合多人共用服务器）
                total_cores = cpu_count()
                max_workers = int(total_cores * 0.25)  # 25%资源限制
                # 对于IO密集型任务，使用保守值（避免IO竞争）
                num_workers = max(2, min(6, max_workers))  # 最少2个，最多6个
                print(f"  自动计算进程数: {num_workers} 个（基于25%资源限制，CPU核心数={total_cores}）")
            else:
                num_workers = self.scan_workers
                print(f"  使用指定进程数: {num_workers} 个")
            
            print(f"  使用多进程并行扫描（{num_workers} 个进程）...")
            with Pool(processes=num_workers) as pool:
                # 使用 imap_unordered 获取实时进度（完成的顺序可能和输入顺序不同）
                results_iter = pool.imap_unordered(_scan_file_for_indices_static, all_files)
                # 实时显示进度
                completed_count = 0
                for result_file_path, file_indices in results_iter:
                    completed_count += 1
                    self.sample_indices.extend(file_indices)
                    print(f"  [{completed_count}/{total_files}] {os.path.basename(result_file_path)}: {len(file_indices)} 个样本")
        else:
            # 文件数量少时，串行扫描（避免进程开销）
            for idx, file_path in enumerate(all_files, 1):
                print(f"\n[{idx}/{total_files}] 扫描文件: {os.path.basename(file_path)}")
                file_indices = self._scan_file_for_indices(file_path)
                self.sample_indices.extend(file_indices)
                print(f"  找到 {len(file_indices)} 个样本索引")
        
        print(f"\n扫描完成！总样本数: {len(self.sample_indices)}")
        
        # ------------------------------------------------------------------
        # 第二步：按 bin_class 分组（基于索引）
        # ------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("按 bin_class 分组...")
        print("=" * 60)
        bin_groups = defaultdict(list)
        for sample_idx in self.sample_indices:
            bin_class = sample_idx['bin_class']
            bin_groups[bin_class].append(sample_idx)
        
        print(f"bin_class=0 (负样本): {len(bin_groups[0])} 个")
        print(f"bin_class=1 (正样本): {len(bin_groups[1])} 个")
        
        # ------------------------------------------------------------------
        # 第三步：按 bin_ratio 对负样本进行随机采样
        # ------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("按 bin_ratio 对负样本进行采样...")
        print("=" * 60)
        neg_indices = bin_groups[0]
        pos_indices = bin_groups[1]
        
        neg_count = len(neg_indices)
        pos_count = len(pos_indices)
        
        # 根据 bin_ratio 计算目标负样本数
        target_neg = int(pos_count * bin_ratio[0] / bin_ratio[1])
        
        if neg_count >= target_neg:
            balanced_neg_indices = random.sample(neg_indices, target_neg)
            print(f"负样本: {neg_count} -> {target_neg} (下采样)")
        else:
            oversampled_neg = []
            while len(oversampled_neg) < target_neg:
                oversampled_neg.extend(
                    random.choices(neg_indices, k=min(len(neg_indices), target_neg - len(oversampled_neg)))
                )
            balanced_neg_indices = oversampled_neg
            print(f"负样本: {neg_count} -> {target_neg} (过采样)")
        
        print(f"bin_ratio 平衡后: 负样本={len(balanced_neg_indices)}, 正样本={pos_count} (保持不变)")
        
        # ------------------------------------------------------------------
        # 第四步：对正样本按 cls_class 分组
        # ------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("对降水样本（bin_class=1）按 cls_class 分组...")
        print("=" * 60)
        pos_cls_groups = defaultdict(list)
        for sample_idx in pos_indices:
            cls_class = sample_idx['cls_class']
            if cls_class >= 1 and cls_class <= 4:
                pos_cls_groups[cls_class].append(sample_idx)
        
        for cls in range(1, 5):
            print(f"  cls_class={cls}: {len(pos_cls_groups[cls])} 个")
        
        # ------------------------------------------------------------------
        # 第五步：按 cls_ratios 对降水样本进行重复采样
        # ------------------------------------------------------------------
        print("\n" + "=" * 60)
        print("按 cls_ratios 对降水样本（cls_class=1~4）进行重复采样...")
        print("=" * 60)
        print(f"  目标比例: cls_class=1:2:3:4 = {cls_ratios[1]}:{cls_ratios[2]}:{cls_ratios[3]}:{cls_ratios[4]}")
        
        # 确定基准类别：使用 cls_class=1 作为基准（cls_ratios[1]=100）
        if len(pos_cls_groups[1]) > 0:
            base_count = len(pos_cls_groups[1])  # cls_class=1 的原始数量作为基准
            base_cls = 1
            print(f"  基准类别: cls_class=1, 原始数量={base_count}")
        else:
            # 如果 cls_class=1 没有样本，找第一个有样本的类别作为基准
            base_cls = None
            for cls in range(1, 5):
                if len(pos_cls_groups[cls]) > 0:
                    base_cls = cls
                    break
            if base_cls is not None:
                base_count = len(pos_cls_groups[base_cls])
                print(f"  注意: cls_class=1 没有样本，改用 cls_class={base_cls} 作为基准，原始数量={base_count}")
            else:
                base_count = 0
        
        if base_count == 0:
            print("警告: 所有降水类别（cls_class=1~4）都没有样本，无法进行平衡")
            balanced_pos_indices = pos_indices
        else:
            balanced_pos_indices = []
            
            # 按照 cls_ratios 的比例进行采样
            # cls_ratios[1]=100 作为基准，其他类别按照比例计算目标数量
            for cls in range(1, 5):
                # 计算目标比例：相对于 cls_class=1 (cls_ratios[1]=100)
                if base_cls == 1:
                    target_ratio = cls_ratios[cls] / cls_ratios[1]  # 例如: 40/100=0.4, 25/100=0.25, 20/100=0.2
                else:
                    # 如果基准不是1，需要调整比例
                    target_ratio = cls_ratios[cls] / cls_ratios[base_cls]
                
                target_count = int(base_count * target_ratio)
                actual_count = len(pos_cls_groups[cls])
                
                if actual_count == 0:
                    print(f"  警告: cls_class={cls} 样本数为 0，无法达到目标数量 {target_count}，该类别将缺失")
                    continue
                
                if actual_count < target_count:
                    # 过采样：重复采样直到达到目标数量
                    print(f"  cls_class={cls}: {actual_count} -> {target_count} (过采样, 比例={target_ratio:.3f})")
                    samples = pos_cls_groups[cls]
                    oversampled = []
                    while len(oversampled) < target_count:
                        remaining = target_count - len(oversampled)
                        oversampled.extend(random.choices(samples, k=min(len(samples), remaining)))
                    balanced_pos_indices.extend(oversampled)
                else:
                    if actual_count > target_count:
                        # 下采样：随机选择目标数量的样本
                        print(f"  cls_class={cls}: {actual_count} -> {target_count} (下采样, 比例={target_ratio:.3f})")
                        balanced_pos_indices.extend(random.sample(pos_cls_groups[cls], target_count))
                    else:
                        # 数量刚好，不需要采样
                        print(f"  cls_class={cls}: {actual_count} (保持不变, 比例={target_ratio:.3f})")
                        balanced_pos_indices.extend(pos_cls_groups[cls])
        
        # ------------------------------------------------------------------
        # 第六步：合并并打乱索引
        # ------------------------------------------------------------------
        final_indices = balanced_neg_indices + balanced_pos_indices
        random.shuffle(final_indices)
        
        self.sample_indices = final_indices
        
        # 打印最终统计
        print("\n" + "=" * 60)
        print("最终样本分布:")
        print("=" * 60)
        bin_0_count = sum(1 for idx in self.sample_indices if idx['bin_class'] == 0)
        bin_1_count = sum(1 for idx in self.sample_indices if idx['bin_class'] == 1)
        print(f"  bin_class=0 (负样本): {bin_0_count} 个")
        print(f"  bin_class=1 (正样本): {bin_1_count} 个")
        print(f"  bin_class 比例: {bin_0_count}:{bin_1_count} (目标: {bin_ratio[0]}:{bin_ratio[1]})")
        
        print("\n  cls_class 分布:")
        for cls in range(5):
            count = sum(1 for idx in self.sample_indices if idx['cls_class'] == cls)
            if cls == 0:
                print(f"    cls_class={cls} (无降水): {count} 个")
            else:
                print(f"    cls_class={cls} (降水): {count} 个 (目标比例: {cls_ratios[cls]})")
        
        print(f"\n最终总样本数: {len(self.sample_indices)}")
        print("=" * 60)
    
    @staticmethod
    def _scan_file_for_indices(file_path):
        """
        扫描文件，只读取样本的索引信息和元信息（bin_class, cls_class等）
        不加载实际的数据数组
        
        返回: List[dict] 每个元素包含 {file_path, station_id, sample_idx, bin_class, cls_class, ...}
        """
        file_ext = os.path.splitext(file_path)[1].lower()
        indices = []
        
        if file_ext == '.npz':
            # NPZ格式：加载文件，但只读取元信息
            data = np.load(file_path, allow_pickle=True)
            if 'data' in data:
                data_dict = data['data'].item()
            elif isinstance(data, np.ndarray) and data.dtype == object:
                data_dict = data.item()
            else:
                data_dict = data if isinstance(data, dict) else {}
            
            # 遍历所有站点和样本，只提取索引和元信息
            for station_id, samples in data_dict.items():
                for sample_idx, sample in enumerate(samples):
                    idx_info = {
                        'file_path': file_path,
                        'station_id': station_id,
                        'sample_idx': sample_idx,
                        'bin_class': int(sample.get('bin_class', 0)),
                        'cls_class': int(sample.get('cls_class', 0)),
                        # 保存其他元信息（用于后续访问）
                        'time': sample.get('time', ''),
                        'lon': float(sample.get('lon', 0.0)),
                        'lat': float(sample.get('lat', 0.0)),
                        'elevation': float(sample.get('elevation', 0.0)),
                        'pre_1h': float(sample.get('pre_1h', 0.0)),
                    }
                    indices.append(idx_info)
            
            data.close()  # 关闭文件
            
        elif file_ext == '.h5':
            # HDF5格式：只读取元信息
            with h5py.File(file_path, 'r') as f:
                for station_id in f.keys():
                    station_grp = f[station_id]
                    sample_keys = sorted(
                        station_grp.keys(),
                        key=lambda x: int(x.split('_')[1]) if '_' in x else 0
                    )
                    for sample_idx, sample_key in enumerate(sample_keys):
                        sample_grp = station_grp[sample_key]
                        idx_info = {
                            'file_path': file_path,
                            'station_id': station_id,
                            'sample_idx': sample_idx,
                            'sample_key': sample_key,  # HDF5需要保存key
                            'bin_class': int(sample_grp.attrs.get('bin_class', 0)),
                            'cls_class': int(sample_grp.attrs.get('cls_class', 0)),
                            'time': sample_grp.attrs.get('time', b'').decode('utf-8') if isinstance(sample_grp.attrs.get('time', ''), bytes) else sample_grp.attrs.get('time', ''),
                            'lon': float(sample_grp.attrs.get('lon', 0.0)),
                            'lat': float(sample_grp.attrs.get('lat', 0.0)),
                            'elevation': float(sample_grp.attrs.get('elevation', 0.0)),
                            'pre_1h': float(sample_grp.attrs.get('pre_1h', 0.0)),
                        }
                        indices.append(idx_info)
        
        else:  # .npy
            # NPY格式：加载文件，但只读取元信息
            data = np.load(file_path, allow_pickle=True)
            if isinstance(data, np.ndarray) and data.dtype == object:
                data_dict = data.item()
            else:
                data_dict = data
            
            if isinstance(data_dict, dict):
                for station_id, samples in data_dict.items():
                    for sample_idx, sample in enumerate(samples):
                        idx_info = {
                            'file_path': file_path,
                            'station_id': station_id,
                            'sample_idx': sample_idx,
                            'bin_class': int(sample.get('bin_class', 0)),
                            'cls_class': int(sample.get('cls_class', 0)),
                            'time': sample.get('time', ''),
                            'lon': float(sample.get('lon', 0.0)),
                            'lat': float(sample.get('lat', 0.0)),
                            'elevation': float(sample.get('elevation', 0.0)),
                            'pre_1h': float(sample.get('pre_1h', 0.0)),
                        }
                        indices.append(idx_info)
            
            if not isinstance(data, np.ndarray):
                # 如果是文件对象，需要关闭
                try:
                    data.close()
                except:
                    pass
        
        return indices

    def _load_sample_from_file(self, idx_info):
        """
        根据索引信息从文件中加载单个样本的实际数据
        
        参数:
        - idx_info: 包含 file_path, station_id, sample_idx 等的字典
        
        返回:
        - sample: 包含所有数据的字典
        """
        file_path = idx_info['file_path']
        station_id = idx_info['station_id']
        sample_idx = idx_info['sample_idx']
        file_ext = os.path.splitext(file_path)[1].lower()
        
        if file_ext == '.npz':
            # 尝试从缓存加载
            if file_path not in self.file_cache:
                # 缓存未命中，加载文件
                data = np.load(file_path, allow_pickle=True)
                if 'data' in data:
                    data_dict = data['data'].item()
                elif isinstance(data, np.ndarray) and data.dtype == object:
                    data_dict = data.item()
                else:
                    data_dict = data if isinstance(data, dict) else {}
                # 缓存整个文件（注意：这可能会占用较多内存）
                self.file_cache[file_path] = data_dict
                data.close()
            else:
                # 从缓存获取
                data_dict = self.file_cache[file_path]
            
            if station_id in data_dict and sample_idx < len(data_dict[station_id]):
                sample = data_dict[station_id][sample_idx].copy()
            else:
                raise ValueError(f"样本不存在: station_id={station_id}, sample_idx={sample_idx}, file={os.path.basename(file_path)}")
            
        elif file_ext == '.h5':
            sample_key = idx_info.get('sample_key')
            with h5py.File(file_path, 'r') as f:
                if station_id not in f:
                    raise ValueError(f"站点不存在: {station_id}")
                station_grp = f[station_id]
                
                if sample_key is None:
                    # 如果没有保存key，需要重新查找
                    sample_keys = sorted(
                        station_grp.keys(),
                        key=lambda x: int(x.split('_')[1]) if '_' in x else 0
                    )
                    if sample_idx >= len(sample_keys):
                        raise ValueError(f"样本索引超出范围: sample_idx={sample_idx}")
                    sample_key = sample_keys[sample_idx]
                
                sample_grp = station_grp[sample_key]
                sample = {}
                
                # 加载数据集
                for k in sample_grp.keys():
                    if isinstance(sample_grp[k], h5py.Dataset):
                        sample[k] = np.array(sample_grp[k])
                    elif isinstance(sample_grp[k], h5py.Group):
                        # 处理嵌套组
                        meta_dict = {}
                        for meta_k in sample_grp[k].attrs.keys():
                            meta_val = sample_grp[k].attrs[meta_k]
                            if isinstance(meta_val, bytes):
                                meta_val = meta_val.decode('utf-8')
                            meta_dict[meta_k] = meta_val
                        sample[k] = meta_dict
                
                # 加载属性
                for k in sample_grp.attrs.keys():
                    val = sample_grp.attrs[k]
                    if isinstance(val, bytes):
                        val = val.decode('utf-8')
                    sample[k] = val
        
        else:  # .npy
            # 尝试从缓存加载，避免每个样本重复 np.load 全文件
            if file_path not in self.file_cache:
                data = np.load(file_path, allow_pickle=True)
                if isinstance(data, np.ndarray) and data.dtype == object:
                    data_dict = data.item()
                else:
                    data_dict = data
                self.file_cache[file_path] = data_dict
                if not isinstance(data, np.ndarray):
                    try:
                        data.close()
                    except:
                        pass
            else:
                data_dict = self.file_cache[file_path]
            
            if isinstance(data_dict, dict) and station_id in data_dict:
                if sample_idx < len(data_dict[station_id]):
                    sample = data_dict[station_id][sample_idx].copy()
                else:
                    raise ValueError(f"样本索引超出范围: sample_idx={sample_idx}")
            else:
                raise ValueError(f"站点不存在: station_id={station_id}")
        
        # 添加元信息（从索引中获取，确保一致性）
        sample['station_id'] = station_id
        sample['time'] = idx_info.get('time', sample.get('time', ''))
        sample['lon'] = idx_info.get('lon', sample.get('lon', 0.0))
        sample['lat'] = idx_info.get('lat', sample.get('lat', 0.0))
        sample['elevation'] = idx_info.get('elevation', sample.get('elevation', 0.0))
        
        return sample
    
    def __len__(self):
        return len(self.sample_indices)
    
    def __getitem__(self, idx):
        """
        返回一个样本（按需从文件加载）
        输出格式：
        - x0_9, x1_9, x0_15, x1_15, x0_21, x1_21: 卫星数据 (20, H, W)
        - dem_9, dem_15, dem_21: DEM数据 (1, H, W)
        - meta_raw: 元数据向量 (7,)
        - pre_1h: 降水量（原始值）
        - bin_class: 二分类标签 (0/1)
        - cls_class: 多分类标签 (0-4)
        """
        # 获取索引信息
        idx_info = self.sample_indices[idx]
        
        # 从文件加载实际数据
        try:
            sample = self._load_sample_from_file(idx_info)
        except Exception as e:
            # 添加错误信息，帮助调试
            file_path = idx_info.get('file_path', 'unknown')
            station_id = idx_info.get('station_id', 'unknown')
            sample_idx = idx_info.get('sample_idx', 'unknown')
            raise RuntimeError(f"加载样本失败: file={os.path.basename(file_path)}, station={station_id}, idx={sample_idx}, error={str(e)}") from e
        
        # 转换为 torch.Tensor
        result = {}
        
        # 卫星数据 (20, H, W)
        for key in ['x0_9', 'x1_9', 'x0_15', 'x1_15', 'x0_21', 'x1_21']:
            data = sample.get(key)
            if data is not None:
                data = np.asarray(data, dtype=np.float32)
                if data.ndim == 3:
                    result[key] = torch.from_numpy(data).float()
                else:
                    # 如果数据格式不对，创建零数组
                    result[key] = torch.zeros((20, 9, 9), dtype=torch.float32)  # 默认尺寸
            else:
                result[key] = torch.zeros((20, 9, 9), dtype=torch.float32)  # 默认尺寸
        
        # DEM数据 (1, H, W)
        for key in ['dem_9', 'dem_15', 'dem_21']:
            data = sample.get(key)
            if data is not None:
                data = np.asarray(data, dtype=np.float32)
                if data.ndim == 2:
                    data = data[np.newaxis, :, :]  # (H, W) -> (1, H, W)
                elif data.ndim == 3 and data.shape[0] == 1:
                    pass  # 已经是 (1, H, W)
                else:
                    data = data[np.newaxis, :, :] if data.ndim == 2 else data[:1]
                result[key] = torch.from_numpy(data).float()
            else:
                result[key] = torch.zeros((1, 9, 9), dtype=torch.float32)  # 默认尺寸
        
        # meta_raw 向量 (7,)
        meta_raw = sample.get('meta_raw')
        if meta_raw is not None:
            meta_raw = np.asarray(meta_raw, dtype=np.float32)
            if meta_raw.ndim == 0:
                meta_raw = meta_raw.reshape(1)
            result['meta_raw'] = torch.from_numpy(meta_raw).float()
        else:
            result['meta_raw'] = torch.zeros(7, dtype=torch.float32)
        
        # 标签
        pre_1h = float(sample.get('pre_1h', 0.0))
        # 防止 NaN / Inf 进入损失函数
        if np.isnan(pre_1h) or np.isinf(pre_1h):
            pre_1h = 0.0
        result['pre_1h'] = pre_1h
        result['bin_class'] = int(sample.get('bin_class', 0))
        result['cls_class'] = int(sample.get('cls_class', 0))
        
        # 可选：保留原始信息（用于调试）
        result['time'] = sample.get('time', '')
        result['lon'] = float(sample.get('lon', 0.0))
        result['lat'] = float(sample.get('lat', 0.0))
        result['elevation'] = float(sample.get('elevation', 0.0))
        result['station_id'] = sample.get('station_id', '')
        
        # 再次保险：将所有张量中的 NaN / Inf 替换为 0，避免出现无效损失值
        for k, v in list(result.items()):
            if isinstance(v, torch.Tensor):
                v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
                result[k] = v

        return result


def _scan_file_for_indices_static(file_path):
    """
    静态函数版本，用于多进程并行扫描
    返回: (file_path, List[dict])
    """
    indices = BalancedPrecipitationDataset._scan_file_for_indices(file_path)
    return (file_path, indices)


def create_dataloader(data_file, 
                      batch_size=32,
                      shuffle=True,
                      num_workers=4,
                      pin_memory=True,
                      bin_ratio=(1, 1),
                      cls_ratios=(100, 40, 25, 20, 15),
                      seed=42,
                      scan_workers=None):
    """
    创建数据加载器
    
    参数：
    - data_file: 数据文件路径
    - batch_size: batch大小
    - shuffle: 是否打乱
    - num_workers: 数据加载的进程数（用于DataLoader，训练时加载数据）
    - pin_memory: 是否使用pin_memory（加速GPU传输）
    - bin_ratio: bin_class 正负样本比例
    - cls_ratios: cls_class 各类别比例
    - seed: 随机种子
    - scan_workers: 扫描文件时的进程数（初始化时使用）。None表示自动计算（25%资源限制）
    
    返回：
    - DataLoader 对象
    """
    dataset = BalancedPrecipitationDataset(
        data_file=data_file,
        bin_ratio=bin_ratio,
        cls_ratios=cls_ratios,
        seed=seed,
        scan_workers=scan_workers
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False  # 不丢弃最后一个不完整的batch
    )
    
    return dataloader


# 示例使用
if __name__ == '__main__':
    # 测试数据加载器
    import os
    project_dir = os.path.dirname(os.path.abspath(__file__))
    # 使用最新生成的 NPY 验证数据文件做测试
    data_file = os.path.join(project_dir, '..', 'data', 'traindata', 'valid_data_15_3°.npy')
    
    print("=" * 80)
    print("测试数据加载器（内存优化版）")
    print("=" * 80)
    
    # 创建数据加载器
    dataloader = create_dataloader(
        data_file=data_file,
        batch_size=8,
        shuffle=True,
        num_workers=0,  # 测试时设为0，避免多进程问题
        pin_memory=False,
        bin_ratio=(1, 1),
        cls_ratios=(100, 40, 25, 20, 15),
        seed=42
    )
    
    # 测试加载一个batch
    print("\n" + "=" * 80)
    print("测试加载一个batch")
    print("=" * 80)
    
    for i, batch in enumerate(dataloader):
        print(f"\nBatch {i+1}:")
        print(f"  batch_size: {len(batch['bin_class'])}")
        print(f"  x0_9 shape: {batch['x0_9'].shape}")
        print(f"  x1_9 shape: {batch['x1_9'].shape}")
        print(f"  dem_9 shape: {batch['dem_9'].shape}")
        print(f"  meta_raw shape: {batch['meta_raw'].shape}")
        print(f"  bin_class: {batch['bin_class'].tolist()}")
        print(f"  cls_class: {batch['cls_class'].tolist()}")
        print(f"  pre_1h: {batch['pre_1h'].tolist()[:5]}...")  # 只显示前5个
        
        if i >= 2:  # 只测试前3个batch
            break
    
    print("\n" + "=" * 80)
    print("测试完成！")
    print("=" * 80)
